// The budget for the global layers' keys and values: which blocks are pruned,
// what the kernels make of pruned chunks compared with the CPU, and sessions
// and checkpoints whose text no longer fits.
#include "hip/kv_pool.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <gufo/ext/transfer_pool.hpp>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include "cache_adapter.hpp"
#include "check.hpp"
#include "engine.hpp"
#include "hip/state_copy.hpp"
#include "tiny_model.hpp"

using namespace gufo::models::muse_glimmer;
namespace cache = gufo::cache;

namespace {

constexpr std::uint32_t kKvHeads = 2;
constexpr std::uint32_t kKvRow = kKvHeads * rocm::kHeadDim;
constexpr std::uint32_t kQRow = kKvRow * rocm::kShare;
constexpr std::size_t kBlockBytes = std::size_t{rocm::kKvBlockRows} * 320;

void Ok(hipError_t status) {
  CHECK(status == hipSuccess);
}

template<class T>
struct Device {
  explicit Device(const std::vector<T>& values) : size(values.size()) {
    Ok(hipMalloc(reinterpret_cast<void**>(&data), size * sizeof(T)));
    Ok(hipMemcpy(data, values.data(), size * sizeof(T), hipMemcpyHostToDevice));
  }
  ~Device() { (void)hipFree(data); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  [[nodiscard]] std::vector<T> Read() const { return ReadFrom(data, size); }
  static std::vector<T> ReadFrom(const T* from, std::size_t count) {
    std::vector<T> out(count);
    Ok(hipDeviceSynchronize());
    Ok(hipMemcpy(out.data(), from, count * sizeof(T), hipMemcpyDeviceToHost));
    return out;
  }
  T* data{nullptr};
  std::size_t size;
};

float FromHalf(std::uint16_t bits) {
  return static_cast<float>(__builtin_bit_cast(_Float16, bits));
}

void TestOrder() {
  const auto blocks = [](const std::vector<rocm::KvItem>& items) {
    std::vector<std::uint32_t> out;
    for (const auto& item : items)
      out.push_back(item.text * 100 + item.block);
    return out;
  };
  using List = std::vector<std::uint32_t>;
  // Text 0: never opened, 2 and 3 times (one power of two), 4 times.
  const std::vector<rocm::KvItem> items{
      {0, 0, 0, 1, true}, {0, 1, 4, 2, true}, {0, 2, 3, 5, true},
      {0, 3, 2, 9, true}, {0, 4, 0, 7, true}, {0, 5, 0, 7, false},
      {1, 0, 0, 1, true}, {1, 1, 0, 7, true}, {1, 2, 1, 1, true}};
  CHECK(blocks(rocm::ChooseKvItems(items, 0, 9)) ==
        (List{101, 4, 102, 2, 3, 1}));
  CHECK(blocks(rocm::ChooseKvItems(items, 0, 2)) == (List{101, 4}));
  // Two blocks stay of each text besides the first; one that may not go
  // counts among them.
  CHECK(blocks(rocm::ChooseKvItems(items, 2, 9)) == (List{4, 2, 3}));
  CHECK(rocm::KvKeep() == 5);
}

/// Every state of two sessions with two blocks that may go or not, opened 0, 1
/// or 4 times, and sessions in use or left.
void TestRules() {
  CHECK(rocm::KvIdle(20, 18, 18) == 0 && rocm::KvIdle(20, 17, 18) == 3);
  constexpr std::array<std::uint32_t, 3> kSeen{0, 1, 4}, kIdle{0, 20, 30};
  for (std::uint32_t state = 0; state < 81U * 16 * 9; ++state) {
    std::uint32_t rest = state;
    const auto digit = [&](std::uint32_t of) {
      const std::uint32_t out = rest % of;
      rest /= of;
      return out;
    };
    std::vector<rocm::KvItem> items;
    for (std::uint32_t i = 0; i < 4; ++i)
      items.push_back({i / 2, 1 + i % 2, kSeen[digit(3)], i, digit(2) != 0});
    for (std::uint32_t text = 0; text < 2; ++text) {
      const std::uint32_t idle = kIdle[digit(3)];
      items[2 * text].idle = items[2 * text + 1].idle = idle;
    }
    std::size_t may = 0;
    for (const rocm::KvItem& item : items)
      may += item.may_go ? 1 : 0;
    const auto all = rocm::ChooseKvItems(items, 0, 9);
    CHECK(all.size() == may);
    for (std::size_t i = 1; i < all.size(); ++i) {
      const auto &a = all[i - 1], &b = all[i];
      CHECK(a.may_go && b.may_go && a.idle >= b.idle);
      CHECK(a.idle != b.idle || a.seen <= b.seen);
    }
    // What a session needs stays as long as another has more; who was left
    // does not matter then.
    const auto some = rocm::ChooseKvItems(items, 1, 9);
    std::array<std::size_t, 2> gone{};
    for (const rocm::KvItem& item : some)
      CHECK(++gone[item.text] <= 1);
    for (std::size_t i = 1; i < some.size(); ++i)
      CHECK(some[i - 1].seen <= some[i].seen);
  }
}

/// Attention over the keys of `rows` that are read and the means of the rest.
/// `reads(kv, chunk, tile)` tells whether a tile of a chunk is read.
template<class Reads>
std::vector<float> Reference(const std::vector<float>& keys,
                             const std::vector<float>& values,
                             const std::vector<std::uint16_t>& q,
                             const std::vector<float>& gate,
                             std::uint32_t first, std::uint32_t rows,
                             std::uint32_t chunks, const Reads& reads) {
  std::vector<float> out(std::size_t{rows} * kQRow);
  const auto mean = [&](const std::vector<float>& of, std::uint32_t chunk,
                        std::uint32_t at) {
    double sum = 0.0;
    for (std::uint32_t i = 0; i < rocm::kHiaChunk; ++i)
      sum += of[(std::size_t{chunk} * rocm::kHiaChunk + i) * kKvRow + at];
    return sum / rocm::kHiaChunk;
  };
  std::vector<double> mean_keys(std::size_t{chunks} * kKvRow);
  std::vector<double> mean_values(mean_keys.size());
  for (std::uint32_t c = 0; c < chunks; ++c) {
    for (std::uint32_t d = 0; d < kKvRow; ++d) {
      mean_keys[c * kKvRow + d] = mean(keys, c, d);
      mean_values[c * kKvRow + d] = mean(values, c, d);
    }
  }
  for (std::uint32_t row = 0; row < rows; ++row) {
    for (std::uint32_t head = 0; head < kKvHeads * rocm::kShare; ++head) {
      const std::uint32_t kv = head / rocm::kShare;
      const std::size_t base =
          (std::size_t{row} * kKvHeads * rocm::kShare + head) * rocm::kHeadDim;
      std::vector<double> sum(rocm::kHeadDim);
      double total = 0.0;
      const auto add = [&](const auto* k, const auto* v, double count) {
        double score = 0.0;
        for (std::uint32_t d = 0; d < rocm::kHeadDim; ++d)
          score += double{FromHalf(q[base + d])} * k[d];
        const double weight = std::exp2(score) * count;
        total += weight;
        for (std::uint32_t d = 0; d < rocm::kHeadDim; ++d)
          sum[d] += weight * v[d];
      };
      const auto at = [&](std::size_t unit) {
        return unit * kKvRow + std::size_t{kv} * rocm::kHeadDim;
      };
      for (std::uint32_t key = 0; key <= first + row; ++key) {
        const std::uint32_t chunk = key / rocm::kHiaChunk;
        if (chunk >= chunks || reads(kv, chunk, key / rocm::kKeyTile))
          add(&keys[at(key)], &values[at(key)], 1.0);
      }
      for (std::uint32_t c = 0; c < chunks; ++c) {
        std::uint32_t left = 0;
        for (std::uint32_t t = 0; t < rocm::kHiaChunkTiles; ++t)
          left += reads(kv, c, c * rocm::kHiaChunkTiles + t) ? 0U : 16U;
        if (left != 0)
          add(&mean_keys[at(c)], &mean_values[at(c)], left);
      }
      for (std::uint32_t d = 0; d < rocm::kHeadDim; ++d)
        out[base + d] = static_cast<float>(
            sum[d] / total / (1.0 + std::exp(-double{gate[base + d]})));
    }
  }
  return out;
}

constexpr std::uint32_t kKeys = 5160;  // of TestKernels' text

void TestKernels(const rocm::DeviceModel& model) {
  constexpr std::uint32_t kContext = 8192, kLayer = 3;
  constexpr std::uint32_t kChunks = kKeys / rocm::kHiaChunk;
  std::string error;
  const auto pool =
      std::make_shared<rocm::KvPool>(14 * kBlockBytes, kKvHeads, 1, 40);
  rocm::Executor executor(model, 40, 16, kContext, nullptr, pool);
  const auto text = executor.CreateCache(kContext, &error);
  const auto other = executor.CreateCache(kContext, &error);
  CHECK(text && other);
  CHECK(text->blocks->layers() == 1);
  const rocm::KvView view = text->layers[kLayer];

  std::mt19937 random(5);
  std::normal_distribution<float> normal;
  const auto floats = [&](std::size_t count, float scale) {
    std::vector<float> out(count);
    for (float& value : out)
      value = scale * normal(random);
    return out;
  };
  const auto fill = [&](rocm::KvCache& to, std::uint32_t rows, float scale) {
    to.blocks->Write(0, rows);
    const Device<float> k(floats(std::size_t{rows} * kKvRow, 1.0F));
    const Device<float> v(floats(std::size_t{rows} * kKvRow, scale));
    rocm::PrepareAttention({.k = k.data,
                            .v = v.data,
                            .cache = to.layers[kLayer],
                            .rows = rows,
                            .kv_heads = kKvHeads,
                            .first_position = 0,
                            .eps = 1e-6F,
                            .qk_scale = 1.0F,
                            .int4_kv = true},
                           nullptr);
    Ok(hipDeviceSynchronize());
  };
  fill(*text, kKeys + 40, 1.0F);
  CHECK(pool->free_blocks() == 2 && pool->pruned() == 0);

  // The rounded keys and values, as the checkpoint holds them.
  std::vector<float> keys(std::size_t{kKeys + 40} * kKvRow);
  std::vector<float> values(keys.size());
  rocm::StateRows state{};
  state.layers[0] = view;
  state.count = 1;
  state.kv_heads = kKvHeads;
  constexpr std::size_t kWords = 80;
  const auto read_rows = [&] {
    const Device<std::uint32_t> rows(
        std::vector<std::uint32_t>((kKeys + 40) * kWords));
    rocm::CopyStateOut(state, 0, kKeys + 40, rows.data, nullptr);
    rocm::CopySummariesOut(state, 0, text->blocks->Sums(0), 0, kKeys + 40,
                           rows.data, nullptr);
    return rows.Read();
  };
  const auto rows_before = read_rows();
  for (std::size_t i = 0; i < 2 * keys.size(); ++i) {
    const std::size_t row = i / (2 * kKvRow), at = i % (2 * kKvRow);
    const std::uint32_t* const head =
        &rows_before[row * kWords + at / rocm::kHeadDim * 20];
    const std::size_t dim = at % rocm::kHeadDim;
    const std::uint32_t meta = head[16 + dim / 32];
    const float value = (float(head[dim / 8] >> (4 * (dim % 8)) & 15U) +
                         FromHalf(std::uint16_t(meta >> 16U))) *
                        FromHalf(std::uint16_t(meta));
    (at < kKvRow ? keys : values)[row * kKvRow + at % kKvRow] = value;
  }

  constexpr std::uint32_t kMost = 20;
  std::vector<std::uint16_t> q(std::size_t{kMost} * kQRow);
  for (auto& value : q)
    value = __builtin_bit_cast(std::uint16_t,
                               static_cast<_Float16>(0.15F * normal(random)));
  const auto gate = floats(q.size(), 1.0F);
  const Device<std::uint16_t> q_device(q);
  const Device<float> gate_device(gate);
  const Device<float> partials(std::vector<float>(
      rocm::AttentionPartialFloats(kKvHeads, kContext, rocm::kGlobalSegments)));
  const Device<float> scratch(
      std::vector<float>(rocm::HiaScratchFloats(kKvHeads, kContext, 40)));
  const auto run = [&](std::uint32_t rows, std::uint32_t count = kKeys) {
    const std::uint32_t chunks = count / rocm::kHiaChunk;
    rocm::HiaCache& hia = text->hia;
    const rocm::HiaLayer& sums = hia.layers[kLayer];
    // Every chunk's summaries are made again, but not those of pruned ones.
    hia.old_chunks = 0;
    hia.chunks = hia.built = hia.ready = chunks;
    const Device<float> out(std::vector<float>(std::size_t{rows} * kQRow));
    const rocm::AttentionArgs args{.q = q_device.data,
                                   .gate = gate_device.data,
                                   .cache = view,
                                   .out = out.data,
                                   .partials = partials.data,
                                   .rows = rows,
                                   .kv_heads = kKvHeads,
                                   .first_position = count,
                                   .window = 0,
                                   .segments = rocm::kGlobalSegments};
    std::vector<std::uint32_t> read;
    const std::uint32_t listed = rocm::Hia().tiles;
    if (rows > rocm::kMaxGemvRows) {
      rocm::HiaPrompt(args, hia, sums, scratch.data, nullptr);
    } else {
      rocm::HiaChoose(args, hia, sums, scratch.data, nullptr);
      rocm::HiaAttention(args, hia, sums, nullptr);
      read = Device<std::uint32_t>::ReadFrom(sums.read,
                                             std::size_t{kKvHeads} * listed);
      // Pruned chunks come last, and are not read even if they are listed.
      const std::uint32_t present = chunks - text->hia.pruned;
      for (const std::uint32_t tile : read)
        CHECK(tile < chunks * rocm::kHiaChunkTiles &&
              (present * rocm::kHiaChunkTiles < listed ||
               !text->blocks->IsPruned(0, tile / rocm::kHiaChunkTiles)));
    }
    const auto got = out.Read();
    // Prompts open all chunks here, so they read all that are not pruned.
    const auto expected = Reference(
        keys, values, q, gate, count, rows, chunks,
        [&](std::uint32_t kv, std::uint32_t chunk, std::uint32_t tile) {
          if (read.empty() || text->blocks->IsPruned(0, chunk))
            return !text->blocks->IsPruned(0, chunk);
          const auto from = read.begin() + std::ptrdiff_t{kv} * listed;
          return std::binary_search(from, from + listed, tile);
        });
    float worst = 0.0F;
    for (std::size_t i = 0; i < got.size(); ++i) {
      CHECK(std::isfinite(got[i]));
      worst = std::max(worst, std::fabs(got[i] - expected[i]));
    }
    return worst;
  };
  for (const std::uint32_t rows : {1U, 4U, 20U}) {
    const float worst = run(rows);
    std::printf("%u rows, nothing pruned: %.2e\n", rows, worst);
    CHECK(worst < 2e-3F);
  }

  // Opened blocks: every one by a prompt, once; some by decoding.
  const auto seen =
      Device<std::uint32_t>::ReadFrom(text->blocks->Sums(0).seen, 10);
  CHECK(std::ranges::all_of(seen, [](auto count) { return count >= 1; }));
  const auto after = [&](std::uint32_t rows) {
    (void)run(rows);
    return Device<std::uint32_t>::ReadFrom(text->blocks->Sums(0).seen, 10);
  };
  CHECK(after(20) == seen);
  CHECK(after(1) != seen);

  // Another text takes blocks 1 to 10 but for five, and writes large values
  // where they were. Its own are new, and stay.
  text->hia.step = 3;
  text->blocks->Write(kKeys, kKeys + 40);
  fill(*other, 7 * rocm::kKvBlockRows, 300.0F);
  CHECK(pool->free_blocks() == 0 && pool->pruned() == 5);
  CHECK(pool->pruned_below_keep() == 0);
  CHECK(text->hia.pruned == 40 && other->hia.pruned == 0);
  CHECK(text->hia.step == 0);  // it has to choose anew
  CHECK(!text->blocks->IsPruned(0, 0));
  CHECK(!text->blocks->IsPruned(0, kChunks - 1));
  for (const std::uint32_t rows : {1U, 4U, 20U}) {
    const float worst = run(rows);
    std::printf("%u rows, 40 of %u chunks pruned: %.2e\n", rows, kChunks,
                worst);
    CHECK(worst < 2e-3F);
  }

  // Shorter than HIA's start, and than what it opens.
  text->hia.Begin(3082, 20);
  CHECK(rocm::Hia().prompt_min > 3082 && text->hia.chunks == 48);
  for (const std::uint32_t rows : {4U, 20U}) {
    const float worst = run(rows, 3082);
    std::printf("%u rows after 3082, 40 of 48 chunks pruned: %.2e\n", rows,
                worst);
    CHECK(worst < 2e-3F);
  }

  // The checkpoint's rows: as before, or summaries.
  const auto rows_after = read_rows();
  for (std::uint32_t row = 0; row < kKeys; ++row) {
    const bool pruned = text->blocks->IsPruned(0, row / rocm::kHiaChunk);
    CHECK((rows_after[row * kWords + rocm::MarkWord(0, kKvHeads)] ==
           rocm::kSummaryMark) == pruned);
    CHECK(pruned || std::memcmp(&rows_after[row * kWords],
                                &rows_before[row * kWords], kWords * 4) == 0);
  }
}

class Guard final : public cache::MutationGuard {
public:
  void BeforeOverwrite(cache::ComponentId, cache::Rows, cache::Rows) override {}
  void BeforeRelease(cache::ComponentId, cache::Rows,
                     cache::Rows) noexcept override {}
};

struct Checkpoint {
  std::vector<cache::ComponentPosition> positions;
  std::vector<std::vector<std::byte>> bytes;
};

/// Pieces of 100 rows, so chunks come in parts.
constexpr cache::Rows kPiece = 100;

Checkpoint Capture(cache::Adapter& adapter, cache::Slot& slot,
                   gufo::hip::TransferPool& streams) {
  Checkpoint out{.positions = adapter.Positions(slot), .bytes = {}};
  const auto rows = out.positions.front().valid_rows;
  for (const auto& d : adapter.Components()) {
    auto& bytes = out.bytes.emplace_back();
    if (!cache::HasRows(d.kind)) {
      bytes.resize(d.state_bytes);
      const auto lease = streams.TryAcquire();
      CHECK(adapter.CapturePrivate(slot, d.id, bytes, *lease).Wait() ==
            cache::TransferResult::kSucceeded);
      continue;
    }
    const auto first = cache::FirstChunkRow(d, rows);
    bytes.resize((rows - first) * d.row_bytes);
    for (auto at = first; at < rows; at += kPiece) {
      const auto end = std::min(at + kPiece, rows);
      const auto lease = streams.TryAcquire();
      CHECK(
          adapter
              .CopyRowsOut(slot, d.id, at, end,
                           std::span(bytes).subspan((at - first) * d.row_bytes,
                                                    (end - at) * d.row_bytes),
                           *lease)
              .Wait() == cache::TransferResult::kSucceeded);
    }
  }
  return out;
}

bool Restore(cache::Adapter& adapter, cache::Slot& slot, const Checkpoint& from,
             gufo::hip::TransferPool& streams) {
  adapter.BeginRestore(slot, from.positions);
  const auto rows = from.positions.front().valid_rows;
  std::size_t i = 0;
  for (const auto& d : adapter.Components()) {
    const auto& bytes = from.bytes[i++];
    if (!cache::HasRows(d.kind)) {
      const auto lease = streams.TryAcquire();
      (void)adapter.LoadPrivate(slot, d.id, bytes, *lease).Wait();
      continue;
    }
    const auto first = cache::FirstChunkRow(d, rows);
    for (auto at = first; at < rows; at += kPiece) {
      const auto end = std::min(at + kPiece, rows);
      const auto lease = streams.TryAcquire();
      (void)adapter
          .CopyRowsIn(slot, d.id, at, end,
                      std::span(bytes).subspan((at - first) * d.row_bytes,
                                               (end - at) * d.row_bytes),
                      *lease)
          .Wait();
    }
  }
  return adapter.Validate(slot, from.positions);
}

void TestSessions(const test::TinyModel& files) {
  std::string error;
  const auto weights = ModelWeights::Open(files.path, &error);
  CHECK(weights);
  std::vector<std::int32_t> tokens(8192);
  for (std::size_t i = 0; i < tokens.size(); ++i)
    tokens[i] = static_cast<std::int32_t>((i * i + i / 3 + i / 700) % 16);
  const auto engine = [&](std::size_t blocks) {
    return std::make_shared<Engine>(
        rocm::DeviceModel::Upload(*weights, &error), nullptr,
        EngineOptions{.max_context = 8192,
                      .pass_rows = 512,
                      .kv_budget = blocks * kBlockBytes});
  };
  const auto session = [](cache::Slot& slot) -> Session& {
    return dynamic_cast<CacheSlot&>(slot).session();
  };
  const auto prefill = [&](Engine& on, Session& s, std::size_t end) {
    while (s.position < end) {
      const auto rows = std::min<std::size_t>(end - s.position, 512);
      CHECK(on.Prefill(s, std::span(tokens).subspan(s.position, rows), {}));
      CHECK(std::ranges::all_of(s.logits,
                                [](float x) { return std::isfinite(x); }));
    }
  };
  const auto decode = [&](Engine& on, Session& s, std::size_t count) {
    std::vector<float> out;
    Session* one = &s;
    for (std::size_t i = 0; i < count; ++i) {
      on.Decode(std::span(&one, 1), std::span(tokens).subspan(s.position, 1));
      out.insert(out.end(), s.logits.begin(), s.logits.end());
    }
    return out;
  };
  Guard guard;
  gufo::hip::TransferPool streams(4);

  // A budget that is not used up changes no bit.
  const auto free = engine(0), roomy = engine(64), tight = engine(20);
  CHECK(free->pool() == nullptr);
  CHECK(roomy->SessionBytes() + 8192 * 320 == free->SessionBytes());
  CacheAdapter free_adapter(free, {1}, false), adapter(tight, {1}, false);
  const auto plain = free_adapter.CreateSlot(guard);
  const auto same = roomy->NewSession();
  for (const std::size_t end : {1500U, 6000U}) {
    prefill(*free, session(*plain), end);
    prefill(*roomy, *same, end);
    CHECK(session(*plain).logits == same->logits);
    CHECK(decode(*free, session(*plain), 20) == decode(*roomy, *same, 20));
  }
  CHECK(roomy->pool()->pruned() == 0);

  // Two texts of 13 blocks in 19: pruned step by step, none is lost.
  const auto a = adapter.CreateSlot(guard), b = adapter.CreateSlot(guard);
  const rocm::KvPool& pool = *tight->pool();
  prefill(*tight, session(*a), 2100);
  const auto early = Capture(adapter, *a, streams);
  prefill(*tight, session(*a), 6400);
  CHECK(pool.pruned() == 0);
  std::size_t before = 0, steps = 0;
  for (std::size_t end = 512; end <= 6400; end += 512) {
    prefill(*tight, session(*b), std::min<std::size_t>(end, 6400));
    CHECK(pool.pruned() <= before + 1);
    steps += pool.pruned() != before ? 1 : 0;
    before = pool.pruned();
  }
  prefill(*tight, session(*b), 6400);
  CHECK(steps >= 5 && pool.pruned_below_keep() == 0);
  const rocm::KvBlocks& kept = *session(*a).cache->blocks;
  CHECK(session(*a).cache->hia.pruned != 0);
  (void)decode(*tight, session(*a), 20);
  (void)decode(*tight, session(*b), 20);

  // A checkpoint with pruned chunks goes on as its source does.
  const auto late = Capture(adapter, *a, streams);
  const auto expected = decode(*tight, session(*a), 20);
  CacheAdapter roomy_adapter(roomy, {1}, false);
  const auto c = roomy_adapter.CreateSlot(guard);
  CHECK(Restore(roomy_adapter, *c, late, streams));
  CHECK(roomy->pool()->pruned() == 0);
  CHECK(session(*c).cache->hia.pruned == session(*a).cache->hia.pruned);
  CHECK(decode(*roomy, session(*c), 20) == expected);
  // Summaries that were restored are written out as they were.
  CHECK(Restore(roomy_adapter, *c, late, streams));
  CHECK(Capture(roomy_adapter, *c, streams).bytes == late.bytes);

  // Only a server with a budget can use it. The slot recovers.
  {
    bool refused = false;
    try {
      refused = !Restore(free_adapter, *plain, late, streams);
    } catch (const std::exception&) {
      refused = true;
    }
    CHECK(refused && !plain->IsValid());
    CHECK(free_adapter.Invalidate(*plain) && plain->IsValid());
  }
  // A chunk of which only a part is summaries is refused.
  {
    auto mixed = late;
    const std::size_t row = adapter.Components()[0].row_bytes;
    std::uint32_t chunk = 0;
    while (!kept.IsPruned(0, chunk))
      ++chunk;
    std::memcpy(&mixed.bytes[0][std::size_t{chunk} * 64 * row],
                &late.bytes[0][0], row);
    CHECK(!Restore(adapter, *b, mixed, streams));
    CHECK(adapter.Invalidate(*b) && b->IsValid());
  }

  // Restoring what does not fit prunes on the way.
  Checkpoint whole;
  const std::size_t pruned = pool.pruned();
  {
    const auto source = free_adapter.CreateSlot(guard);
    prefill(*free, session(*source), 8000);
    whole = Capture(free_adapter, *source, streams);
  }
  CHECK(Restore(adapter, *b, whole, streams));
  CHECK(pool.pruned() > pruned);
  // The end of a checkpoint is inside a chunk, which has to stay. Copies end
  // inside chunks too, but the rest of those follows.
  {
    const auto one = engine(10);
    CacheAdapter one_adapter(one, {1}, false);
    const auto slot = one_adapter.CreateSlot(guard);
    prefill(*one, session(*slot), 600);
    (void)Capture(one_adapter, *slot, streams);
    prefill(*one, session(*slot), 5000);
    const rocm::KvBlocks& blocks = *session(*slot).cache->blocks;
    CHECK(one->pool()->pruned() == 1);
    CHECK(!blocks.IsPruned(0, 600 / rocm::kHiaChunk));
    CHECK(blocks.IsPruned(0, 2 * rocm::kKvBlockChunks));
  }
  // The early checkpoint has all its rows, and needs no HIA.
  CHECK(Restore(adapter, *b, early, streams));
  CHECK(session(*b).cache->hia.pruned == 0);
  CHECK(session(*b).position == 2100);

  // Everything is given back.
  CHECK(adapter.Invalidate(*a) && adapter.Invalidate(*b));
  CHECK(pool.free_blocks() == pool.blocks() - 1);
  bool small = false;
  try {
    (void)engine(8);
  } catch (const std::invalid_argument&) {
    small = true;
  }
  CHECK(small);
}

/// Without MUSE_GLIMMER_KV_BUDGET: the pool that an integrated GPU gets.
void TestAutomatic(const test::TinyModel& files) {
  constexpr std::size_t kMiB = std::size_t{1} << 20U;
  const auto bytes = [](std::size_t device, std::size_t host,
                        std::size_t later) {
    return rocm::KvRoom{.device = device, .host = host, .later = later}.Bytes();
  };
  CHECK(bytes(100, 70, 20) == 50 && bytes(60, 70, 20) == 40);
  CHECK(bytes(100, 10, 20) == 0);

  std::string error;
  const auto weights = ModelWeights::Open(files.path, &error);
  CHECK(weights);
  std::size_t free = 1024 * kMiB;
  const auto engine = [&](std::optional<std::size_t> budget) {
    return std::make_unique<Engine>(
        rocm::DeviceModel::Upload(*weights, &error), nullptr,
        EngineOptions{.max_context = 8192,
                      .pass_rows = 512,
                      .kv_budget = budget,
                      .kv_room = [&free] {
                        return rocm::KvRoom{
                            .device = free, .host = 2 * free, .later = 0};
                      }});
  };
  CHECK(engine(0)->pool() == nullptr);
  CHECK(engine(64 * kBlockBytes)->pool()->blocks() == 64);
  CHECK(!engine(64 * kBlockBytes)->pool()->automatic());
  if (!rocm::IsIntegratedGpu()) {
    CHECK(engine({})->pool() == nullptr);
    return;
  }
  const auto real = rocm::MeasureKvRoom();
  CHECK(real.device > 0 && real.host > 0);
  // Too little for one session: as without a budget.
  free = kMiB / 2;
  CHECK(engine({})->pool() == nullptr);

  free = 1024 * kMiB;
  const auto plain = engine(0), on = engine({});
  rocm::KvPool* const pool = on->pool();
  CHECK(pool != nullptr && pool->automatic());
  // Nearly all that is free, and a small part of it taken.
  CHECK(pool->blocks() * kBlockBytes > 900 * kMiB &&
        pool->blocks() * kBlockBytes <= 1044 * kMiB);
  const std::size_t start = pool->ready_blocks();
  CHECK(start * kBlockBytes <= 20 * kMiB);

  std::vector<std::int32_t> tokens(8192);
  for (std::size_t i = 0; i < tokens.size(); ++i)
    tokens[i] = static_cast<std::int32_t>((i * i + i / 3 + i / 700) % 16);
  const auto fill = [&](Engine& to) {
    auto session = to.NewSession();
    while (session->position < 7680)
      CHECK(to.Prefill(*session,
                       std::span(tokens).subspan(session->position, 512), {}));
    return session;
  };
  const auto expected = fill(*plain)->logits;
  std::vector<std::unique_ptr<Session>> texts;
  const auto add = [&](std::size_t count) {
    for (std::size_t i = 0; i < count; ++i) {
      texts.push_back(fill(*on));
      if (pool->pruned() == 0)
        CHECK(texts.back()->logits == expected);
      CHECK(std::ranges::all_of(texts.back()->logits,
                                [](float x) { return std::isfinite(x); }));
    }
  };
  // It grows with the texts: 15 blocks each.
  add(8);
  CHECK(pool->ready_blocks() == start && pool->pruned() == 0);
  // What sessions may still write is told: two blocks of each here.
  CHECK(pool->Outstanding() == (8 * 17 - (start - 1)) * kBlockBytes);
  add(2);
  CHECK(pool->ready_blocks() == 2 * start && pool->pruned() == 0);
  // When others have taken the memory, it prunes instead, and none is lost.
  free = 0;
  add(8);
  CHECK(pool->ready_blocks() == 2 * start && pool->pruned() > 0);
  // It goes on growing when there is memory again.
  free = 1024 * kMiB;
  const std::size_t pruned = pool->pruned();
  add(8);
  CHECK(pool->ready_blocks() == 3 * start && pool->pruned() == pruned);
  texts.clear();
  CHECK(pool->free_blocks() == pool->blocks() - 1);
}

}  // namespace

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0)
    return 77;
  // Few chunks, chosen in every step; prompts open and read all of them.
  CHECK(setenv("MUSE_GLIMMER_HIA", "64,32,64,1", 1) == 0);
  CHECK(setenv("MUSE_GLIMMER_HIA_PROMPT", "64,80,320", 1) == 0);
  CHECK(unsetenv("MUSE_GLIMMER_KV_BUDGET") == 0);
  CHECK(!rocm::KvBudget());
  CHECK(setenv("MUSE_GLIMMER_KV_BUDGET", "1.5", 1) == 0);
  CHECK(rocm::KvBudget() == std::size_t{3} << 29U);
  CHECK(setenv("MUSE_GLIMMER_KV_BUDGET", "0", 1) == 0);
  CHECK(rocm::KvBudget() == 0);
  TestOrder();
  TestRules();
  const test::TinyModel files;
  std::string error;
  const auto weights = ModelWeights::Open(files.path, &error);
  CHECK(weights);
  const auto model = rocm::DeviceModel::Upload(*weights, &error);
  CHECK(model);
  TestKernels(*model);
  TestSessions(files);
  TestAutomatic(files);
  return 0;
}
