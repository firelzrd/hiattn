#include "hip/kv_pool.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <gufo/ext/host_budget.hpp>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

namespace gufo::models::muse_glimmer::rocm {
namespace {

constexpr std::uint32_t kPlace = (1U << kKvPrunedShift) - 1;
constexpr std::uint32_t kAllPruned = 0xFFU << kKvPrunedShift;
constexpr std::size_t kHeld = 16;

/// Adds a position inside a chunk; the oldest makes room.
void Add(std::vector<std::uint32_t>* to, std::uint32_t position) {
  if (position % kHiaChunk == 0 ||
      std::ranges::find(*to, position) != to->end())
    return;
  if (to->size() == kHeld)
    to->erase(to->begin());
  to->push_back(position);
}
static_assert(kKvBlockRows == kKvBlockChunks * kHiaChunk);

void Check(hipError_t status) {
  if (status != hipSuccess)
    throw std::runtime_error(std::string("muse_glimmer: the KV budget: ") +
                             hipGetErrorString(status));
}

/// Bytes of the codes of keys or values in a block, and of their scales.
constexpr std::size_t CodeBytes(std::uint32_t kv_heads) {
  return std::size_t{kKvBlockRows} * kv_heads * kHeadDim / 2;
}
constexpr std::size_t MetaBytes(std::uint32_t kv_heads) {
  return std::size_t{kKvBlockRows} * kv_heads * kKvGroups *
         sizeof(std::uint32_t);
}
constexpr std::size_t PartBytes(std::uint32_t kv_heads, std::size_t part) {
  return part < 2 ? CodeBytes(kv_heads) : MetaBytes(kv_heads);
}
constexpr std::size_t BlockBytes(std::uint32_t kv_heads) {
  return 2 * (CodeBytes(kv_heads) + MetaBytes(kv_heads));
}

constexpr std::size_t kPage = std::size_t{2} << 20U;
constexpr std::size_t RoundUp(std::size_t bytes, std::size_t to) {
  return (bytes + to - 1) / to * to;
}

hipMemAllocationProp DeviceMemory() {
  hipMemAllocationProp out{};
  out.type = hipMemAllocationTypePinned;
  out.location.type = hipMemLocationTypeDevice;
  Check(hipGetDevice(&out.location.id));
  return out;
}

}  // namespace

std::optional<std::size_t> KvBudget() {
  const char* text = std::getenv("MUSE_GLIMMER_KV_BUDGET");
  if (text == nullptr || *text == '\0')
    return std::nullopt;
  char* end = nullptr;
  const double gib = std::strtod(text, &end);
  if (*end != '\0' || !(gib >= 0.0) || gib > 1024.0)
    throw std::invalid_argument("MUSE_GLIMMER_KV_BUDGET must be GiB, or 0");
  return static_cast<std::size_t>(gib * (1ULL << 30U));
}

bool IsIntegratedGpu() {
  int device = 0;
  int integrated = 0;
  return hipGetDevice(&device) == hipSuccess &&
         hipDeviceGetAttribute(&integrated, hipDeviceAttributeIntegrated,
                               device) == hipSuccess &&
         integrated != 0;
}

KvRoom MeasureKvRoom() {
  KvRoom room;
  std::size_t total = 0;
  if (hipMemGetInfo(&room.device, &total) != hipSuccess)
    room.device = 0;
  room.host = ext::SnapshotCeilingBytes(ext::SampleHostMemory());
  return room;
}

std::uint32_t KvKeep() {
  return (Hia().open * 5 / 4 + kKvBlockChunks - 1) / kKvBlockChunks;
}

std::vector<KvItem> ChooseKvItems(std::span<const KvItem> items,
                                  std::uint32_t keep, std::size_t count) {
  std::vector<std::uint32_t> left;
  std::vector<KvItem> order;
  for (const KvItem& item : items) {
    left.resize(std::max<std::size_t>(left.size(), item.text + 1));
    // The first block is not one of those that `keep` counts.
    left[item.text] += item.block != 0 ? 1 : 0;
    if (item.may_go && item.block != 0)
      order.push_back(item);
  }
  std::ranges::sort(order, {}, [](const KvItem& item) {
    return std::tuple(std::bit_width(item.seen), item.last, item.block,
                      item.text);
  });
  std::vector<KvItem> out;
  for (const KvItem& item : order) {
    if (out.size() == count)
      break;
    if (left[item.text] <= keep)
      continue;
    --left[item.text];
    out.push_back(item);
  }
  return out;
}

std::size_t KvPool::Least(std::uint32_t kv_heads, std::size_t layers,
                          std::uint32_t pass_rows) {
  // The first block, those kept, a pass between blocks, and the zeros.
  return (layers * (1 + KvKeep() + pass_rows / kKvBlockRows + 2) + 1) *
         BlockBytes(kv_heads);
}

bool KvPool::CanGrow() {
  int device = 0;
  int can = 0;
  return hipGetDevice(&device) == hipSuccess &&
         hipDeviceGetAttribute(
             &can, hipDeviceAttributeVirtualMemoryManagementSupported,
             device) == hipSuccess &&
         can != 0;
}

std::size_t KvPool::block_bytes() const {
  return BlockBytes(kv_heads_);
}

KvPool::KvPool(std::size_t bytes, std::uint32_t kv_heads, std::size_t layers,
               std::uint32_t pass_rows, Room room)
    : kv_heads_(kv_heads),
      least_(Least(kv_heads, layers, pass_rows) / BlockBytes(kv_heads)),
      blocks_(std::min<std::size_t>(bytes / BlockBytes(kv_heads), kPlace)),
      room_(std::move(room)) {
  if (blocks_ < least_)
    throw std::invalid_argument(
        "MUSE_GLIMMER_KV_BUDGET must be at least " +
        std::to_string((least_ * block_bytes() >> 20U) + 1) + " MiB");
  const bool grows = CanGrow();
  if (grows) {
    const hipMemAllocationProp memory = DeviceMemory();
    Check(hipMemGetAllocationGranularity(
        &granularity_, &memory, hipMemAllocationGranularityRecommended));
  }
  std::size_t total = 0;
  for (std::size_t i = 0; i < kParts; ++i) {
    part_[i] = total;
    total += blocks_ * PartBytes(kv_heads, i);
    if (grows)
      total = RoundUp(total, std::max(granularity_, kPage));
  }
  Check(hipStreamCreate(&stream_));
  try {
    if (grows) {
      Check(hipMemAddressReserve(&memory_, total, kPage, nullptr, 0));
      reserved_ = total;
    } else if (hipMalloc(&memory_, total) != hipSuccess) {
      memory_ = nullptr;
      throw std::runtime_error("muse_glimmer: no device memory for " +
                               std::to_string(total >> 20U) +
                               " MiB of MUSE_GLIMMER_KV_BUDGET");
    }
    if (!Grow())
      throw std::runtime_error(
          "muse_glimmer: no device memory for the KV "
          "cache");
  } catch (...) {
    Free();
    throw;
  }
  // The first place holds the zeros.
  free_.pop_back();
  auto* const at = static_cast<std::uint8_t*>(memory_);
  view_ = {.k = reinterpret_cast<std::uint16_t*>(at + part_[0]),
           .v = reinterpret_cast<std::uint16_t*>(at + part_[1]),
           .ring_tiles = static_cast<std::uint32_t>(blocks_ * kKvBlockTiles),
           .k_meta = reinterpret_cast<std::uint32_t*>(at + part_[2]),
           .v_meta = reinterpret_cast<std::uint32_t*>(at + part_[3]),
           .packed = true};
}

KvPool::~KvPool() {
  Free();
}

void KvPool::Free() {
  for (const Piece& piece : pieces_) {
    (void)hipMemUnmap(piece.at, piece.bytes);
    (void)hipMemRelease(piece.memory);
  }
  if (reserved_ != 0)
    (void)hipMemAddressFree(memory_, reserved_);
  else if (memory_ != nullptr)
    (void)hipFree(memory_);
  (void)hipStreamDestroy(stream_);
}

void KvPool::Limit(std::size_t bytes) {
  const auto lock = Lock();
  blocks_ =
      std::min(blocks_, std::max({bytes / block_bytes(), least_, ready_}));
}

std::size_t KvPool::Outstanding() {
  const auto lock = Lock();
  std::size_t blocks = 0;
  for (const KvBlocks* text : texts_)
    blocks += std::ranges::count_if(
        text->map_, [](std::uint32_t entry) { return (entry & kPlace) == 0; });
  blocks -= std::min(blocks, free_.size());
  return std::min(blocks, blocks_ - ready_) * block_bytes();
}

bool KvPool::Map(std::size_t part, std::size_t bytes) {
  const std::size_t end = RoundUp(bytes, granularity_);
  std::size_t& mapped = mapped_[part];
  if (end <= mapped)
    return true;
  Piece piece{.at = static_cast<std::uint8_t*>(memory_) + part_[part] + mapped,
              .bytes = end - mapped,
              .memory = nullptr};
  const hipMemAllocationProp memory = DeviceMemory();
  if (hipMemCreate(&piece.memory, piece.bytes, &memory, 0) != hipSuccess)
    return false;
  if (hipMemMap(piece.at, piece.bytes, 0, piece.memory, 0) != hipSuccess) {
    (void)hipMemRelease(piece.memory);
    return false;
  }
  pieces_.push_back(piece);
  mapped = end;
  const hipMemAccessDesc access{.location = memory.location,
                                .flags = hipMemAccessFlagsProtReadWrite};
  Check(hipMemSetAccess(piece.at, piece.bytes, &access, 1));
  // Attention may load rows that no text has written: they must be finite.
  Check(hipMemsetAsync(piece.at, 0, piece.bytes, stream_));
  return true;
}

bool KvPool::Grow() {
  if (ready_ == blocks_)
    return false;
  std::size_t to = blocks_;
  if (reserved_ != 0) {
    // Whole pages of the smallest part.
    const std::size_t step =
        std::max<std::size_t>(kPage / MetaBytes(kv_heads_), 1);
    to = std::min(blocks_, ready_ + step);
    if (room_ && ready_ >= least_ &&
        room_().Bytes() < (to - ready_) * block_bytes())
      return false;
    for (std::size_t i = 0; i < kParts; ++i) {
      if (!Map(i, to * PartBytes(kv_heads_, i)))
        return false;
    }
  } else {
    Check(hipMemsetAsync(memory_, 0, blocks_ * block_bytes(), stream_));
  }
  Check(hipStreamSynchronize(stream_));
  for (std::size_t i = to; i > ready_; --i)
    free_.push_back(static_cast<std::uint32_t>(i - 1));
  ready_ = to;
  return true;
}

void KvPool::Synchronize() const {
  for (const hipStream_t stream : streams_)
    Check(hipStreamSynchronize(stream));
  Check(hipStreamSynchronize(stream_));
}

void KvPool::Summarize() {
  for (KvBlocks* text : texts_) {
    HiaCache& hia = text->hia_;
    const std::uint32_t chunks = text->fixed_ / kHiaChunk;
    // A forward that is not over makes the means of its layers itself.
    if (hia.ready != hia.built || hia.built >= chunks)
      continue;
    for (std::size_t i = 0; i < text->layers(); ++i)
      HiaSummarize(text->View(i), text->Sums(i), kv_heads_, hia.built, chunks,
                   stream_);
    hia.built = hia.ready = chunks;
  }
  Check(hipStreamSynchronize(stream_));
}

bool KvPool::Prune(std::size_t index, std::size_t count) {
  Synchronize();
  Summarize();
  std::vector<KvItem> items;
  std::vector<std::uint32_t> seen, last;
  for (std::uint32_t t = 0; t < texts_.size(); ++t) {
    KvBlocks& text = *texts_[t];
    const std::size_t stride = text.stride_;
    seen.resize(stride);
    last.resize(stride);
    const HiaLayer& sums = text.Sums(index);
    Check(hipMemcpy(seen.data(), sums.seen, stride * sizeof(std::uint32_t),
                    hipMemcpyDeviceToHost));
    Check(hipMemcpy(last.data(), sums.last, stride * sizeof(std::uint32_t),
                    hipMemcpyDeviceToHost));
    const std::uint32_t end =
        std::min(text.fixed_, text.hia_.ready * kHiaChunk) / kKvBlockRows;
    for (std::uint32_t b = 0; b < stride; ++b) {
      if ((text.Entry(index, b) & kPlace) == 0)
        continue;
      const auto here = [&](auto p) { return p / kKvBlockRows == b; };
      const bool held = std::ranges::any_of(text.held_, here) ||
                        std::ranges::any_of(text.partial_, here);
      items.push_back({.text = t,
                       .block = b,
                       .seen = seen[b],
                       .last = last[b],
                       .may_go = b < end && !held});
    }
  }
  auto chosen = ChooseKvItems(items, KvKeep(), count);
  if (chosen.empty()) {
    chosen = ChooseKvItems(items, 0, count);
    if (below_keep_ == 0 && !chosen.empty())
      std::fprintf(
          stderr,
          "muse_glimmer: the KV budget is too small for the sessions in "
          "use; long texts lose more than intended\n");
    below_keep_ += chosen.size();
  }
  std::vector<bool> changed(texts_.size());
  for (const KvItem& item : chosen) {
    KvBlocks& text = *texts_[item.text];
    std::uint32_t& entry = text.Entry(index, item.block);
    free_.push_back(entry & kPlace);
    text.hia_.pruned += kKvBlockChunks - std::popcount(entry >> kKvPrunedShift);
    entry = kAllPruned;
    // The list of tiles to read may hold some of the block.
    text.hia_.step = 0;
    changed[item.text] = true;
  }
  for (std::size_t t = 0; t < texts_.size(); ++t) {
    if (changed[t])
      texts_[t]->Upload();
  }
  const auto before = std::bit_width(pruned_);
  pruned_ += chosen.size();
  if (std::bit_width(pruned_) != before)
    std::fprintf(stderr,
                 "muse_glimmer: the KV cache has %zu MiB and may take no more "
                 "(limit %zu MiB); %zu blocks pruned so far\n",
                 ready_ * block_bytes() >> 20U, blocks_ * block_bytes() >> 20U,
                 pruned_);
  return !chosen.empty();
}

KvBlocks::KvBlocks(std::shared_ptr<KvPool> pool, HiaCache& hia,
                   std::vector<std::uint32_t> layers, std::uint32_t max_context)
    : pool_(std::move(pool)),
      hia_(hia),
      layers_(std::move(layers)),
      stride_(max_context / kKvBlockRows + 1),
      map_(layers_.size() * stride_) {
  const std::size_t bytes = 3 * map_.size() * sizeof(std::uint32_t);
  Check(hipMalloc(reinterpret_cast<void**>(&tables_), bytes));
  const auto lock = pool_->Lock();
  Check(hipMemset(tables_, 0, bytes));
  for (std::size_t i = 0; i < layers_.size(); ++i) {
    HiaLayer& sums = hia_.layers[layers_[i]];
    sums.seen = tables_ + map_.size() + i * stride_;
    sums.last = tables_ + 2 * map_.size() + i * stride_;
  }
  pool_->texts_.push_back(this);
}

KvBlocks::~KvBlocks() {
  const auto lock = pool_->Lock();
  try {
    pool_->Synchronize();
  } catch (const std::exception&) {
    // A device that fails runs nothing more.
  }
  for (const std::uint32_t entry : map_) {
    if ((entry & kPlace) != 0)
      pool_->free_.push_back(entry & kPlace);
  }
  std::erase(pool_->texts_, this);
  (void)hipFree(tables_);
}

KvView KvBlocks::View(std::size_t index) const {
  KvView view = pool_->view_;
  view.map = tables_ + index * stride_;
  return view;
}

bool KvBlocks::IsPruned(std::size_t index, std::uint32_t chunk) const {
  const std::uint32_t entry =
      map_[index * stride_ + chunk / kKvBlockChunks] >> kKvPrunedShift;
  return (entry >> (chunk % kKvBlockChunks) & 1U) != 0;
}

void KvBlocks::Upload() {
  Check(hipMemcpy(tables_, map_.data(), map_.size() * sizeof(std::uint32_t),
                  hipMemcpyHostToDevice));
}

void KvBlocks::Rewind(std::uint32_t first) {
  hia_.pruned = 0;
  const std::uint32_t block = first / kKvBlockRows;
  for (std::size_t i = 0; i < layers_.size(); ++i) {
    for (std::uint32_t b = block; b < stride_; ++b) {
      std::uint32_t& entry = Entry(i, b);
      // Chunks before `first` stay, and with them their block.
      const std::uint32_t chunks =
          b == block ? first % kKvBlockRows / kHiaChunk : 0;
      const std::uint32_t kept = (1U << chunks) - 1;
      const std::uint32_t pruned = entry >> kKvPrunedShift & kept;
      std::uint32_t place = entry & kPlace;
      if (b != block && place != 0) {
        pool_->free_.push_back(place);
        place = 0;
      }
      const bool whole = first % kHiaChunk == 0;
      if (b == block && ((place == 0 && (pruned != kept || !whole)) ||
                         (!whole && (entry >> kKvPrunedShift >> chunks & 1U))))
        throw std::logic_error("muse_glimmer: going back into pruned rows");
      entry = place | pruned << kKvPrunedShift;
    }
    for (std::uint32_t b = 0; b <= block && b < stride_; ++b)
      hia_.pruned += std::popcount(Entry(i, b) >> kKvPrunedShift);
  }
  std::erase_if(held_, [&](auto position) { return position > first; });
}

void KvBlocks::Take(std::size_t index, std::uint32_t block) {
  while (pool_->free_.empty()) {
    if (!pool_->Grow() && !pool_->Prune(index, 1))
      throw std::runtime_error(
          "muse_glimmer: the KV budget is too small for the sessions in use");
  }
  Entry(index, block) |= pool_->free_.back();
  pool_->free_.pop_back();
  const HiaLayer& sums = Sums(index);
  constexpr std::uint32_t kNever = 0;
  Check(hipMemcpy(sums.seen + block, &kNever, sizeof(kNever),
                  hipMemcpyHostToDevice));
  Check(hipMemcpy(sums.last + block, &pool_->now_, sizeof(pool_->now_),
                  hipMemcpyHostToDevice));
}

void KvBlocks::Write(std::uint32_t first, std::uint32_t end) {
  const auto lock = pool_->Lock();
  hia_.now = ++pool_->now_;
  const bool back = first < fixed_;
  bool room = !back;
  for (std::size_t i = 0; room && i < layers_.size(); ++i) {
    for (std::uint32_t b = first / kKvBlockRows; b * kKvBlockRows < end; ++b)
      room = room && (Entry(i, b) & kPlace) != 0;
  }
  if (!room) {
    pool_->Synchronize();
    if (back)
      Rewind(first);
    fixed_ = first;
    try {
      for (std::size_t i = 0; i < layers_.size(); ++i) {
        for (std::uint32_t b = first / kKvBlockRows; b * kKvBlockRows < end;
             ++b) {
          if ((Entry(i, b) & kPlace) == 0)
            Take(i, b);
        }
      }
    } catch (...) {
      Upload();
      throw;
    }
    Upload();
  }
  fixed_ = first;
}

void KvBlocks::Release() {
  const auto lock = pool_->Lock();
  pool_->Synchronize();
  fixed_ = 0;
  Rewind(0);
  for (std::size_t i = 0; i < layers_.size(); ++i) {
    if (const std::uint32_t place = std::exchange(Entry(i, 0), 0); place != 0)
      pool_->free_.push_back(place);
  }
  held_.clear();
  partial_.clear();
  hia_.Reset();
  Upload();
}

void KvBlocks::Load(std::uint32_t first, std::uint32_t end,
                    const IsSummary& pruned) {
  const auto lock = pool_->Lock();
  pool_->Synchronize();
  ++pool_->now_;
  for (std::size_t i = 0; i < layers_.size(); ++i) {
    for (std::uint32_t b = first / kKvBlockRows; b * kKvBlockRows < end; ++b) {
      bool rows = false;
      const std::uint32_t to = std::min(end, (b + 1) * kKvBlockRows);
      for (std::uint32_t chunk = std::max(first, b * kKvBlockRows) / kHiaChunk;
           chunk * kHiaChunk < to; ++chunk) {
        if (!pruned(i, chunk)) {
          rows = true;
        } else if (!IsPruned(i, chunk)) {
          Entry(i, b) |= 1U << (kKvPrunedShift + chunk % kKvBlockChunks);
          ++hia_.pruned;
        }
      }
      if (rows && (Entry(i, b) & kPlace) == 0)
        Take(i, b);
    }
  }
  Upload();
}

void KvBlocks::Hold(std::uint32_t position) {
  const auto lock = pool_->Lock();
  Add(&held_, position);
}

void KvBlocks::Copied(std::uint32_t first, std::uint32_t end) {
  const auto lock = pool_->Lock();
  std::erase(partial_, first);
  Add(&partial_, end);
}

}  // namespace gufo::models::muse_glimmer::rocm
