#include "cache_adapter.hpp"

#include <algorithm>
#include <cstring>
#include <gufo/ext/transfer_pool.hpp>
#include <stdexcept>
#include <string>

namespace gufo::models::muse_glimmer {
namespace {

using cache::ComponentKind;
using cache::Rows;

constexpr std::uint32_t kMetadataVersion = 1;
constexpr cache::ComponentId kGlobal{1};
constexpr cache::ComponentId kSliding{2};
constexpr cache::ComponentId kLogits{3};
constexpr cache::ComponentId kMetadata{4};
constexpr cache::ComponentId kDraft{5};  ///< Only with a drafter.
constexpr Rows kGlobalChunk = 64;

void Check(hipError_t status) {
  if (status != hipSuccess) {
    (void)hipGetLastError();  // or the next launch would report it
    throw std::runtime_error(std::string("muse_glimmer state copy: ") +
                             hipGetErrorString(status));
  }
}

class Settled final : public cache::CompletionSignal {
public:
  [[nodiscard]] bool Ready() const noexcept override { return true; }
  [[nodiscard]] cache::TransferResult Wait() noexcept override {
    return cache::TransferResult::kSucceeded;
  }
};
cache::Completion Done() {
  return cache::Completion(std::make_unique<Settled>());
}

/// Whether kernels can use the host pointer as it is.
bool Accessible(const void* pointer) {
  hipPointerAttribute_t attributes{};
  const bool known =
      hipPointerGetAttributes(&attributes, pointer) == hipSuccess;
  (void)hipGetLastError();
  return known && attributes.type != hipMemoryTypeUnregistered &&
         attributes.devicePointer == pointer;
}

/// Runs `launch(buffer, stream)` on the cache's stream, with a pinned copy of
/// `bytes` where the device cannot reach them.
template<class Launch>
cache::Completion Copy(std::byte* bytes, std::size_t size, bool load,
                       cache::Stream& stream, const Launch& launch) {
  auto* transfer = dynamic_cast<hip::TransferStream*>(&stream);
  const hipStream_t native = transfer ? transfer->Native() : nullptr;
  if (Accessible(bytes) && Accessible(bytes + size - 1)) {
    try {
      launch(bytes, native);
    } catch (...) {
      (void)hipStreamSynchronize(native);
      throw;
    }
    if (transfer)
      return transfer->Complete();
    Check(hipStreamSynchronize(native));
    return Done();
  }
  void* memory = nullptr;
  Check(hipHostMalloc(&memory, size));
  const std::unique_ptr<void, void (*)(void*)> pinned(
      memory, [](void* p) { (void)hipHostFree(p); });
  if (load)
    std::memcpy(memory, bytes, size);
  hipError_t status = hipSuccess;
  try {
    launch(static_cast<std::byte*>(memory), native);
  } catch (...) {
    (void)hipStreamSynchronize(native);
    throw;
  }
  status = hipStreamSynchronize(native);
  Check(status);
  if (!load)
    std::memcpy(bytes, memory, size);
  return transfer ? transfer->Complete() : Done();
}

bool Covered(std::vector<std::pair<std::size_t, std::size_t>> ranges,
             std::size_t first, std::size_t end) {
  std::ranges::sort(ranges);
  for (const auto& [from, to] : ranges) {
    if (from > first)
      break;
    first = std::max(first, to);
  }
  return first >= end;
}

/// Whether a global layer's part of a row holds summaries.
bool HoldsSummaries(const std::byte* row, std::uint32_t layer,
                    std::uint32_t kv_heads) {
  std::uint32_t word = 0;
  std::memcpy(&word,
              row + rocm::MarkWord(layer, kv_heads) * sizeof(std::uint32_t),
              sizeof(word));
  return word == rocm::kSummaryMark;
}

}  // namespace

CacheSlot::CacheSlot(CacheAdapter& adapter, cache::MutationGuard& guard,
                     std::unique_ptr<Session> session)
    : adapter_(adapter), guard_(guard), session_(std::move(session)) {
  session_->hook = this;
}

CacheSlot::~CacheSlot() {
  Release();
}

Session& CacheSlot::session() {
  if (!IsValid())
    throw std::logic_error("muse_glimmer: the slot is not ready");
  return *session_;
}

void CacheSlot::BeforeWrite(std::uint32_t first, std::uint32_t end) {
  if (!IsValid())
    throw std::logic_error("muse_glimmer: the slot is not ready");
  const Rows ring = adapter_.engine_->RingRows();
  const Rows all = adapter_.engine_->options().max_context;
  for (const auto& component : adapter_.components_) {
    if (!cache::HasRows(component.kind))
      continue;
    guard_.BeforeOverwrite(component.id, first, std::min<Rows>(end, all));
    // Positions one ring earlier lose their place.
    if (component.kind == ComponentKind::kWindowRows && end > ring)
      guard_.BeforeOverwrite(component.id, first > ring ? first - ring : 0,
                             end - ring);
  }
}

void CacheSlot::Release() noexcept {
  const Rows all = adapter_.engine_->options().max_context;
  for (const auto& component : adapter_.components_) {
    if (cache::HasRows(component.kind))
      guard_.BeforeRelease(component.id, 0, all);
  }
}

CacheAdapter::CacheAdapter(std::shared_ptr<Engine> engine,
                           cache::Identity identity, bool durable)
    : engine_(std::move(engine)),
      identity_(std::move(identity)),
      durable_(durable) {
  const Config& c = engine_->config();
  const auto sliding = static_cast<std::size_t>(
      std::ranges::count_if(c.sliding, [](auto flag) { return flag != 0; }));
  const std::size_t global = c.num_layers - sliding;
  const std::size_t row = std::size_t{2} * c.KvDim() * sizeof(std::uint16_t);
  const std::size_t packed_row =
      std::size_t{2} * c.num_kv_heads *
      (rocm::kHeadDim / 2 + rocm::kKvGroups * sizeof(std::uint32_t));
  if (identity_.empty() || sliding == 0 || global == 0 ||
      std::max(sliding, global) > rocm::kMaxStateLayers)
    throw std::invalid_argument("muse_glimmer: unsupported cache layout");
  components_ = {
      {.id = kGlobal,
       // Without the trained rounding global layers hold binary16 values.
       .layout_version = c.qat_rounding ? 2U : 3U,
       .kind = ComponentKind::kAppendRows,
       .row_bytes = global * (c.qat_rounding ? packed_row : row),
       .rows_per_chunk = kGlobalChunk},
      {.id = kSliding,
       .layout_version = 1,
       .kind = ComponentKind::kWindowRows,
       .row_bytes = sliding * row,
       .rows_per_chunk = rocm::kCheckpointRows,
       .window_rows = c.sliding_window},
      {.id = kLogits,
       .layout_version = 1,
       .kind = ComponentKind::kPrivateState,
       .state_bytes = std::size_t{c.vocab_size} * sizeof(float)},
      {.id = kMetadata,
       .layout_version = 1,
       .kind = ComponentKind::kPrivateState,
       .state_bytes = sizeof(CacheSlot::Metadata)},
  };
  if (const DraftConfig* draft = engine_->draft_config())
    components_.push_back({.id = kDraft,
                           .layout_version = 1,
                           .kind = ComponentKind::kWindowRows,
                           .row_bytes = std::size_t{draft->num_layers} * 2 *
                                        draft->KvDim() * sizeof(std::uint16_t),
                           .rows_per_chunk = rocm::kCheckpointRows,
                           .window_rows = draft->sliding_window});
}

CacheSlot& CacheAdapter::As(const cache::Slot& slot) const {
  auto& out = dynamic_cast<CacheSlot&>(const_cast<cache::Slot&>(slot));
  if (&out.adapter_ != this)
    throw std::invalid_argument("slot belongs to another adapter");
  return out;
}

const cache::ComponentDescriptor& CacheAdapter::Component(
    cache::ComponentId id) const {
  if (id.value == 0 || id.value > components_.size())
    throw std::invalid_argument("no such component");
  return components_[id.value - 1];
}

std::vector<cache::ComponentPosition> CacheAdapter::At(cache::Rows rows) const {
  std::vector<cache::ComponentPosition> out;
  for (const auto& component : components_)
    out.push_back({component.id, rows});
  return out;
}

rocm::StateRows CacheAdapter::Rows(const Session& session,
                                   cache::ComponentId id) const {
  const Config& c = engine_->config();
  rocm::StateRows out{};
  if (id == kDraft) {
    out.kv_heads = engine_->draft_config()->num_kv_heads;
    for (const rocm::KvView& view : session.cache->draft)
      out.layers[out.count++] = view;
    return out;
  }
  out.kv_heads = c.num_kv_heads;
  for (std::uint32_t i = 0; i < c.num_layers; ++i) {
    if (c.IsSliding(i) == (id == kSliding))
      out.layers[out.count++] = session.cache->layers[i];
  }
  return out;
}

std::vector<cache::BackingClass> CacheAdapter::BackingPlan(
    std::size_t ram) const {
  // As Gufo's own layouts: 64 KiB pages over nine tenths of the budget.
  constexpr std::size_t page = 65536, per_block = 1024, header = 4096;
  const std::size_t budget =
      ram > (4ULL << 20) ? (ram - (4ULL << 20)) / 10 * 9 : 0;
  const std::size_t blocks =
      budget > header ? (budget - header) / (page + per_block) : 0;
  if (blocks == 0)
    return {};
  return {{page, blocks, header + blocks * per_block}};
}

std::unique_ptr<cache::Slot> CacheAdapter::CreateSlot(
    cache::MutationGuard& guard) {
  return std::make_unique<CacheSlot>(*this, guard, engine_->NewSession());
}

std::vector<cache::ComponentPosition> CacheAdapter::Positions(
    const cache::Slot& slot) const {
  return At(As(slot).session().position);
}

std::vector<cache::Rows> CacheAdapter::PlanPrefill(const cache::Slot& slot,
                                                   cache::Rows first,
                                                   cache::Rows end) const {
  (void)As(slot).session();
  if (first > end || end > engine_->options().max_context)
    throw std::invalid_argument("prefill plan out of range");
  std::vector<cache::Rows> plan;
  while (first < end) {
    first += std::min<cache::Rows>(end - first, engine_->options().pass_rows);
    plan.push_back(first);
  }
  return plan;
}

std::vector<cache::ComponentPosition> CacheAdapter::PrefillCheckpointPositions(
    const cache::Slot& slot, cache::Rows boundary) const {
  if (boundary <= As(slot).session().position ||
      boundary > engine_->options().max_context)
    throw std::invalid_argument("checkpoint out of range");
  return At(boundary);
}

cache::Completion CacheAdapter::CapturePrivate(const cache::Slot& slot,
                                               cache::ComponentId id,
                                               std::span<std::byte> out,
                                               cache::Stream& stream) {
  if (out.size() != Component(id).state_bytes)
    throw std::invalid_argument("wrong private state size");
  return CapturePrivatePiece(slot, id, 0, out, stream);
}

cache::Completion CacheAdapter::CapturePrivatePiece(const cache::Slot& slot,
                                                    cache::ComponentId id,
                                                    std::size_t offset,
                                                    std::span<std::byte> out,
                                                    cache::Stream&) {
  const Session& session = As(slot).session();
  const auto& component = Component(id);
  if (component.kind != ComponentKind::kPrivateState ||
      offset > component.state_bytes ||
      out.size() > component.state_bytes - offset)
    throw std::invalid_argument("private state out of range");
  if (id == kMetadata) {
    const CacheSlot::Metadata metadata{
        .version = kMetadataVersion,
        .position = session.position,
        .has_logits = session.logits.empty() ? 0U : 1U};
    if (session.cache->blocks)
      session.cache->blocks->Hold(session.position);
    std::memcpy(out.data(),
                reinterpret_cast<const std::byte*>(&metadata) + offset,
                out.size());
  } else if (session.logits.empty()) {
    std::ranges::fill(out, std::byte{0});
  } else {
    std::memcpy(
        out.data(),
        reinterpret_cast<const std::byte*>(session.logits.data()) + offset,
        out.size());
  }
  return Done();
}

cache::Completion CacheAdapter::CopyRowsOut(const cache::Slot& slot,
                                            cache::ComponentId id,
                                            cache::Rows first, cache::Rows end,
                                            std::span<std::byte> out,
                                            cache::Stream& stream) {
  const Session& session = As(slot).session();
  const auto& component = Component(id);
  const cache::Rows ring = engine_->RingRows();
  const cache::Rows oldest =
      id != kGlobal && session.written > ring ? session.written - ring : 0;
  if (!cache::HasRows(component.kind) || first > end ||
      end > session.position || (first < end && first < oldest) ||
      out.size() != (end - first) * component.row_bytes)
    throw std::invalid_argument("rows out of range");
  if (first == end)
    return Done();
  if (id == kGlobal && session.cache->blocks)
    return CopyPooledOut(session, static_cast<std::uint32_t>(first),
                         static_cast<std::uint32_t>(end), out, stream);
  return Copy(out.data(), out.size(), false, stream,
              [&](std::byte* bytes, hipStream_t native) {
                rocm::CopyStateOut(
                    Rows(session, id), static_cast<std::uint32_t>(first),
                    static_cast<std::uint32_t>(end - first), bytes, native);
              });
}

cache::Completion CacheAdapter::CopyPooledOut(const Session& session,
                                              std::uint32_t first,
                                              std::uint32_t end,
                                              std::span<std::byte> out,
                                              cache::Stream& stream) const {
  rocm::KvBlocks& blocks = *session.cache->blocks;
  const auto lock = blocks.pool().Lock();
  blocks.Copied(first, end);
  const rocm::StateRows rows = Rows(session, kGlobal);
  return Copy(out.data(), out.size(), false, stream,
              [&](std::byte* bytes, hipStream_t native) {
                rocm::CopyStateOut(rows, first, end - first, bytes, native);
                for (std::uint32_t i = 0; i < rows.count; ++i) {
                  bool any = false;
                  for (cache::Rows at = first / kGlobalChunk;
                       !any && at * kGlobalChunk < end; ++at)
                    any = blocks.IsPruned(i, static_cast<std::uint32_t>(at));
                  if (any)
                    rocm::CopySummariesOut(rows, i, blocks.Sums(i), first,
                                           end - first, bytes, native);
                }
                // The blocks may be another text's once the lock is gone.
                Check(hipStreamSynchronize(native));
              });
}

cache::Completion CacheAdapter::CopyPooledIn(CacheSlot& slot,
                                             std::uint32_t first,
                                             std::uint32_t end,
                                             std::span<const std::byte> in,
                                             cache::Stream& stream) {
  rocm::KvBlocks& blocks = *slot.session_->cache->blocks;
  const auto lock = blocks.pool().Lock();
  const std::size_t row = Component(kGlobal).row_bytes;
  const std::uint32_t heads = engine_->config().num_kv_heads;
  const std::size_t chunks = engine_->options().max_context / kGlobalChunk + 1;
  slot.summaries_.resize(blocks.layers() * chunks);
  std::vector<bool> any(blocks.layers());
  for (std::uint32_t at = first; at < end; ++at) {
    for (std::uint32_t i = 0; i < blocks.layers(); ++i) {
      if (HoldsSummaries(in.data() + (at - first) * row, i, heads)) {
        ++slot.summaries_[i * chunks + at / kGlobalChunk];
        any[i] = true;
      }
    }
  }
  blocks.Load(first, end, [&](std::size_t layer, std::uint32_t chunk) {
    return slot.summaries_[layer * chunks + chunk] != 0;
  });
  const rocm::StateRows rows = Rows(*slot.session_, kGlobal);
  auto done = Copy(const_cast<std::byte*>(in.data()), in.size(), true, stream,
                   [&](std::byte* bytes, hipStream_t native) {
                     rocm::CopyStateIn(rows, first, end - first, bytes, native);
                     for (std::uint32_t i = 0; i < rows.count; ++i) {
                       if (any[i])
                         rocm::CopySummariesIn(rows, i, blocks.Sums(i), first,
                                               end - first, bytes, native);
                     }
                     Check(hipStreamSynchronize(native));
                   });
  // What is loaded without a gap may be pruned to make room for the rest.
  const std::lock_guard loaded_lock(slot.loaded_mutex_);
  auto ranges = slot.loaded_[kGlobal.value - 1];
  ranges.emplace_back(first, end);
  std::ranges::sort(ranges);
  std::size_t whole = 0;
  for (const auto& [from, to] : ranges) {
    if (from > whole)
      break;
    whole = std::max(whole, to);
  }
  blocks.Loaded(static_cast<std::uint32_t>(whole));
  return done;
}

void CacheAdapter::BeginRestore(
    cache::Slot& slot, std::span<const cache::ComponentPosition> positions) {
  auto& s = As(slot);
  (void)s.session();
  if (positions.empty() ||
      positions.front().valid_rows > engine_->options().max_context)
    throw std::invalid_argument("restore out of range");
  auto expected = At(positions.front().valid_rows);
  if (positions.size() != expected.size() ||
      !std::ranges::is_permutation(positions, expected))
    throw std::invalid_argument("inconsistent restore positions");
  const cache::Rows all = engine_->options().max_context;
  for (const auto& component : components_) {
    if (cache::HasRows(component.kind))
      s.guard_.BeforeOverwrite(component.id, 0, all);
  }
  s.session_->cache->hia.Reset();
  if (s.session_->cache->blocks)
    s.session_->cache->blocks->Release();
  s.summaries_.clear();
  s.expected_ = std::move(expected);
  s.loaded_.assign(components_.size(), {});
  s.metadata_ = {};
  s.logits_.assign(engine_->config().vocab_size, 0.0F);
  s.restoring_ = true;
}

cache::Completion CacheAdapter::CopyRowsIn(cache::Slot& slot,
                                           cache::ComponentId id,
                                           cache::Rows first, cache::Rows end,
                                           std::span<const std::byte> in,
                                           cache::Stream& stream) {
  auto& s = As(slot);
  if (!s.restoring_ || s.failed_)
    throw std::logic_error("no restore is active");
  try {
    const auto& component = Component(id);
    const cache::Rows rows = s.expected_.front().valid_rows;
    if (!cache::HasRows(component.kind) || first > end || end > rows ||
        (first < end && first < cache::FirstChunkRow(component, rows)) ||
        in.size() != (end - first) * component.row_bytes)
      throw std::invalid_argument("rows out of range");
    if (first == end)
      return Done();
    const bool pooled = id == kGlobal && s.session_->cache->blocks != nullptr;
    if (id == kGlobal && !pooled && engine_->config().qat_rounding) {
      const std::uint32_t heads = engine_->config().num_kv_heads;
      const std::size_t layers =
          component.row_bytes /
          (rocm::MarkWord(1, heads) - rocm::MarkWord(0, heads)) /
          sizeof(std::uint32_t);
      for (cache::Rows at = first; at < end;
           at += kGlobalChunk - at % kGlobalChunk) {
        for (std::uint32_t i = 0; i < layers; ++i) {
          if (HoldsSummaries(in.data() + (at - first) * component.row_bytes, i,
                             heads))
            throw std::runtime_error(
                "muse_glimmer: the checkpoint has pruned rows, which need "
                "MUSE_GLIMMER_KV_BUDGET");
        }
      }
    }
    auto done =
        pooled
            ? CopyPooledIn(s, static_cast<std::uint32_t>(first),
                           static_cast<std::uint32_t>(end), in, stream)
            : Copy(const_cast<std::byte*>(in.data()), in.size(), true, stream,
                   [&](std::byte* bytes, hipStream_t native) {
                     rocm::CopyStateIn(Rows(*s.session_, id),
                                       static_cast<std::uint32_t>(first),
                                       static_cast<std::uint32_t>(end - first),
                                       bytes, native);
                   });
    const std::lock_guard lock(s.loaded_mutex_);
    s.loaded_[id.value - 1].emplace_back(first, end);
    return done;
  } catch (...) {
    s.failed_ = true;
    throw;
  }
}

cache::Completion CacheAdapter::LoadPrivate(cache::Slot& slot,
                                            cache::ComponentId id,
                                            std::span<const std::byte> in,
                                            cache::Stream& stream) {
  return LoadPrivatePiece(slot, id, 0, in, stream);
}

cache::Completion CacheAdapter::LoadPrivatePiece(cache::Slot& slot,
                                                 cache::ComponentId id,
                                                 std::size_t offset,
                                                 std::span<const std::byte> in,
                                                 cache::Stream&) {
  auto& s = As(slot);
  if (!s.restoring_ || s.failed_)
    throw std::logic_error("no restore is active");
  try {
    const auto& component = Component(id);
    if (component.kind != ComponentKind::kPrivateState ||
        offset > component.state_bytes ||
        in.size() > component.state_bytes - offset)
      throw std::invalid_argument("private state out of range");
    auto* target = id == kMetadata
                       ? reinterpret_cast<std::byte*>(&s.metadata_)
                       : reinterpret_cast<std::byte*>(s.logits_.data());
    std::memcpy(target + offset, in.data(), in.size());
    const std::lock_guard lock(s.loaded_mutex_);
    s.loaded_[id.value - 1].emplace_back(offset, offset + in.size());
    return Done();
  } catch (...) {
    s.failed_ = true;
    throw;
  }
}

bool CacheAdapter::Validate(
    cache::Slot& slot, std::span<const cache::ComponentPosition> positions) {
  auto& s = As(slot);
  if (!s.restoring_)
    throw std::logic_error("no restore is active");
  const cache::Rows rows = s.expected_.front().valid_rows;
  bool good = !s.failed_ && positions.size() == s.expected_.size() &&
              std::ranges::is_permutation(positions, s.expected_) &&
              s.metadata_.version == kMetadataVersion &&
              s.metadata_.position == rows && s.metadata_.has_logits <= 1 &&
              (s.metadata_.has_logits == 1 || rows == 0);
  for (std::size_t i = 0; good && i < components_.size(); ++i) {
    const auto& component = components_[i];
    const bool has_rows = cache::HasRows(component.kind);
    good = Covered(s.loaded_[i],
                   has_rows ? cache::FirstChunkRow(component, rows) : 0,
                   has_rows ? rows : component.state_bytes);
  }
  // Summaries are of use only when all of their chunk came.
  good = good && std::ranges::all_of(s.summaries_, [](std::uint8_t count) {
           return count == 0 || count == kGlobalChunk;
         });
  if (!good) {
    s.failed_ = true;
    return false;
  }
  Session& session = *s.session_;
  session.position = session.written = static_cast<std::uint32_t>(rows);
  if (s.metadata_.has_logits == 1)
    session.logits = std::move(s.logits_);
  else
    session.logits.clear();
  s.logits_.clear();
  s.loaded_.clear();
  s.expected_.clear();
  s.restoring_ = false;
  return true;
}

bool CacheAdapter::Invalidate(cache::Slot& slot) noexcept {
  try {
    auto& s = As(slot);
    s.Release();
    if (s.session_->cache->blocks)
      s.session_->cache->blocks->Release();
    s.session_->position = s.session_->written = 0;
    s.session_->logits.clear();
    s.expected_.clear();
    s.loaded_.clear();
    s.logits_.clear();
    s.failed_ = false;
    s.restoring_ = false;
    s.guard_.AfterReset();
    return true;
  } catch (...) {
    return false;
  }
}

}  // namespace gufo::models::muse_glimmer
