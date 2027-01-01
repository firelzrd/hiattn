#ifndef GUFO_MODELS_MUSE_GLIMMER_CACHE_ADAPTER_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_CACHE_ADAPTER_HPP_

#include <atomic>
#include <cstdint>
#include <gufo/ext/adapter.hpp>
#include <memory>
#include <mutex>
#include <span>
#include <utility>
#include <vector>

#include "engine.hpp"
#include "hip/state_copy.hpp"

namespace gufo::models::muse_glimmer {

class CacheAdapter;

/// One execution slot: a session, and the state of a restore into it.
class CacheSlot final : public cache::Slot, public WriteHook {
public:
  CacheSlot(CacheAdapter& adapter, cache::MutationGuard& guard,
            std::unique_ptr<Session> session);
  ~CacheSlot() override;
  [[nodiscard]] bool IsValid() const noexcept override {
    return !restoring_ && !failed_;
  }
  /// Throws unless the slot is valid.
  [[nodiscard]] Session& session();
  void BeforeWrite(std::uint32_t first, std::uint32_t end) override;

private:
  friend class CacheAdapter;
  void Release() noexcept;

  struct Metadata {
    std::uint32_t version{0};
    std::uint32_t position{0};
    std::uint32_t has_logits{0};
    std::uint32_t reserved{0};
  };

  CacheAdapter& adapter_;
  cache::MutationGuard& guard_;
  std::unique_ptr<Session> session_;
  bool restoring_{false};
  std::atomic<bool> failed_{false};
  std::vector<cache::ComponentPosition> expected_;
  std::mutex loaded_mutex_;
  /// Loaded ranges per component: rows, or bytes of private state.
  std::vector<std::vector<std::pair<std::size_t, std::size_t>>> loaded_;
  Metadata metadata_;
  std::vector<float> logits_;
  /// With a budget for keys and values: rows of a restore that hold the
  /// summaries of a pruned chunk, [global layer][chunk].
  std::vector<std::uint8_t> summaries_;
};

/// Serves sessions to Gufo's prompt cache. A checkpoint is the keys and values
/// of the global layers, those of the sliding layers inside the window, the
/// last logits and the position, and with a drafter its context in the window.
/// Of a pruned chunk its rows hold the summaries (hip/state_copy.hpp).
/// Rows are copied, never lent.
class CacheAdapter final : public cache::Adapter {
public:
  /// `identity` names the weights and everything else a checkpoint depends
  /// on. `durable`: it means the same in other processes.
  CacheAdapter(std::shared_ptr<Engine> engine, cache::Identity identity,
               bool durable);

  [[nodiscard]] std::vector<cache::BackingClass> BackingPlan(
      std::size_t ram_bytes) const override;
  [[nodiscard]] cache::Capabilities GetCapabilities() const override {
    return {.continuation = true, .persistent_encoding = durable_};
  }
  [[nodiscard]] std::span<const cache::ComponentDescriptor> Components()
      const override {
    return components_;
  }
  [[nodiscard]] cache::Identity CompatibilityIdentity() const override {
    return identity_;
  }
  [[nodiscard]] std::unique_ptr<cache::Slot> CreateSlot(
      cache::MutationGuard& guard) override;
  [[nodiscard]] std::vector<cache::ComponentPosition> Positions(
      const cache::Slot& slot) const override;
  [[nodiscard]] std::vector<cache::Rows> PlanPrefill(
      const cache::Slot& slot, cache::Rows first,
      cache::Rows end) const override;
  [[nodiscard]] std::vector<cache::ComponentPosition>
  PrefillCheckpointPositions(const cache::Slot& slot,
                             cache::Rows boundary) const override;
  void BeginRestore(
      cache::Slot& slot,
      std::span<const cache::ComponentPosition> positions) override;
  [[nodiscard]] cache::Completion CapturePrivate(
      const cache::Slot& slot, cache::ComponentId id, std::span<std::byte> out,
      cache::Stream& stream) override;
  [[nodiscard]] cache::Completion CapturePrivatePiece(
      const cache::Slot& slot, cache::ComponentId id, std::size_t offset,
      std::span<std::byte> out, cache::Stream& stream) override;
  [[nodiscard]] cache::Completion CopyRowsOut(const cache::Slot& slot,
                                              cache::ComponentId id,
                                              cache::Rows first,
                                              cache::Rows end,
                                              std::span<std::byte> out,
                                              cache::Stream& stream) override;
  [[nodiscard]] cache::Completion CopyRowsIn(cache::Slot& slot,
                                             cache::ComponentId id,
                                             cache::Rows first, cache::Rows end,
                                             std::span<const std::byte> in,
                                             cache::Stream& stream) override;
  [[nodiscard]] cache::Completion LoadPrivate(cache::Slot& slot,
                                              cache::ComponentId id,
                                              std::span<const std::byte> in,
                                              cache::Stream& stream) override;
  [[nodiscard]] cache::Completion LoadPrivatePiece(
      cache::Slot& slot, cache::ComponentId id, std::size_t offset,
      std::span<const std::byte> in, cache::Stream& stream) override;
  [[nodiscard]] bool Validate(
      cache::Slot& slot,
      std::span<const cache::ComponentPosition> positions) override;
  [[nodiscard]] bool Invalidate(cache::Slot& slot) noexcept override;

private:
  friend class CacheSlot;
  [[nodiscard]] CacheSlot& As(const cache::Slot& slot) const;
  [[nodiscard]] const cache::ComponentDescriptor& Component(
      cache::ComponentId id) const;
  [[nodiscard]] std::vector<cache::ComponentPosition> At(
      cache::Rows rows) const;
  /// Copies global rows that a pruned chunk may be among.
  [[nodiscard]] cache::Completion CopyPooledOut(const Session& session,
                                                std::uint32_t first,
                                                std::uint32_t end,
                                                std::span<std::byte> out,
                                                cache::Stream& stream) const;
  [[nodiscard]] cache::Completion CopyPooledIn(CacheSlot& slot,
                                               std::uint32_t first,
                                               std::uint32_t end,
                                               std::span<const std::byte> in,
                                               cache::Stream& stream);
  [[nodiscard]] rocm::StateRows Rows(const Session& session,
                                     cache::ComponentId id) const;

  std::shared_ptr<Engine> engine_;
  cache::Identity identity_;
  bool durable_;
  std::vector<cache::ComponentDescriptor> components_;
};

}  // namespace gufo::models::muse_glimmer

#endif  // GUFO_MODELS_MUSE_GLIMMER_CACHE_ADAPTER_HPP_
