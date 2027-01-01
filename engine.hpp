#ifndef GUFO_MODELS_MUSE_GLIMMER_ENGINE_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_ENGINE_HPP_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "hip/device_model.hpp"
#include "hip/draft_model.hpp"
#include "hip/drafter.hpp"
#include "hip/executor.hpp"
#include "weights.hpp"

namespace gufo::models::muse_glimmer {

/// Told before a session overwrites positions [first, end) of its cache, while
/// the old ones can still be read. `end` may pass the context's end.
class WriteHook {
public:
  virtual ~WriteHook() = default;
  virtual void BeforeWrite(std::uint32_t first, std::uint32_t end) = 0;
};

/// One conversation. No device work is pending between engine calls.
struct Session {
  std::unique_ptr<rocm::KvCache> cache;
  std::uint32_t position{0};  ///< evaluated tokens
  /// End of the positions ever written, which an abandoned prefill leaves
  /// past `position`; a ring holds those before it.
  std::uint32_t written{0};
  std::vector<float> logits;  ///< after the last token; empty at the start
  WriteHook* hook{nullptr};
};

struct EngineOptions {
  std::uint32_t max_context{0};
  std::uint32_t pass_rows{2048};  ///< Most tokens of one prefill pass.
  /// Memory for the global layers' keys and values of all sessions, which are
  /// pruned when it is used up. 0: each session takes that of its context.
  /// Nothing: with Meta's INT4 on an integrated GPU, whatever `kv_room` leaves
  /// once the engine has its memory; otherwise 0.
  std::optional<std::size_t> kv_budget{0};
  rocm::KvPool::Room kv_room{rocm::MeasureKvRoom};
};

/// The language model and its sessions' forwards. Prefill and decode have
/// their own scratch, so other sessions may decode between the layers of a
/// prefill; calls must be serialized otherwise.
class Engine {
public:
  static constexpr std::uint32_t kMaxBatch = 8;
  /// Most tokens of one session in a Verify, and its most drafts.
  static constexpr std::uint32_t kMaxSessionRows = rocm::kMaxGemvRows;
  static constexpr std::uint32_t kMaxDrafts = rocm::kDraftBlock - 1;
  /// Most sessions of one Draft.
  static constexpr std::uint32_t kMaxDraftSessions = kMaxBatch;

  /// `draft` may be null. Throws std::runtime_error when device memory runs
  /// out.
  Engine(std::unique_ptr<rocm::DeviceModel> model,
         std::unique_ptr<rocm::DraftModel> draft, EngineOptions options);

  [[nodiscard]] std::unique_ptr<Session> NewSession() const;

  struct PrefillControl {
    /// Layer groups to split the pass into; `yield` runs between them.
    std::size_t groups{1};
    std::function<void()> yield;
    std::function<bool()> cancelled;
    /// Token counts inside the pass, ascending, at which `reached` sees the
    /// session as if the pass ended there.
    std::span<const std::size_t> boundaries;
    std::function<void(std::size_t index)> reached;
    /// Rows that replace embeddings, such as an image's; must outlive the call.
    std::span<const rocm::Executor::InputRows> inputs;
  };
  /// Appends up to pass_rows tokens. False when cancelled, which leaves the
  /// session where it was.
  bool Prefill(Session& session, std::span<const std::int32_t> tokens,
               const PrefillControl& control);
  /// Appends one token to each of up to kMaxBatch sessions.
  void Decode(std::span<Session* const> sessions,
              std::span<const std::int32_t> tokens);

  struct Sequence {
    Session* session;
    std::span<const std::int32_t> tokens;
  };
  /// Most tokens of one Verify. The wide products give a row the bits of the
  /// narrow ones.
  static constexpr std::uint32_t kMaxVerifyRows = 2 * rocm::kMaxGemvRows;
  /// Evaluates each session's next tokens, kMaxVerifyRows in all, and leaves
  /// the sessions where they were. Each row's logits are exactly those of
  /// decoding the tokens one at a time.
  void Verify(std::span<const Sequence> sequences);
  /// Logits after token `row` of the last Verify, counting through all
  /// sequences.
  [[nodiscard]] std::span<const float> VerifiedLogits(std::size_t row) const;
  /// Moves a session past the verified token of `row`, its next one.
  void Accept(Session& session, std::size_t row) const;

  [[nodiscard]] bool has_drafter() const { return drafter_ != nullptr; }
  struct DraftRequest {
    Session* session;
    std::int32_t anchor;  ///< The token that comes next.
  };
  /// Drafts after each session's anchor; see Lattice.
  void Draft(std::span<const DraftRequest> requests);
  [[nodiscard]] rocm::DraftLattice Lattice(std::size_t request) const {
    return drafter_->Lattice(request);
  }

  [[nodiscard]] const Config& config() const { return model_->config; }
  [[nodiscard]] const EngineOptions& options() const { return options_; }
  /// Null without a drafter.
  [[nodiscard]] const DraftConfig* draft_config() const {
    return draft_ ? &draft_->config : nullptr;
  }
  [[nodiscard]] std::size_t WeightBytes() const {
    return model_->bytes + (draft_ ? draft_->bytes : 0);
  }
  [[nodiscard]] std::size_t SessionBytes() const {
    return prefill_.CacheBytes(options_.max_context);
  }
  /// Null without a budget.
  [[nodiscard]] rocm::KvPool* pool() const { return pool_.get(); }
  /// Bytes of a budget that one session cannot do without.
  [[nodiscard]] std::size_t LeastKvBytes() const;
  [[nodiscard]] std::uint32_t RingRows() const {
    return prefill_.RingRows(options_.max_context);
  }

private:
  static void Announce(Session& session, std::uint32_t rows);

  std::unique_ptr<rocm::DeviceModel> model_;
  std::unique_ptr<rocm::DraftModel> draft_;
  EngineOptions options_;
  std::shared_ptr<rocm::KvPool> pool_;  ///< with a budget
  rocm::Executor prefill_, decode_;
  std::unique_ptr<rocm::Drafter> drafter_;
  std::vector<float> rows_;
};

}  // namespace gufo::models::muse_glimmer

#endif  // GUFO_MODELS_MUSE_GLIMMER_ENGINE_HPP_
