#ifndef GUFO_MODELS_MUSE_GLIMMER_HIP_EXECUTOR_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_HIP_EXECUTOR_HPP_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "hip/device_model.hpp"
#include "hip/draft_model.hpp"
#include "hip/hia.hpp"
#include "hip/kv_pool.hpp"
#include "hip/layers.hpp"

namespace gufo::models::muse_glimmer::rocm {

/// Rows a checkpoint's chunk of sliding keys and values holds. The ring keeps
/// one more than the window needs, so a checkpoint inside a forward's rows can
/// still be read after it.
inline constexpr std::uint32_t kCheckpointRows = 64;

/// One session's keys and values. Global layers keep every position; sliding
/// layers keep a ring that holds the window behind any forward, so moving
/// back by up to the executor's max_rows needs no copy.
struct KvCache {
  KvCache() = default;
  ~KvCache();
  KvCache(const KvCache&) = delete;
  KvCache& operator=(const KvCache&) = delete;

  std::vector<KvView> layers;
  /// The drafter's layers, rings like the sliding ones.
  std::vector<KvView> draft;
  std::uint32_t max_context{0};
  std::size_t bytes{0};
  void* allocation{nullptr};
  HiaCache hia;
  /// The rows of the global layers, when there is a budget for them; not part
  /// of `bytes`.
  std::unique_ptr<KvBlocks> blocks;
};

/// Runs the language model on one stream. Scratch is shared by every cache;
/// calls must be serialized.
class Executor {
public:
  /// `max_rows` bounds one Forward, and `max_context` every cache. With
  /// `draft`, every Forward also computes the drafter's context at its
  /// positions. With `pool`, caches take the rows of their global layers from
  /// it. Throws std::runtime_error when device memory runs out.
  Executor(const DeviceModel& model, std::uint32_t max_rows,
           std::uint32_t max_logit_rows, std::uint32_t max_context,
           const DraftModel* draft = nullptr,
           std::shared_ptr<KvPool> pool = nullptr);
  ~Executor();
  Executor(const Executor&) = delete;
  Executor& operator=(const Executor&) = delete;

  /// Null with `*error` set when device memory runs out.
  [[nodiscard]] std::unique_ptr<KvCache> CreateCache(std::uint32_t max_context,
                                                     std::string* error) const;
  [[nodiscard]] std::size_t CacheBytes(std::uint32_t max_context) const;
  /// Positions the ring of a sliding or draft layer holds.
  [[nodiscard]] std::uint32_t RingRows(std::uint32_t max_context) const;

  /// Evaluates `tokens` at positions first_position onwards and computes the
  /// logits of the last `logit_rows`. `cache` must hold every position before
  /// them. Up to kMaxGemvRows tokens, a row does not depend on the batch.
  void Forward(KvCache& cache, std::span<const std::int32_t> tokens,
               std::uint32_t first_position, std::uint32_t logit_rows);

  /// `count` device rows [count][hidden], normalized like embeddings, in place
  /// of those of a run's tokens from `row` on.
  struct InputRows {
    const float* data;
    std::uint32_t row;
    std::uint32_t count;
  };
  /// `rows` consecutive positions of one cache.
  struct Run {
    KvCache* cache;
    std::uint32_t rows;
    std::uint32_t first_position;
    std::span<const InputRows> inputs{};
  };
  /// Called after each layer but the last, which may still be running. False
  /// abandons the forward.
  using Between = std::function<bool(std::uint32_t layer)>;
  /// Evaluates runs of different caches together; `tokens` concatenates
  /// theirs. False when `between` abandoned it: the runs' positions are then
  /// partly written.
  bool Forward(std::span<const Run> runs, std::span<const std::int32_t> tokens,
               std::uint32_t logit_rows, const Between& between = {});
  /// Computes the logits of one row of the last Forward instead.
  void SelectLogits(std::uint32_t row);
  void Synchronize() const;

  /// Receives the residual rows [rows][hidden] after each layer of every
  /// Forward: device memory, valid until the layer after it runs on `stream`.
  using Tap = std::function<void(std::uint32_t layer, const float* rows,
                                 std::uint32_t count, hipStream_t stream)>;
  void SetTap(Tap tap) { tap_ = std::move(tap); }

  /// Waits for the last Forward and copies its logits, [logit_rows][vocab].
  void ReadLogits(std::vector<float>* out);
  /// Waits for the last Forward and returns the best token of each logit row.
  [[nodiscard]] std::vector<std::int32_t> ReadArgmax();

private:
  void Layer(std::span<const Run> runs, std::uint32_t index,
             std::uint32_t rows);
  /// The same for a GGUF model: FP32 activations, no trained rounding.
  void LayerGguf(std::span<const Run> runs, std::uint32_t index,
                 std::uint32_t rows);
  /// Adds layer `index`'s output to the fused features; after the last one
  /// the drafter reads, stores its keys and values.
  void FuseDraft(std::span<const Run> runs, std::uint32_t index,
                 std::uint32_t rows);
  void Logits(std::uint32_t first_row, std::uint32_t rows);

  const DeviceModel& model_;
  const DraftModel* draft_;
  std::shared_ptr<KvPool> pool_;
  Tap tap_;
  std::uint32_t max_rows_, max_logit_rows_, max_context_;
  std::uint32_t last_rows_{0}, last_logit_rows_{0};
  hipStream_t stream_{nullptr};
  void* scratch_{nullptr};
  std::int32_t* tokens_{nullptr};  ///< Host memory the device reads.
  std::int32_t* argmax_{nullptr};  ///< Host memory the device writes.
  float *x_{nullptr}, *hidden_{nullptr};
  float *q_{nullptr}, *k_{nullptr}, *v_{nullptr};
  float *attn_gate_{nullptr}, *attn_{nullptr}, *partials_{nullptr};
  float* hia_{nullptr};  ///< HiaScratchFloats, when it is on
  std::uint16_t* q_half_{nullptr};
  float *gate_{nullptr}, *up_{nullptr}, *logits_{nullptr};
  float* xn_{nullptr};  ///< GGUF: the normalized input of a projection
  Q8Activations q8_act_{};
  DeviceActivations act_;
  float *fused_{nullptr}, *fused_part_{nullptr};
  DeviceActivations draft_act_;
};

}  // namespace gufo::models::muse_glimmer::rocm

#endif  // GUFO_MODELS_MUSE_GLIMMER_HIP_EXECUTOR_HPP_
