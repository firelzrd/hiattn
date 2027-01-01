#ifndef GUFO_MODELS_MUSE_GLIMMER_HIP_STATE_COPY_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_HIP_STATE_COPY_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "hip/hia.hpp"
#include "hip/layers.hpp"

namespace gufo::models::muse_glimmer::rocm {

inline constexpr std::uint32_t kMaxStateLayers = 64;

/// The keys and values of some layers as rows, one per position:
///   [layer][key, value][kv_head][128] binary16
struct StateRows {
  KvView layers[kMaxStateLayers];
  std::uint32_t count;
  std::uint32_t kv_heads;

  [[nodiscard]] std::size_t RowBytes() const {
    return std::size_t{count} * 2 * kv_heads * kHeadDim * sizeof(std::uint16_t);
  }
};
/// Copies positions [first, first + rows) to `out` or from `in`, which must be
/// device-accessible and 4-byte aligned.
void CopyStateOut(const StateRows& state, std::uint32_t first,
                  std::uint32_t rows, void* out, hipStream_t stream);
void CopyStateIn(const StateRows& state, std::uint32_t first,
                 std::uint32_t rows, const void* in, hipStream_t stream);

/// Both leave out the rows of pruned chunks (KvView::map). These carry the
/// chunk's summaries in place of its codes, and kSummaryMark, which no row has,
/// in place of its scales. The following copy them, for one of the layers.
inline constexpr std::uint32_t kSummaryMark = 0xFFFFFFFF;
/// The first scale of a layer in a row, as an index of 32-bit words.
[[nodiscard]] constexpr std::size_t MarkWord(std::uint32_t layer,
                                             std::uint32_t kv_heads) {
  constexpr std::uint32_t kCodes = kHeadDim / 8;
  return std::size_t{layer} * 2 * kv_heads * (kCodes + kKvGroups) + kCodes;
}
void CopySummariesOut(const StateRows& state, std::uint32_t layer,
                      const HiaLayer& sums, std::uint32_t first,
                      std::uint32_t rows, void* out, hipStream_t stream);
void CopySummariesIn(const StateRows& state, std::uint32_t layer,
                     const HiaLayer& sums, std::uint32_t first,
                     std::uint32_t rows, const void* in, hipStream_t stream);

}  // namespace gufo::models::muse_glimmer::rocm

#endif  // GUFO_MODELS_MUSE_GLIMMER_HIP_STATE_COPY_HPP_
