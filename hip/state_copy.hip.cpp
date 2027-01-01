#include "hip/state_copy.hpp"

#include "hip/device.hip.hpp"

namespace gufo::models::muse_glimmer::rocm {
namespace {

/// One block per (position, layer); a thread moves pairs of components.
template<bool kLoad>
__global__ void __launch_bounds__(kThreads)
    StateKernel(StateRows s, std::uint32_t first, std::uint32_t* rows) {
  const std::uint32_t layer = blockIdx.x % s.count;
  const std::uint32_t row = blockIdx.x / s.count;
  const std::uint32_t position = first + row;
  const std::uint32_t slot = position % kKeyTile;
  const KvView view = s.layers[layer];
  if (Pruned(view.map, position / kHiaChunk))
    return;
  const std::size_t tile =
      std::size_t{PackedTile(view.map, view.ring_tiles, position / kKeyTile)} *
      s.kv_heads;
  if (view.packed) {
    // Per head: 16 uint32_t codes + 4 uint32_t meta = 20 uint32_t, for K and V.
    constexpr std::uint32_t kCodesPerHead = kHeadDim / 8;               // 16
    constexpr std::uint32_t kWordsPerHead = kCodesPerHead + kKvGroups;  // 20
    const std::uint32_t words = 2 * s.kv_heads * kWordsPerHead;
    std::uint32_t* const line = rows + std::size_t{blockIdx.x} * words;
    for (std::uint32_t w = threadIdx.x; w < words; w += kThreads) {
      const std::uint32_t h = w / kWordsPerHead;
      const std::uint32_t off = w % kWordsPerHead;
      const bool value = h >= s.kv_heads;
      const std::uint32_t head = value ? h - s.kv_heads : h;
      const std::size_t slot_base = (tile + head) * kKeyTile + slot;
      std::uint32_t* ptr =
          off < kCodesPerHead
              ? reinterpret_cast<std::uint32_t*>(value ? view.v : view.k) +
                    slot_base * kCodesPerHead + off
              : (value ? view.v_meta : view.k_meta) + slot_base * kKvGroups +
                    (off - kCodesPerHead);
      if constexpr (kLoad)
        *ptr = line[w];
      else
        line[w] = *ptr;
    }
    return;
  }
  const std::uint32_t pairs = s.kv_heads * kHeadDim;  // keys and values
  std::uint32_t* const line = rows + std::size_t{blockIdx.x} * pairs;
  for (std::uint32_t p = threadIdx.x; p < pairs; p += kThreads) {
    const std::uint32_t head = p / (kHeadDim / 2);
    const std::uint32_t dim = p % (kHeadDim / 2) * 2;
    const bool value = head >= s.kv_heads;
    const std::size_t base =
        (tile + (value ? head - s.kv_heads : head)) * kKeyTile * kHeadDim;
    std::uint16_t* const a = value ? view.v + base + dim * kKeyTile + slot
                                   : view.k + base + slot * kHeadDim + dim;
    std::uint16_t* const b = a + (value ? kKeyTile : 1);
    if constexpr (kLoad) {
      const std::uint32_t both = line[p];
      *a = static_cast<std::uint16_t>(both);
      *b = static_cast<std::uint16_t>(both >> 16);
    } else {
      line[p] = *a | std::uint32_t{*b} << 16;
    }
  }
}

/// One block per position; rows of chunks that are not pruned are left alone.
template<bool kLoad>
__global__ void __launch_bounds__(kThreads)
    SummaryKernel(const std::uint32_t* map, HiaLayer sums, std::uint32_t layer,
                  std::uint32_t count, std::uint32_t kv_heads,
                  std::uint32_t first, std::uint32_t* rows) {
  constexpr std::uint32_t kCodesPerHead = kHeadDim / 8;
  constexpr std::uint32_t kWordsPerHead = kCodesPerHead + kKvGroups;
  const std::uint32_t position = first + blockIdx.x;
  const std::uint32_t chunk = position / kHiaChunk;
  if (!Pruned(map, chunk))
    return;
  const std::uint32_t words = 2 * kv_heads * kWordsPerHead;
  std::uint32_t* const line =
      rows + (std::size_t{blockIdx.x} * count + layer) * words;
  // The parts, in words: the means of keys and of values, the 16 keys of alike
  // ones, their scales and their counts.
  const std::uint32_t mean = kv_heads * kHeadDim / 2;
  const std::uint32_t codes = kv_heads * kKeyTile * kCodesPerHead;
  const std::uint32_t scales = kv_heads * kKeyTile * kKvGroups;
  const std::uint32_t counts = kv_heads * kKeyTile;
  for (std::uint32_t w = threadIdx.x; w < words; w += kThreads) {
    const std::uint32_t off = w % kWordsPerHead;
    if (off >= kCodesPerHead) {
      if constexpr (!kLoad)
        line[w] = kSummaryMark;
      continue;
    }
    std::uint32_t at = position % kHiaChunk * 2 * kv_heads * kCodesPerHead +
                       w / kWordsPerHead * kCodesPerHead + off;
    if (at < 2 * mean) {
      const bool value = at >= mean;
      at %= mean;
      const std::uint32_t head = at / (kHeadDim / 2);
      const std::uint32_t dim = at % (kHeadDim / 2) * 2;
      const std::size_t base =
          (std::size_t{chunk / kKeyTile} * kv_heads + head) * kKeyTile *
          kHeadDim;
      const std::uint32_t slot = chunk % kKeyTile;
      std::uint16_t* const a =
          value ? sums.means.v + base + dim * kKeyTile + slot
                : sums.means.k + base + slot * kHeadDim + dim;
      std::uint16_t* const b = a + (value ? kKeyTile : 1);
      if constexpr (kLoad) {
        *a = static_cast<std::uint16_t>(line[w]);
        *b = static_cast<std::uint16_t>(line[w] >> 16U);
      } else {
        line[w] = *a | std::uint32_t{*b} << 16U;
      }
      continue;
    }
    at -= 2 * mean;
    std::uint32_t* place = nullptr;
    if (at < codes)
      place = reinterpret_cast<std::uint32_t*>(sums.subs.k) +
              std::size_t{chunk} * codes + at;
    else if (at < codes + scales)
      place = sums.subs.k_meta + std::size_t{chunk} * scales + (at - codes);
    else if (at < codes + scales + counts)
      place = reinterpret_cast<std::uint32_t*>(sums.sub_bias) +
              std::size_t{chunk} * counts + (at - codes - scales);
    if constexpr (kLoad) {
      if (place != nullptr)
        *place = line[w];
    } else {
      line[w] = place != nullptr ? *place : 0U;
    }
  }
}

}  // namespace

void CopyStateOut(const StateRows& state, std::uint32_t first,
                  std::uint32_t rows, void* out, hipStream_t stream) {
  StateKernel<false><<<rows * state.count, kThreads, 0, stream>>>(
      state, first, static_cast<std::uint32_t*>(out));
  CheckLaunch("CopyStateOut");
}

void CopyStateIn(const StateRows& state, std::uint32_t first,
                 std::uint32_t rows, const void* in, hipStream_t stream) {
  StateKernel<true><<<rows * state.count, kThreads, 0, stream>>>(
      state, first,
      const_cast<std::uint32_t*>(static_cast<const std::uint32_t*>(in)));
  CheckLaunch("CopyStateIn");
}

void CopySummariesOut(const StateRows& state, std::uint32_t layer,
                      const HiaLayer& sums, std::uint32_t first,
                      std::uint32_t rows, void* out, hipStream_t stream) {
  SummaryKernel<false><<<rows, kThreads, 0, stream>>>(
      state.layers[layer].map, sums, layer, state.count, state.kv_heads, first,
      static_cast<std::uint32_t*>(out));
  CheckLaunch("CopySummariesOut");
}

void CopySummariesIn(const StateRows& state, std::uint32_t layer,
                     const HiaLayer& sums, std::uint32_t first,
                     std::uint32_t rows, const void* in, hipStream_t stream) {
  SummaryKernel<true><<<rows, kThreads, 0, stream>>>(
      state.layers[layer].map, sums, layer, state.count, state.kv_heads, first,
      const_cast<std::uint32_t*>(static_cast<const std::uint32_t*>(in)));
  CheckLaunch("CopySummariesIn");
}

}  // namespace gufo::models::muse_glimmer::rocm
