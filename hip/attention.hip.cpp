#include <algorithm>

#include "hip/attend.hip.hpp"
#include "hip/device.hip.hpp"
#include "hip/hia.hpp"
#include "hip/layers.hpp"

namespace gufo::models::muse_glimmer::rocm {
namespace {

/// A partial: each head's maximum and sum, then [head][dim] values.
constexpr std::uint32_t kPartialHead = 2 * kShare;
constexpr std::uint32_t kPartialFloats = kPartialHead + kShare * kHeadDim;

__device__ __forceinline__ State AttendRow(const AttentionArgs& a,
                                           std::uint32_t row, std::uint32_t kv,
                                           std::uint32_t from,
                                           std::uint32_t to) {
  const std::uint16_t* q =
      a.q + ((std::size_t{row} * a.kv_heads + kv) * kShare +
             threadIdx.x % kLanes % 16) *
                kHeadDim;
  return Attend(a.cache, a.kv_heads, q, kv, from, to);
}

__device__ __forceinline__ std::uint32_t FirstKey(const AttentionArgs& a,
                                                  std::uint32_t position) {
  return a.window != 0 && position + 1 > a.window ? position + 1 - a.window : 0;
}

__device__ __forceinline__ float Sigmoid(float x) {
  return 1.0F / (1.0F + expf(-x));
}

constexpr std::uint32_t kKStride = kHeadDim + 8;  // 136 halfs (4 mod 32 banks)
constexpr std::uint32_t kVStride = kKeyTile + 8;  // 24 halfs (12 mod 32 banks)

using v4u = std::uint32_t __attribute__((ext_vector_type(4)));

/// Double-buffered loader of one 16-key tile of K and V into LDS.
template<bool kPacked>
struct TileLoader;

template<>
struct TileLoader<false> {
  const std::uint16_t* k_base;
  const std::uint16_t* v_base;
  std::uint32_t ring_tiles, kv_heads, kv, tid;
  v4u k_next, v_next;

  __device__ __forceinline__ TileLoader(const KvView& c, std::uint32_t kvh,
                                        std::uint32_t h, std::uint32_t t)
      : k_base(c.k),
        v_base(c.v),
        ring_tiles(c.ring_tiles),
        kv_heads(kvh),
        kv(h),
        tid(t) {}

  __device__ __forceinline__ void Fetch(std::uint32_t tile) {
    const std::size_t base =
        (std::size_t{tile % ring_tiles} * kv_heads + kv) * kTileValues;
    k_next = reinterpret_cast<const v4u*>(k_base + base)[tid];
    v_next = reinterpret_cast<const v4u*>(v_base + base)[tid];
  }
  __device__ __forceinline__ void Commit(
      std::uint16_t (&s_k)[kKeyTile][kKStride],
      std::uint16_t (&s_v)[kHeadDim][kVStride]) const {
    const std::uint32_t k_slot = tid / (kHeadDim / 8);
    const std::uint32_t k_col = (tid % (kHeadDim / 8)) * 8;
    const std::uint32_t v_dim = tid / (kKeyTile / 8);
    const std::uint32_t v_slot = (tid % (kKeyTile / 8)) * 8;
    *reinterpret_cast<v4u*>(&s_k[k_slot][k_col]) = k_next;
    *reinterpret_cast<v4u*>(&s_v[v_dim][v_slot]) = v_next;
  }
};

template<>
struct TileLoader<true> {
  const std::uint32_t* k_codes;
  const std::uint32_t* v_codes;
  const std::uint32_t* k_meta_ptr;
  const std::uint32_t* v_meta_ptr;
  const std::uint32_t* map;
  std::uint32_t ring_tiles, kv_heads, kv, tid;
  std::uint32_t k_code, v_code, k_meta, v_meta;

  __device__ __forceinline__ TileLoader(const KvView& c, std::uint32_t kvh,
                                        std::uint32_t h, std::uint32_t t)
      : k_codes(reinterpret_cast<const std::uint32_t*>(c.k)),
        v_codes(reinterpret_cast<const std::uint32_t*>(c.v)),
        k_meta_ptr(c.k_meta),
        v_meta_ptr(c.v_meta),
        map(c.map),
        ring_tiles(c.ring_tiles),
        kv_heads(kvh),
        kv(h),
        tid(t) {}

  __device__ __forceinline__ void Fetch(std::uint32_t tile) {
    const std::size_t tb =
        std::size_t{PackedTile(map, ring_tiles, tile)} * kv_heads + kv;
    k_code = k_codes[tb * 256 + tid];
    v_code = v_codes[tb * 256 + tid];
    k_meta = k_meta_ptr[tb * 64 + (tid >> 2U)];
    v_meta = v_meta_ptr[tb * 64 + (tid >> 2U)];
  }
  __device__ __forceinline__ void Commit(
      std::uint16_t (&s_k)[kKeyTile][kKStride],
      std::uint16_t (&s_v)[kHeadDim][kVStride]) const {
    const std::uint32_t slot = tid >> 4U;
    const std::uint32_t chunk = tid & 15U;
    const float ks = Half(static_cast<std::uint16_t>(k_meta));
    const float ko = Half(static_cast<std::uint16_t>(k_meta >> 16U));
    const auto pack2 = [&](std::uint32_t code, std::uint32_t shift, float s,
                           float o) {
      const std::uint16_t a = __builtin_bit_cast(
          std::uint16_t,
          SaturateToHalf((static_cast<float>((code >> shift) & 15U) + o) * s));
      const std::uint16_t b = __builtin_bit_cast(
          std::uint16_t,
          SaturateToHalf(
              (static_cast<float>((code >> (shift + 4U)) & 15U) + o) * s));
      return std::uint32_t{a} | (std::uint32_t{b} << 16U);
    };
    const v4u kv4{pack2(k_code, 0U, ks, ko), pack2(k_code, 8U, ks, ko),
                  pack2(k_code, 16U, ks, ko), pack2(k_code, 24U, ks, ko)};
    *reinterpret_cast<v4u*>(&s_k[slot][chunk * 8]) = kv4;

    const float vs = Half(static_cast<std::uint16_t>(v_meta));
    const float vo = Half(static_cast<std::uint16_t>(v_meta >> 16U));
    // XOR spreads the 8 row writes across LDS banks without conflicts.
#pragma unroll
    for (std::uint32_t i = 0; i < 8; ++i) {
      const std::uint32_t j = i ^ (chunk & 7U);
      const __half vh = SaturateToHalf(
          (static_cast<float>((v_code >> (4U * j)) & 15U) + vo) * vs);
      s_v[chunk * 8 + j][slot] = __builtin_bit_cast(std::uint16_t, vh);
    }
  }
};

/// Attends one 16-key tile staged in LDS for 16 query heads of one row.
/// With kBias, `bias` [16] is added to the scores of its keys.
template<bool kBias = false>
__device__ __forceinline__ void AttendTile(
    const std::uint16_t (&s_k)[kKeyTile][kKStride],
    const std::uint16_t (&s_v)[kHeadDim][kVStride],
    const v16h (&query)[kSlices], State* st, std::uint32_t first,
    std::uint32_t from, std::uint32_t to, const float* bias = nullptr) {
  const std::uint32_t lane = threadIdx.x % kLanes;
  const std::uint32_t sub = lane % 16;
  const std::uint32_t half = lane / 16;
  const std::uint16_t* k = s_k[sub];
  v8f score{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
  for (std::uint32_t d = 0; d < kSlices; ++d)
    score = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Load(k + d * 16),
                                                       query[d], score);
  float top = st->top;
#pragma unroll
  for (std::uint32_t l = 0; l < 8; ++l) {
    const std::uint32_t key = first + 2 * l + half;
    if constexpr (kBias)
      score[l] += bias[2 * l + half];
    if (key < from || key >= to)
      score[l] = -INFINITY;
    top = fmaxf(top, score[l]);
  }
  top = fmaxf(top, __shfl_xor(top, 16, 32));
  const float decay = __builtin_amdgcn_exp2f(st->top - top);
  st->top = top;
  _Float16 mine[8];
  float sum = 0.0F;
#pragma unroll
  for (std::uint32_t l = 0; l < 8; ++l) {
    const float p = __builtin_amdgcn_exp2f(score[l] - top);
    sum += p;
    mine[l] = static_cast<_Float16>(p);
  }
  sum += __shfl_xor(sum, 16, 32);
  st->sum = fmaf(st->sum, decay, sum);
  v16h weights;
#pragma unroll
  for (std::uint32_t n = 0; n < 4; ++n) {
    std::uint32_t own;
    __builtin_memcpy(&own, &mine[2 * n], 4);
    const auto other =
        static_cast<std::uint32_t>(__shfl_xor(static_cast<int>(own), 16, 32));
    const std::uint32_t even = half == 0 ? own : other;
    const std::uint32_t odd = half == 0 ? other : own;
    const std::uint32_t words[2] = {(even & 0xFFFFU) | (odd << 16),
                                    (even >> 16) | (odd & 0xFFFF0000U)};
    _Float16 four[4];
    __builtin_memcpy(four, words, 8);
#pragma unroll
    for (std::uint32_t i = 0; i < 4; ++i)
      weights[4 * n + i] = four[i];
  }
  if (first >= from && first + kKeyTile <= to) {
#pragma unroll
    for (std::uint32_t d = 0; d < kSlices; ++d)
      st->values[d] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
          Load(s_v[d * 16 + sub]), weights, st->values[d] * decay);
  } else {
    v8u keep;
#pragma unroll
    for (std::uint32_t n = 0; n < 8; ++n) {
      const std::uint32_t key = first + 2 * n;
      keep[n] = (key >= from && key < to ? 0xFFFFU : 0U) |
                (key + 1 >= from && key + 1 < to ? 0xFFFF0000U : 0U);
    }
#pragma unroll
    for (std::uint32_t d = 0; d < kSlices; ++d) {
      const v16h kept = __builtin_bit_cast(
          v16h, __builtin_bit_cast(v8u, Load(s_v[d * 16 + sub])) & keep);
      st->values[d] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
          kept, weights, st->values[d] * decay);
    }
  }
}

/// Task (row, kv head, segment), rows running fastest: the rows of a segment
/// read its keys together.
__global__ void __launch_bounds__(kThreads)
    PartialKernel(AttentionArgs a, std::uint32_t first_segment,
                  std::uint32_t segments) {
  const std::uint32_t lane = threadIdx.x % kLanes;
  const std::uint32_t task = blockIdx.x * kWaves + threadIdx.x / kLanes;
  if (task >= a.rows * a.kv_heads * segments)
    return;
  const std::uint32_t row = task % a.rows;
  const std::uint32_t kv = task / a.rows % a.kv_heads;
  const std::uint32_t index = task / a.rows / a.kv_heads;
  const std::uint32_t position = a.first_position + row;
  const std::uint32_t start = a.segments.Start(first_segment + index);
  const std::uint32_t end = a.segments.Start(first_segment + index + 1);
  const std::uint32_t from = max(FirstKey(a, position), start);
  const std::uint32_t to = min(position + 1, end);
  float* out =
      a.partials + ((std::size_t{row} * a.kv_heads + kv) * segments + index) *
                       kPartialFloats;
  const std::uint32_t sub = lane % 16;
  if (from >= to) {
    if (lane < 16) {
      out[sub] = -INFINITY;
      out[kShare + sub] = 0.0F;
    }
    return;
  }
  const State st = AttendRow(a, row, kv, from, to);
  if (lane < 16) {
    out[sub] = st.top;
    out[kShare + sub] = st.sum;
  }
#pragma unroll
  for (std::uint32_t d = 0; d < kSlices; ++d) {
#pragma unroll
    for (std::uint32_t l = 0; l < 8; ++l)
      out[kPartialHead + sub * kHeadDim + d * 16 + 2 * l + lane / 16] =
          st.values[d][l];
  }
}

/// Multi-row partial: block (row group of up to 8, kv head, segment). All waves
/// share each 16-key K/V tile through double-buffered LDS, preserving exact
/// per-row bits.
template<bool kPacked>
__global__ void __launch_bounds__(kThreads, 2)
    PartialSharedKernel(AttentionArgs a, std::uint32_t first_segment,
                        std::uint32_t segments) {
  __shared__ std::uint16_t s_k[2][kKeyTile][kKStride];
  __shared__ std::uint16_t s_v[2][kHeadDim][kVStride];

  const std::uint32_t row_groups = (a.rows + kWaves - 1) / kWaves;
  const std::uint32_t row0 = (blockIdx.x % row_groups) * kWaves;
  const std::uint32_t kv = blockIdx.x / row_groups % a.kv_heads;
  const std::uint32_t index = blockIdx.x / row_groups / a.kv_heads;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t wave = tid / kLanes;
  const std::uint32_t lane = tid % kLanes;
  const std::uint32_t sub = lane % 16;
  const std::uint32_t half = lane / 16;
  const std::uint32_t row = row0 + wave;
  const bool live = row < a.rows;

  const std::uint32_t start = a.segments.Start(first_segment + index);
  const std::uint32_t end = a.segments.Start(first_segment + index + 1);
  const std::uint32_t last_row = min(row0 + kWaves - 1, a.rows - 1);
  const std::uint32_t block_from =
      max(FirstKey(a, a.first_position + row0), start);
  const std::uint32_t block_to = min(a.first_position + last_row + 1, end);

  float* out =
      live ? a.partials +
                 ((std::size_t{row} * a.kv_heads + kv) * segments + index) *
                     kPartialFloats
           : nullptr;
  if (block_from >= block_to) {
    if (live && lane < 16) {
      out[sub] = -INFINITY;
      out[kShare + sub] = 0.0F;
    }
    return;
  }

  const std::uint32_t position = a.first_position + (live ? row : last_row);
  const std::uint32_t from = max(FirstKey(a, position), start);
  const std::uint32_t to = min(position + 1, end);
  const bool active = live && from < to;

  v16h query[kSlices];
  State st;
  st.top = -INFINITY;
  st.sum = 0.0F;
  const std::uint16_t* q_ptr =
      a.q + ((std::size_t{live ? row : 0} * a.kv_heads + kv) * kShare + sub) *
                kHeadDim;
#pragma unroll
  for (std::uint32_t d = 0; d < kSlices; ++d) {
    st.values[d] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    query[d] = Load(q_ptr + d * 16);
  }

  const std::uint32_t first_tile = block_from / kKeyTile;
  const std::uint32_t end_tile = (block_to + kKeyTile - 1) / kKeyTile;
  TileLoader<kPacked> loader(a.cache, a.kv_heads, kv, tid);

  loader.Fetch(first_tile);
  loader.Commit(s_k[0], s_v[0]);
  if (first_tile + 1 < end_tile)
    loader.Fetch(first_tile + 1);

  for (std::uint32_t tile = first_tile; tile < end_tile; ++tile) {
    const std::uint32_t stage = (tile - first_tile) & 1U;
    __syncthreads();
    if (tile + 1 < end_tile)
      loader.Commit(s_k[stage ^ 1U], s_v[stage ^ 1U]);
    if (tile + 2 < end_tile)
      loader.Fetch(tile + 2);
    __builtin_amdgcn_sched_barrier(0);

    const std::uint32_t first = tile * kKeyTile;
    if (!active || first >= to || first + kKeyTile <= from)
      continue;
    AttendTile(s_k[stage], s_v[stage], query, &st, first, from, to);
  }

  if (!live)
    return;
  if (!active) {
    if (lane < 16) {
      out[sub] = -INFINITY;
      out[kShare + sub] = 0.0F;
    }
    return;
  }
  if (lane < 16) {
    out[sub] = st.top;
    out[kShare + sub] = st.sum;
  }
#pragma unroll
  for (std::uint32_t d = 0; d < kSlices; ++d) {
#pragma unroll
    for (std::uint32_t l = 0; l < 8; ++l)
      out[kPartialHead + sub * kHeadDim + d * 16 + 2 * l + half] =
          st.values[d][l];
  }
}

/// One block per (row, kv head); a thread owns 8 components of one head.
__global__ void __launch_bounds__(kThreads)
    MergeKernel(AttentionArgs a, std::uint32_t segments) {
  const std::uint32_t head = threadIdx.x / 16;
  const std::uint32_t dim = threadIdx.x % 16 * 8;
  const float* in =
      a.partials + std::size_t{blockIdx.x} * segments * kPartialFloats;
  float top = -INFINITY;
  for (std::uint32_t s = 0; s < segments; ++s)
    top = fmaxf(top, in[std::size_t{s} * kPartialFloats + head]);
  float sum = 0.0F;
  float value[8] = {};
  for (std::uint32_t s = 0; s < segments; ++s) {
    const float* part = in + std::size_t{s} * kPartialFloats;
    const float part_sum = part[kShare + head];
    if (part_sum == 0.0F)
      continue;
    const float weight = __builtin_amdgcn_exp2f(part[head] - top);
    sum = fmaf(part_sum, weight, sum);
#pragma unroll
    for (std::uint32_t i = 0; i < 8; ++i)
      value[i] = fmaf(part[kPartialHead + head * kHeadDim + dim + i], weight,
                      value[i]);
  }
  const std::size_t at =
      (std::size_t{blockIdx.x} * kShare + head) * kHeadDim + dim;
#pragma unroll
  for (std::uint32_t i = 0; i < 8; ++i)
    a.out[at + i] = value[i] / sum * Sigmoid(a.gate[at + i]);
}

/// One block per row (kv_heads == 2, 4096 dims = 16 groups of 256): merges
/// segments for both KV heads and fuses QuantizeActivationRows in one launch.
__global__ void __launch_bounds__(kThreads)
    MergeQuantizeKernel(AttentionArgs a, std::uint32_t segments) {
  __shared__ float scratch[kWaves];
  const std::uint32_t row = blockIdx.x;
  const std::uint32_t wave = threadIdx.x / kLanes;
  const std::uint32_t lane = threadIdx.x % kLanes;
  const std::uint32_t head = wave * 2 + lane / 16;
  const std::uint32_t dim = (lane % 16) * 8;
  float values[2][8];
  float top = 0.0F;
#pragma unroll
  for (std::uint32_t kv = 0; kv < 2; ++kv) {
    const float* in =
        a.partials + std::size_t{row * 2 + kv} * segments * kPartialFloats;
    float best = -INFINITY;
    for (std::uint32_t s = 0; s < segments; ++s)
      best = fmaxf(best, in[std::size_t{s} * kPartialFloats + head]);
    float sum = 0.0F;
    float acc[8] = {};
    for (std::uint32_t s = 0; s < segments; ++s) {
      const float* part = in + std::size_t{s} * kPartialFloats;
      const float part_sum = part[kShare + head];
      if (part_sum == 0.0F)
        continue;
      const float weight = __builtin_amdgcn_exp2f(part[head] - best);
      sum = fmaf(part_sum, weight, sum);
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i)
        acc[i] = fmaf(part[kPartialHead + head * kHeadDim + dim + i], weight,
                      acc[i]);
    }
    const std::size_t at =
        (std::size_t{row * 2 + kv} * kShare + head) * kHeadDim + dim;
#pragma unroll
    for (std::uint32_t i = 0; i < 8; ++i) {
      const float v = acc[i] / sum * Sigmoid(a.gate[at + i]);
      values[kv][i] = v;
      top = fmaxf(top, fabsf(v));
    }
  }
  const float scale = ActivationScale(BlockMax(top, scratch));
  if (threadIdx.x == 0)
    a.out_act.scale[row] = scale;
  constexpr std::uint32_t kCols = 2 * kShare * kHeadDim;  // 4096
  constexpr std::uint32_t kGroups = kCols / kGroup;       // 16
#pragma unroll
  for (std::uint32_t kv = 0; kv < 2; ++kv)
    StoreActivationGroup(values[kv], scale, kv * kWaves + wave,
                         a.out_act.codes + std::size_t{row} * (kCols / 4),
                         a.out_act.sums + std::size_t{row} * kGroups);
}

/// Block (row group of 8, kv head): all 8 waves share each 16-key K/V tile
/// through double-buffered LDS, reducing global KV reads by 8x during prefill.
template<bool kPacked>
__global__ void __launch_bounds__(kThreads, 2) WholeKernel(AttentionArgs a) {
  __shared__ std::uint16_t s_k[2][kKeyTile][kKStride];
  __shared__ std::uint16_t s_v[2][kHeadDim][kVStride];

  const std::uint32_t row_blocks = (a.rows + kWaves - 1) / kWaves;
  const std::uint32_t row0 = (blockIdx.x % row_blocks) * kWaves;
  const std::uint32_t kv = blockIdx.x / row_blocks;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t wave = tid / kLanes;
  const std::uint32_t lane = tid % kLanes;
  const std::uint32_t sub = lane % 16;
  const std::uint32_t half = lane / 16;
  const std::uint32_t row = row0 + wave;
  const bool live = row < a.rows;

  const std::uint32_t last_row = min(row0 + kWaves - 1, a.rows - 1);
  const std::uint32_t first_tile =
      FirstKey(a, a.first_position + row0) / kKeyTile;
  const std::uint32_t end_tile =
      (a.first_position + last_row + kKeyTile) / kKeyTile;

  const std::uint32_t position = a.first_position + (live ? row : last_row);
  const std::uint32_t from = FirstKey(a, position);
  const std::uint32_t to = position + 1;

  v16h query[kSlices];
  State st;
  st.top = -INFINITY;
  st.sum = 0.0F;
  const std::uint16_t* q_ptr =
      a.q + ((std::size_t{live ? row : 0} * a.kv_heads + kv) * kShare + sub) *
                kHeadDim;
#pragma unroll
  for (std::uint32_t d = 0; d < kSlices; ++d) {
    st.values[d] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    query[d] = Load(q_ptr + d * 16);
  }

  TileLoader<kPacked> loader(a.cache, a.kv_heads, kv, tid);

  if (first_tile < end_tile) {
    loader.Fetch(first_tile);
    loader.Commit(s_k[0], s_v[0]);
    if (first_tile + 1 < end_tile)
      loader.Fetch(first_tile + 1);
  }

  for (std::uint32_t tile = first_tile; tile < end_tile; ++tile) {
    const std::uint32_t stage = (tile - first_tile) & 1U;
    __syncthreads();
    if (tile + 1 < end_tile)
      loader.Commit(s_k[stage ^ 1U], s_v[stage ^ 1U]);
    if (tile + 2 < end_tile)
      loader.Fetch(tile + 2);
    __builtin_amdgcn_sched_barrier(0);

    const std::uint32_t first = tile * kKeyTile;
    if (!live || first >= to || first + kKeyTile <= from)
      continue;
    AttendTile(s_k[stage], s_v[stage], query, &st, first, from, to);
  }

  if (!live)
    return;
  const std::size_t base =
      ((std::size_t{row} * a.kv_heads + kv) * kShare + sub) * kHeadDim;
#pragma unroll
  for (std::uint32_t d = 0; d < kSlices; ++d) {
#pragma unroll
    for (std::uint32_t l = 0; l < 8; ++l) {
      const std::size_t at = base + d * 16 + 2 * l + half;
      a.out[at] = st.values[d][l] / st.sum * Sigmoid(a.gate[at]);
    }
  }
}

/// Block (kv head, chunk): the means of a chunk's keys and values.
__global__ void __launch_bounds__(kThreads)
    HiaMeanKernel(KvView from, KvView to, std::uint32_t kv_heads,
                  std::uint32_t first_chunk) {
  const std::uint32_t kv = blockIdx.x % kv_heads;
  const std::uint32_t chunk = first_chunk + blockIdx.x / kv_heads;
  if (Pruned(from.map, chunk))
    return;
  const bool value = threadIdx.x >= kHeadDim;
  const std::uint32_t dim = threadIdx.x % kHeadDim;
  const auto* codes =
      reinterpret_cast<const std::uint32_t*>(value ? from.v : from.k);
  const std::uint32_t* meta = value ? from.v_meta : from.k_meta;
  float sum = 0.0F;
  for (std::uint32_t i = 0; i < kHiaChunk; ++i) {
    const std::uint32_t key = chunk * kHiaChunk + i;
    const std::size_t slot =
        (std::size_t{PackedTile(from.map, from.ring_tiles, key / kKeyTile)} *
             kv_heads +
         kv) *
            kKeyTile +
        key % kKeyTile;
    const std::uint32_t m = meta[slot * kKvGroups + dim / kKvGroup];
    const std::uint32_t code =
        codes[slot * (kHeadDim / 8) + dim / 8] >> (4U * (dim % 8)) & 15U;
    sum += (static_cast<float>(code) +
            Half(static_cast<std::uint16_t>(m >> 16U))) *
           Half(static_cast<std::uint16_t>(m));
  }
  const std::size_t base =
      (std::size_t{chunk / kKeyTile} * kv_heads + kv) * kTileValues;
  const std::uint32_t slot = chunk % kKeyTile;
  const __half mean = SaturateToHalf(sum / kHiaChunk);
  (value ? to.v[base + dim * kKeyTile + slot]
         : to.k[base + slot * kHeadDim + dim]) =
      __builtin_bit_cast(std::uint16_t, mean);
}

/// Block (kv head, chunk): 16 means of alike keys by k-means, starting from
/// runs of 4 neighbors, stored as a tile of packed keys.
__global__ void __launch_bounds__(kThreads)
    HiaSubKernel(KvView from, KvView to, float* counts, std::uint32_t kv_heads,
                 std::uint32_t first_chunk) {
  constexpr std::uint32_t kRounds = 6;
  __shared__ _Float16 keys[kHiaChunk][kHeadDim];
  __shared__ float means[kKeyTile][kHeadDim];
  __shared__ float gaps[kHiaChunk][kKeyTile];
  __shared__ std::uint8_t of[kHiaChunk];
  const std::uint32_t t = threadIdx.x;
  const std::uint32_t kv = blockIdx.x % kv_heads;
  const std::uint32_t chunk = first_chunk + blockIdx.x / kv_heads;
  if (Pruned(from.map, chunk))
    return;
  for (std::uint32_t i = t; i < kHiaChunk * kHeadDim; i += kThreads) {
    const std::uint32_t key = chunk * kHiaChunk + i / kHeadDim;
    const std::uint32_t dim = i % kHeadDim;
    const std::size_t slot =
        (std::size_t{PackedTile(from.map, from.ring_tiles, key / kKeyTile)} *
             kv_heads +
         kv) *
            kKeyTile +
        key % kKeyTile;
    const std::uint32_t m = from.k_meta[slot * kKvGroups + dim / kKvGroup];
    const std::uint32_t code = reinterpret_cast<const std::uint32_t*>(
                                   from.k)[slot * (kHeadDim / 8) + dim / 8] >>
                                   (4U * (dim % 8)) &
                               15U;
    keys[i / kHeadDim][dim] =
        static_cast<_Float16>((static_cast<float>(code) +
                               Half(static_cast<std::uint16_t>(m >> 16U))) *
                              Half(static_cast<std::uint16_t>(m)));
  }
  __syncthreads();
  const std::uint32_t mine = t / 16;  // the mean, 8 of whose components
  const std::uint32_t low = t % 16 * 8;
  float count = 4.0F;
  for (std::uint32_t d = low; d < low + 8; ++d) {
    float sum = 0.0F;
    for (std::uint32_t i = 0; i < 4; ++i)
      sum += static_cast<float>(keys[mine * 4 + i][d]);
    means[mine][d] = sum / 4.0F;
  }
  for (std::uint32_t round = 0; round < kRounds; ++round) {
    __syncthreads();
    const std::uint32_t key = t % kHiaChunk;
    for (std::uint32_t m = t / kHiaChunk; m < kKeyTile; m += 4) {
      float gap = 0.0F;
      for (std::uint32_t d = 0; d < kHeadDim; ++d) {
        const float x = static_cast<float>(keys[key][d]) - means[m][d];
        gap = fmaf(x, x, gap);
      }
      gaps[key][m] = gap;
    }
    __syncthreads();
    if (t < kHiaChunk) {
      std::uint32_t best = 0;
      for (std::uint32_t m = 1; m < kKeyTile; ++m)
        best = gaps[t][m] < gaps[t][best] ? m : best;
      of[t] = static_cast<std::uint8_t>(best);
    }
    __syncthreads();
    count = 0.0F;
    float sum[8] = {};
    for (std::uint32_t i = 0; i < kHiaChunk; ++i) {
      if (of[i] != mine)
        continue;
      count += 1.0F;
#pragma unroll
      for (std::uint32_t e = 0; e < 8; ++e)
        sum[e] += static_cast<float>(keys[i][low + e]);
    }
    if (count > 0.0F) {
#pragma unroll
      for (std::uint32_t e = 0; e < 8; ++e)
        means[mine][low + e] = sum[e] / count;
    }
  }
  __syncthreads();
  const std::size_t tile = std::size_t{chunk} * kv_heads + kv;
  const std::size_t slot = tile * kKeyTile + mine;
  if (low == 0)
    counts[slot] = count > 0.0F ? __builtin_amdgcn_logf(count) : -1e30F;
  // As PrepareKernel packs keys; a thread writes the word of its 8 components.
  const std::uint32_t group = low / kKvGroup;
  float high = -INFINITY, least = INFINITY;
  for (std::uint32_t d = 0; d < kKvGroup; ++d) {
    high = fmaxf(high, means[mine][group * kKvGroup + d]);
    least = fminf(least, means[mine][group * kKvGroup + d]);
  }
  const float scale = RoundToHalf(fmaxf((high - least) / 15.0F, 0x1p-14F));
  const float offset = RoundToHalf(least / scale);
  std::uint32_t word = 0;
#pragma unroll
  for (std::uint32_t e = 0; e < 8; ++e)
    word |=
        static_cast<std::uint32_t>(fminf(
            fmaxf(rintf(means[mine][low + e] / scale - offset), 0.0F), 15.0F))
        << (4U * e);
  reinterpret_cast<std::uint32_t*>(to.k)[slot * (kHeadDim / 8) + low / 8] =
      word;
  if (low % kKvGroup == 0)
    to.k_meta[slot * kKvGroups + group] =
        std::uint32_t{__builtin_bit_cast(std::uint16_t, __float2half(scale))} |
        std::uint32_t{__builtin_bit_cast(std::uint16_t, __float2half(offset))}
            << 16U;
}

/// Where the scores of a choice go, and which tiles they are of.
struct HiaScores {
  const std::uint16_t* q;
  KvView keys;        ///< packed
  const float* bias;  ///< [tile][kv_head][16] added to the scores, or null
  /// Chunks [kv_head][...] whose tiles are scored; null: tiles from `first`.
  const std::uint32_t* open;
  std::uint32_t open_stride, first;
  std::uint32_t tiles, rows, kv_heads;
  std::uint32_t row_step;  ///< rows of q from one scored row to the next
  std::uint32_t end;       ///< keys from here on do not count
  float* out;              ///< [kv_head][row * 16 + head][unit]
  std::uint32_t stride;
};

__device__ __forceinline__ v16h LoadPackedKeys(const KvView& c,
                                               std::size_t slot,
                                               std::uint32_t slice) {
  const std::uint32_t* codes = reinterpret_cast<const std::uint32_t*>(c.k) +
                               slot * (kHeadDim / 8) + slice * 2;
  const std::uint32_t m = c.k_meta[slot * kKvGroups + slice / 2];
  const float scale = Half(static_cast<std::uint16_t>(m));
  const float offset = Half(static_cast<std::uint16_t>(m >> 16U));
  v16h out;
#pragma unroll
  for (std::uint32_t i = 0; i < 16; ++i)
    out[i] = static_cast<_Float16>(
        (static_cast<float>(codes[i / 8] >> (4U * (i % 8)) & 15U) + offset) *
        scale);
  return out;
}

/// Wave (tile, row, kv head): a unit is a tile, the log2 of its summed weights.
__global__ void __launch_bounds__(kThreads) HiaScoreKernel(HiaScores s) {
  const std::uint32_t task = blockIdx.x * kWaves + threadIdx.x / kLanes;
  if (task >= s.tiles * s.rows * s.kv_heads)
    return;
  const std::uint32_t lane = threadIdx.x % kLanes;
  const std::uint32_t sub = lane % 16;
  const std::uint32_t half = lane / 16;
  const std::uint32_t row = task % s.rows;
  const std::uint32_t index = task / s.rows % s.tiles;
  const std::uint32_t kv = task / s.rows / s.tiles;
  const std::uint32_t tile =
      s.open != nullptr ? s.open[kv * s.open_stride + index / kHiaChunkTiles] *
                                  kHiaChunkTiles +
                              index % kHiaChunkTiles
                        : s.first + index;
  const std::uint16_t* q =
      s.q + ((std::size_t{row} * s.row_step * s.kv_heads + kv) * kShare + sub) *
                kHeadDim;
  const std::size_t base = std::size_t{tile} * s.kv_heads + kv;
  const std::size_t place =
      std::size_t{PackedTile(s.keys.map, s.keys.ring_tiles, tile)} *
          s.kv_heads +
      kv;
  const std::uint32_t end =
      Pruned(s.keys.map, tile / kHiaChunkTiles) ? 0 : s.end;
  v8f score{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
  for (std::uint32_t d = 0; d < kSlices; ++d) {
    const v16h k = LoadPackedKeys(s.keys, place * kKeyTile + sub, d);
    score =
        __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(k, Load(q + d * 16), score);
  }
  float* out =
      s.out +
      (std::size_t{kv} * kMaxGemvRows * kShare + row * kShare + sub) * s.stride;
  float top = -1e30F;
#pragma unroll
  for (std::uint32_t l = 0; l < 8; ++l) {
    if (s.bias != nullptr)
      score[l] += s.bias[base * kKeyTile + 2 * l + half];
    else if (tile * kKeyTile + 2 * l + half >= end)
      score[l] = -1e30F;
    top = fmaxf(top, score[l]);
  }
  top = fmaxf(top, __shfl_xor(top, 16, 32));
  float sum = 0.0F;
#pragma unroll
  for (std::uint32_t l = 0; l < 8; ++l)
    sum += __builtin_amdgcn_exp2f(score[l] - top);
  sum += __shfl_xor(sum, 16, 32);
  if (half == 0)
    out[index] = top + __builtin_amdgcn_logf(sum);
}

/// Block (kv head, query): z = log2 of the summed weights, on top of z.
__global__ void __launch_bounds__(kThreads)
    HiaTotalKernel(const float* x, std::uint32_t stride, std::uint32_t units,
                   std::uint32_t rows, float* z, bool fresh) {
  __shared__ float scratch[kWaves];
  const std::uint32_t queries = rows * kShare;
  const std::uint32_t at =
      blockIdx.x / queries * kMaxGemvRows * kShare + blockIdx.x % queries;
  const float* in = x + std::size_t{at} * stride;
  const float before = fresh ? -1e30F : z[at];
  float top = before;
  for (std::uint32_t i = threadIdx.x; i < units; i += kThreads)
    top = fmaxf(top, in[i]);
  top = BlockMax(top, scratch);
  float sum = 0.0F;
  for (std::uint32_t i = threadIdx.x; i < units; i += kThreads)
    sum += __builtin_amdgcn_exp2f(in[i] - top);
  sum = BlockSum(sum, scratch) + __builtin_amdgcn_exp2f(before - top);
  if (threadIdx.x == 0)
    z[at] = top + __builtin_amdgcn_logf(sum);
}

/// The weight of each unit over all queries; later rows count less, because
/// a draft may be wrong.
__global__ void __launch_bounds__(kThreads)
    HiaMassKernel(const float* x, std::uint32_t stride, std::uint32_t units,
                  std::uint32_t rows, std::uint32_t kv_heads, const float* z,
                  float decay, float* mass) {
  const std::uint32_t task = blockIdx.x * kThreads + threadIdx.x;
  if (task >= units * kv_heads)
    return;
  const std::uint32_t kv = task / units;
  const std::uint32_t unit = task % units;
  float total = 0.0F;
  float weight = 1.0F;
  for (std::uint32_t row = 0; row < rows; ++row, weight *= decay) {
    for (std::uint32_t head = 0; head < kShare; ++head) {
      const std::uint32_t at = (kv * kMaxGemvRows + row) * kShare + head;
      total += weight * __builtin_amdgcn_exp2f(
                            x[std::size_t{at} * stride + unit] - z[at]);
    }
  }
  mass[std::size_t{kv} * stride + unit] = total;
}

/// Block (kv head): the `count` units of the largest mass in ascending order,
/// ties in 1/32 octave going to the lower unit. With `open`, a unit is a tile
/// of those chunks, and the tile's own index is stored. Units of the chunks
/// that `map` calls pruned come last.
__global__ void __launch_bounds__(kThreads)
    HiaPickKernel(const float* mass, std::uint32_t stride, std::uint32_t units,
                  std::uint32_t count, const std::uint32_t* open,
                  std::uint32_t open_stride, std::uint32_t* out,
                  std::uint32_t out_stride, const std::uint32_t* map) {
  constexpr std::uint32_t kBins = 1024;
  __shared__ std::uint32_t bins[kBins];
  __shared__ std::uint32_t above[kThreads + 1], equal[kThreads + 1];
  __shared__ std::uint32_t cut, room;
  const std::uint32_t kv = blockIdx.x;
  const float* m = mass + std::size_t{kv} * stride;
  const auto bin = [&](std::uint32_t i) {
    const float x = __builtin_amdgcn_logf(fmaxf(m[i], 1e-30F));
    const auto usual = static_cast<std::uint32_t>(
        fminf(fmaxf((x + 24.0F) * 32.0F, 0.0F), kBins - 1.0F));
    if (map == nullptr)
      return usual;
    const std::uint32_t chunk =
        open == nullptr ? i : open[kv * open_stride + i / kHiaChunkTiles];
    return Pruned(map, chunk) ? 0U : max(usual, 1U);
  };
  for (std::uint32_t i = threadIdx.x; i < kBins; i += kThreads)
    bins[i] = 0;
  __syncthreads();
  const std::uint32_t first = std::uint64_t{units} * threadIdx.x / kThreads;
  const std::uint32_t end = std::uint64_t{units} * (threadIdx.x + 1) / kThreads;
  for (std::uint32_t i = first; i < end; ++i)
    atomicAdd(&bins[bin(i)], 1U);
  __syncthreads();
  if (threadIdx.x == 0) {
    std::uint32_t taken = 0, b = kBins - 1;
    while (b > 0 && taken + bins[b] < count)
      taken += bins[b--];
    cut = b;
    room = count - taken;
  }
  __syncthreads();
  std::uint32_t mine = 0, ties = 0;
  for (std::uint32_t i = first; i < end; ++i) {
    const std::uint32_t b = bin(i);
    mine += b > cut ? 1U : 0U;
    ties += b == cut ? 1U : 0U;
  }
  above[threadIdx.x + 1] = mine;
  equal[threadIdx.x + 1] = ties;
  __syncthreads();
  if (threadIdx.x == 0) {
    above[0] = equal[0] = 0;
    for (std::uint32_t t = 1; t <= kThreads; ++t) {
      above[t] += above[t - 1];
      equal[t] += equal[t - 1];
    }
  }
  __syncthreads();
  std::uint32_t a = above[threadIdx.x], e = equal[threadIdx.x];
  for (std::uint32_t i = first; i < end; ++i) {
    const std::uint32_t b = bin(i);
    if (b > cut || (b == cut && e < room))
      out[std::size_t{kv} * out_stride + a + min(e, room)] =
          open == nullptr
              ? i
              : open[kv * open_stride + i / kHiaChunkTiles] * kHiaChunkTiles +
                    i % kHiaChunkTiles;
    a += b > cut ? 1U : 0U;
    e += b == cut ? 1U : 0U;
  }
}

/// The log2 of the keys of each chunk that are not read exactly. `read` is
/// ascending, so a chunk's tiles are neighbors.
__global__ void __launch_bounds__(kThreads)
    HiaBiasKernel(const std::uint32_t* read, std::uint32_t tiles, float* bias,
                  std::uint32_t stride, std::uint32_t chunks,
                  std::uint32_t kv_heads, const std::uint32_t* map) {
  const std::uint32_t task = blockIdx.x * kThreads + threadIdx.x;
  if (task >= stride * kv_heads)
    return;
  const std::uint32_t kv = task / stride;
  const std::uint32_t chunk = task % stride;
  if (chunk >= chunks) {
    bias[task] = -1e30F;
    return;
  }
  const std::uint32_t* ids = read + std::size_t{kv} * tiles;
  std::uint32_t low = 0, high = tiles;
  while (low < high) {
    const std::uint32_t mid = (low + high) / 2;
    if (ids[mid] < chunk * kHiaChunkTiles)
      low = mid + 1;
    else
      high = mid;
  }
  std::uint32_t left = kHiaChunkTiles;
  // The readers skip the tiles of a pruned chunk, listed or not.
  if (Pruned(map, chunk))
    low = tiles;
  for (; low < tiles && ids[low] < (chunk + 1) * kHiaChunkTiles; ++low)
    --left;
  bias[task] = left == 0
                   ? -1e30F
                   : __builtin_amdgcn_logf(static_cast<float>(left * kKeyTile));
}

/// Counts the opening of the blocks that a chunk of `open` belongs to.
__global__ void __launch_bounds__(kThreads)
    HiaCountKernel(const std::uint32_t* open, std::uint32_t count,
                   std::uint32_t kv_heads, std::uint32_t blocks,
                   std::uint32_t* seen, std::uint32_t* last, std::uint32_t now,
                   bool prompt) {
  const std::uint32_t block = blockIdx.x * kThreads + threadIdx.x;
  if (block >= blocks)
    return;
  for (std::uint32_t kv = 0; kv < kv_heads; ++kv) {
    const std::uint32_t* ids = open + std::size_t{kv} * count;
    std::uint32_t low = 0, high = count;
    while (low < high) {
      const std::uint32_t mid = (low + high) / 2;
      if (ids[mid] < block * kKvBlockChunks)
        low = mid + 1;
      else
        high = mid;
    }
    if (low == count || ids[low] >= (block + 1) * kKvBlockChunks)
      continue;
    seen[block] = prompt ? max(seen[block], 1U) : seen[block] + 1;
    last[block] = now;
    return;
  }
}

/// PartialSharedKernel over the tiles of a list: the means (kPacked false),
/// or the tiles read exactly followed by all from `tail` on.
template<bool kPacked>
__global__ void __launch_bounds__(kThreads, 2)
    HiaPartialKernel(AttentionArgs a, HiaLayer h, std::uint32_t listed,
                     std::uint32_t tail, std::uint32_t tiles,
                     std::uint32_t per_segment, std::uint32_t first_segment,
                     std::uint32_t segments, std::uint32_t bias_stride) {
  __shared__ std::uint16_t s_k[2][kKeyTile][kKStride];
  __shared__ std::uint16_t s_v[2][kHeadDim][kVStride];
  const std::uint32_t row_groups = (a.rows + kWaves - 1) / kWaves;
  const std::uint32_t row0 = (blockIdx.x % row_groups) * kWaves;
  const std::uint32_t kv = blockIdx.x / row_groups % a.kv_heads;
  const std::uint32_t index = blockIdx.x / row_groups / a.kv_heads;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid % kLanes;
  const std::uint32_t sub = lane % 16;
  const std::uint32_t half = lane / 16;
  const std::uint32_t row = row0 + tid / kLanes;
  const bool live = row < a.rows;
  const std::uint32_t begin = index * per_segment;
  const std::uint32_t end = min(begin + per_segment, tiles);
  const std::uint32_t to = a.first_position + (live ? row : 0) + 1;
  const std::uint32_t* ids = h.read + std::size_t{kv} * listed;
  const float* bias = h.bias + std::size_t{kv} * bias_stride;
  const auto tile_of = [&](std::uint32_t i) {
    if constexpr (!kPacked)
      return i;
    else
      return i < listed ? ids[i] : tail + (i - listed);
  };

  v16h query[kSlices];
  State st;
  st.top = -INFINITY;
  st.sum = 0.0F;
  const std::uint16_t* q_ptr =
      a.q + ((std::size_t{live ? row : 0} * a.kv_heads + kv) * kShare + sub) *
                kHeadDim;
#pragma unroll
  for (std::uint32_t d = 0; d < kSlices; ++d) {
    st.values[d] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    query[d] = Load(q_ptr + d * 16);
  }
  TileLoader<kPacked> loader(kPacked ? a.cache : h.means, a.kv_heads, kv, tid);
  loader.Fetch(tile_of(begin));
  loader.Commit(s_k[0], s_v[0]);
  if (begin + 1 < end)
    loader.Fetch(tile_of(begin + 1));
  for (std::uint32_t i = begin; i < end; ++i) {
    const std::uint32_t stage = (i - begin) & 1U;
    __syncthreads();
    if (i + 1 < end)
      loader.Commit(s_k[stage ^ 1U], s_v[stage ^ 1U]);
    if (i + 2 < end)
      loader.Fetch(tile_of(i + 2));
    __builtin_amdgcn_sched_barrier(0);
    if (!live)
      continue;
    if constexpr (kPacked) {
      const std::uint32_t first = tile_of(i) * kKeyTile;
      if (first < to && !Pruned(a.cache.map, first / kHiaChunk))
        AttendTile(s_k[stage], s_v[stage], query, &st, first, 0, to);
    } else {
      AttendTile<true>(s_k[stage], s_v[stage], query, &st, 0, 0, kKeyTile,
                       bias + i * kKeyTile);
    }
  }
  if (!live)
    return;
  float* out = a.partials + ((std::size_t{row} * a.kv_heads + kv) * segments +
                             first_segment + index) *
                                kPartialFloats;
  if (lane < 16) {
    out[sub] = st.top;
    out[kShare + sub] = st.sum;
  }
#pragma unroll
  for (std::uint32_t d = 0; d < kSlices; ++d) {
#pragma unroll
    for (std::uint32_t l = 0; l < 8; ++l)
      out[kPartialHead + sub * kHeadDim + d * 16 + 2 * l + half] =
          st.values[d][l];
  }
}

// __builtin_amdgcn_logf is the base-2 logarithm.
constexpr std::uint32_t kHiaSegment = 64;  // tiles

/// Merges the partials of every (row, kv head) into the output.
void Merge(const AttentionArgs& a, std::uint32_t segments, hipStream_t stream) {
  if (a.out_act.codes != nullptr && a.kv_heads == 2)
    MergeQuantizeKernel<<<a.rows, kThreads, 0, stream>>>(a, segments);
  else
    MergeKernel<<<a.rows * a.kv_heads, kThreads, 0, stream>>>(a, segments);
  CheckLaunch("Attention merge");
}

}  // namespace

namespace {

/// Room of HiaScratchFloats: scores, totals, masses and open chunks of one
/// choice, and the lists of every piece of a prompt.
struct HiaRoom {
  std::size_t stride, x, z, mass, open, read, bias, floats;
  HiaRoom(std::uint32_t heads, std::uint32_t slots, std::uint32_t pieces) {
    const HiaOptions& o = Hia();
    stride = std::max(slots, std::max(o.open, o.prompt_open) * kHiaChunkTiles);
    x = 0;
    z = x + heads * kMaxGemvRows * kShare * stride;
    mass = z + std::size_t{heads} * kMaxGemvRows * kShare;
    open = mass + heads * stride;
    read = open + heads * stride;
    bias = read + std::size_t{pieces} * heads * o.prompt_tiles;
    floats = bias + std::size_t{pieces} * heads * slots;
  }
};

/// What one choice is made for, and where it goes.
struct HiaWish {
  const std::uint16_t* q;
  std::uint32_t rows, row_step;
  float decay;  ///< weight of a row relative to the one before
  std::uint32_t open, tiles;
  std::uint32_t* read;
  float* bias;
  bool prompt;
};

/// What there is of `open` chunks and of the `tiles` read of them: a text with
/// pruned chunks may be shorter than HIA's usual start.
std::uint32_t Opened(const HiaCache& cache, std::uint32_t open) {
  return std::min(open, cache.chunks);
}
std::uint32_t Listed(const HiaCache& cache, std::uint32_t open,
                     std::uint32_t tiles) {
  return std::min(tiles, Opened(cache, open) * kHiaChunkTiles);
}

constexpr std::uint32_t Blocks(std::uint32_t tasks, std::uint32_t each) {
  return (tasks + each - 1) / each;
}

void HiaBuild(const AttentionArgs& a, const HiaCache& cache,
              const HiaLayer& layer, hipStream_t stream) {
  if (cache.chunks <= cache.old_chunks)
    return;
  HiaSummarize(a.cache, layer, a.kv_heads, cache.old_chunks, cache.chunks,
               stream);
}

void HiaPick(const AttentionArgs& a, const HiaCache& cache,
             const HiaLayer& layer, const HiaWish& w, float* scratch,
             hipStream_t stream) {
  const std::uint32_t heads = a.kv_heads;
  const std::uint32_t chunks = cache.chunks;
  const std::uint32_t slots = layer.means.ring_tiles * kKeyTile;
  const HiaRoom room(heads, slots, 0);
  const auto stride = static_cast<std::uint32_t>(room.stride);
  float* const x = scratch + room.x;
  float* const z = scratch + room.z;
  float* const mass = scratch + room.mass;
  auto* const open = reinterpret_cast<std::uint32_t*>(scratch + room.open);
  const std::uint32_t* const map = cache.pruned != 0 ? a.cache.map : nullptr;
  const std::uint32_t queries = w.rows * kShare * heads;
  HiaScores s{.q = w.q,
              .keys = a.cache,
              .bias = nullptr,
              .open = nullptr,
              .open_stride = w.open,
              .first = chunks * kHiaChunkTiles,
              .tiles = 0,
              .rows = w.rows,
              .kv_heads = heads,
              .row_step = w.row_step,
              .end = a.first_position,
              .out = x,
              .stride = stride};
  // The keys after the last whole chunk count in the totals.
  s.tiles = Blocks(a.first_position, kKeyTile) - s.first;
  const bool tail = s.tiles != 0;
  if (tail) {
    HiaScoreKernel<<<Blocks(s.tiles * w.rows * heads, kWaves), kThreads, 0,
                     stream>>>(s);
    HiaTotalKernel<<<queries, kThreads, 0, stream>>>(x, stride, s.tiles, w.rows,
                                                     z, true);
  }
  s.keys = layer.subs;
  s.bias = layer.sub_bias;
  s.first = 0;
  s.tiles = chunks;
  HiaScoreKernel<<<Blocks(s.tiles * w.rows * heads, kWaves), kThreads, 0,
                   stream>>>(s);
  HiaTotalKernel<<<queries, kThreads, 0, stream>>>(x, stride, chunks, w.rows, z,
                                                   !tail);
  HiaMassKernel<<<Blocks(chunks * heads, kThreads), kThreads, 0, stream>>>(
      x, stride, chunks, w.rows, heads, z, w.decay, mass);
  HiaPickKernel<<<heads, kThreads, 0, stream>>>(mass, stride, chunks, w.open,
                                                nullptr, 0, open, w.open, map);
  s.keys = a.cache;
  s.bias = nullptr;
  s.open = open;
  s.tiles = w.open * kHiaChunkTiles;
  s.end = chunks * kHiaChunk;
  HiaScoreKernel<<<Blocks(s.tiles * w.rows * heads, kWaves), kThreads, 0,
                   stream>>>(s);
  HiaTotalKernel<<<queries, kThreads, 0, stream>>>(x, stride, s.tiles, w.rows,
                                                   z, false);
  HiaMassKernel<<<Blocks(s.tiles * heads, kThreads), kThreads, 0, stream>>>(
      x, stride, s.tiles, w.rows, heads, z, w.decay, mass);
  HiaPickKernel<<<heads, kThreads, 0, stream>>>(
      mass, stride, s.tiles, w.tiles, open, w.open, w.read, w.tiles, map);
  HiaBiasKernel<<<Blocks(slots * heads, kThreads), kThreads, 0, stream>>>(
      w.read, w.tiles, w.bias, slots, chunks, heads, map);
  if (layer.seen != nullptr) {
    const std::uint32_t blocks = Blocks(chunks, kKvBlockChunks);
    HiaCountKernel<<<Blocks(blocks, kThreads), kThreads, 0, stream>>>(
        open, w.open, heads, blocks, layer.seen, layer.last, cache.now,
        w.prompt);
  }
  CheckLaunch("HiaPick");
}

/// WholeKernel over the means, the tiles a piece reads and all from the last
/// whole chunk on. Block (row group of 8, kv head).
__global__ void __launch_bounds__(kThreads, 2)
    HiaWholeKernel(AttentionArgs a, HiaLayer h, const std::uint32_t* read,
                   const float* biases, std::uint32_t listed,
                   std::uint32_t chunks, std::uint32_t slots) {
  __shared__ std::uint16_t s_k[2][kKeyTile][kKStride];
  __shared__ std::uint16_t s_v[2][kHeadDim][kVStride];
  const std::uint32_t row_blocks = (a.rows + kWaves - 1) / kWaves;
  const std::uint32_t row0 = (blockIdx.x % row_blocks) * kWaves;
  const std::uint32_t kv = blockIdx.x / row_blocks;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid % kLanes;
  const std::uint32_t sub = lane % 16;
  const std::uint32_t half = lane / 16;
  const std::uint32_t row = row0 + tid / kLanes;
  const bool live = row < a.rows;
  const std::uint32_t to = a.first_position + row + 1;
  const std::size_t list = std::size_t{row0 / kHiaPiece} * a.kv_heads + kv;
  const std::uint32_t* ids = read + list * listed;
  const float* bias = biases + list * slots;

  v16h query[kSlices];
  State st;
  st.top = -INFINITY;
  st.sum = 0.0F;
  const std::uint16_t* q_ptr =
      a.q + ((std::size_t{live ? row : 0} * a.kv_heads + kv) * kShare + sub) *
                kHeadDim;
#pragma unroll
  for (std::uint32_t d = 0; d < kSlices; ++d) {
    st.values[d] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    query[d] = Load(q_ptr + d * 16);
  }
  {
    TileLoader<false> loader(h.means, a.kv_heads, kv, tid);
    const std::uint32_t tiles = (chunks + kKeyTile - 1) / kKeyTile;
    loader.Fetch(0);
    for (std::uint32_t i = 0; i < tiles; ++i) {
      __syncthreads();
      loader.Commit(s_k[i & 1U], s_v[i & 1U]);
      if (i + 1 < tiles)
        loader.Fetch(i + 1);
      __syncthreads();
      if (live)
        AttendTile<true>(s_k[i & 1U], s_v[i & 1U], query, &st, 0, 0, kKeyTile,
                         bias + i * kKeyTile);
    }
  }
  const std::uint32_t tail = chunks * kHiaChunkTiles;
  const std::uint32_t last = min(row0 + kWaves, a.rows) - 1;
  const std::uint32_t tiles =
      listed + (a.first_position + last) / kKeyTile + 1 - tail;
  const auto tile_of = [&](std::uint32_t i) {
    return i < listed ? ids[i] : tail + (i - listed);
  };
  TileLoader<true> loader(a.cache, a.kv_heads, kv, tid);
  __syncthreads();
  loader.Fetch(tile_of(0));
  loader.Commit(s_k[0], s_v[0]);
  if (1 < tiles)
    loader.Fetch(tile_of(1));
  for (std::uint32_t i = 0; i < tiles; ++i) {
    const std::uint32_t stage = i & 1U;
    __syncthreads();
    if (i + 1 < tiles)
      loader.Commit(s_k[stage ^ 1U], s_v[stage ^ 1U]);
    if (i + 2 < tiles)
      loader.Fetch(tile_of(i + 2));
    __builtin_amdgcn_sched_barrier(0);
    const std::uint32_t first = tile_of(i) * kKeyTile;
    if (live && first < to && !Pruned(a.cache.map, first / kHiaChunk))
      AttendTile(s_k[stage], s_v[stage], query, &st, first, 0, to);
  }
  if (!live)
    return;
  const std::size_t base =
      ((std::size_t{row} * a.kv_heads + kv) * kShare + sub) * kHeadDim;
#pragma unroll
  for (std::uint32_t d = 0; d < kSlices; ++d) {
#pragma unroll
    for (std::uint32_t l = 0; l < 8; ++l) {
      const std::size_t at = base + d * 16 + 2 * l + half;
      a.out[at] = st.values[d][l] / st.sum * Sigmoid(a.gate[at]);
    }
  }
}

}  // namespace

std::size_t HiaScratchFloats(std::uint32_t kv_heads, std::uint32_t max_keys,
                             std::uint32_t max_rows) {
  const std::uint32_t slots =
      Blocks(max_keys / kHiaChunk + 1, kKeyTile) * kKeyTile;
  const std::uint32_t pieces =
      max_rows > kMaxGemvRows ? Blocks(max_rows, kHiaPiece) : 0;
  return HiaRoom(kv_heads, slots, pieces).floats;
}

void HiaSummarize(const KvView& cache, const HiaLayer& layer,
                  std::uint32_t kv_heads, std::uint32_t from, std::uint32_t to,
                  hipStream_t stream) {
  if (to <= from)
    return;
  const std::uint32_t added = (to - from) * kv_heads;
  HiaMeanKernel<<<added, kThreads, 0, stream>>>(cache, layer.means, kv_heads,
                                                from);
  HiaSubKernel<<<added, kThreads, 0, stream>>>(cache, layer.subs,
                                               layer.sub_bias, kv_heads, from);
  CheckLaunch("HiaSummarize");
}

void HiaChoose(const AttentionArgs& a, const HiaCache& cache,
               const HiaLayer& layer, float* scratch, hipStream_t stream) {
  HiaBuild(a, cache, layer, stream);
  // Later rows count less, because a draft may be wrong.
  HiaPick(a, cache, layer,
          {.q = a.q,
           .rows = a.rows,
           .row_step = 1,
           .decay = 0.7F,
           .open = Opened(cache, Hia().open),
           .tiles = Listed(cache, Hia().open, Hia().tiles),
           .read = layer.read,
           .bias = layer.bias,
           .prompt = false},
          scratch, stream);
}

void HiaPrompt(const AttentionArgs& a, const HiaCache& cache,
               const HiaLayer& layer, float* scratch, hipStream_t stream) {
  const HiaOptions& o = Hia();
  const std::uint32_t slots = layer.means.ring_tiles * kKeyTile;
  const HiaRoom room(a.kv_heads, slots, Blocks(a.rows, kHiaPiece));
  auto* const read = reinterpret_cast<std::uint32_t*>(scratch + room.read);
  float* const bias = scratch + room.bias;
  HiaBuild(a, cache, layer, stream);
  const std::uint32_t listed = Listed(cache, o.prompt_open, o.prompt_tiles);
  for (std::uint32_t first = 0; first < a.rows; first += kHiaPiece) {
    const std::uint32_t rows = std::min(kHiaPiece, a.rows - first);
    const std::uint32_t step = Blocks(rows, kMaxGemvRows);
    const std::size_t list = std::size_t{first / kHiaPiece} * a.kv_heads;
    HiaPick(a, cache, layer,
            {.q = a.q + std::size_t{first} * a.kv_heads * kShare * kHeadDim,
             .rows = Blocks(rows, step),
             .row_step = step,
             .decay = 1.0F,
             .open = Opened(cache, o.prompt_open),
             .tiles = listed,
             .read = read + list * listed,
             .bias = bias + list * slots,
             .prompt = true},
            scratch, stream);
  }
  const std::uint32_t row_blocks = (a.rows + kWaves - 1) / kWaves;
  HiaWholeKernel<<<row_blocks * a.kv_heads, kThreads, 0, stream>>>(
      a, layer, read, bias, listed, cache.chunks, slots);
  CheckLaunch("HiaPrompt");
}

void HiaAttention(const AttentionArgs& a, const HiaCache& cache,
                  const HiaLayer& layer, hipStream_t stream) {
  const std::uint32_t tail = cache.chunks * kHiaChunkTiles;
  const std::uint32_t listed = Listed(cache, Hia().open, Hia().tiles);
  const std::uint32_t tiles =
      listed + (a.first_position + a.rows - 1) / kKeyTile + 1 - tail;
  const std::uint32_t means = (cache.chunks + kKeyTile - 1) / kKeyTile;
  const std::uint32_t mean_segments = (means + kHiaSegment - 1) / kHiaSegment;
  const std::uint32_t segments =
      mean_segments + (tiles + kHiaSegment - 1) / kHiaSegment;
  const std::uint32_t each = (a.rows + kWaves - 1) / kWaves * a.kv_heads;
  const std::uint32_t slots = layer.means.ring_tiles * kKeyTile;
  HiaPartialKernel<false><<<each * mean_segments, kThreads, 0, stream>>>(
      a, layer, 0, 0, means, kHiaSegment, 0, segments, slots);
  HiaPartialKernel<true>
      <<<each*(segments - mean_segments), kThreads, 0, stream>>>(
          a, layer, listed, tail, tiles, kHiaSegment, mean_segments, segments,
          slots);
  CheckLaunch("HiaAttention");
  Merge(a, segments, stream);
}

void Attention(const AttentionArgs& a, hipStream_t stream) {
  if (a.rows > kMaxGemvRows) {
    const std::uint32_t row_blocks = (a.rows + kWaves - 1) / kWaves;
    if (a.cache.packed)
      WholeKernel<true><<<row_blocks * a.kv_heads, kThreads, 0, stream>>>(a);
    else
      WholeKernel<false><<<row_blocks * a.kv_heads, kThreads, 0, stream>>>(a);
    CheckLaunch("Attention");
    return;
  }
  const std::uint32_t oldest = a.window != 0 && a.first_position + 1 > a.window
                                   ? a.first_position + 1 - a.window
                                   : 0;
  const std::uint32_t first = a.segments.Of(oldest);
  const std::uint32_t segments =
      a.segments.Of(a.first_position + a.rows - 1) - first + 1;
  if (a.cache.packed) {
    const std::uint32_t row_groups = (a.rows + kWaves - 1) / kWaves;
    PartialSharedKernel<true>
        <<<row_groups * a.kv_heads * segments, kThreads, 0, stream>>>(a, first,
                                                                      segments);
  } else if (a.rows > 1) {
    const std::uint32_t row_groups = (a.rows + kWaves - 1) / kWaves;
    PartialSharedKernel<false>
        <<<row_groups * a.kv_heads * segments, kThreads, 0, stream>>>(a, first,
                                                                      segments);
  } else {
    const std::uint32_t tasks = a.rows * a.kv_heads * segments;
    PartialKernel<<<(tasks + kWaves - 1) / kWaves, kThreads, 0, stream>>>(
        a, first, segments);
  }
  CheckLaunch("Attention partials");
  if (a.out_act.codes != nullptr && a.kv_heads == 2) {
    MergeQuantizeKernel<<<a.rows, kThreads, 0, stream>>>(a, segments);
  } else {
    MergeKernel<<<a.rows * a.kv_heads, kThreads, 0, stream>>>(a, segments);
  }
  CheckLaunch("Attention merge");
}

std::size_t AttentionPartialFloats(std::uint32_t kv_heads,
                                   std::uint32_t max_keys,
                                   const KeySegments& segments) {
  return std::size_t{kMaxGemvRows} * kv_heads * (segments.Of(max_keys) + 2) *
         kPartialFloats;
}

}  // namespace gufo::models::muse_glimmer::rocm
