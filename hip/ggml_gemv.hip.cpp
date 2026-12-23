#include "hip/ggml_gemv.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <gufo/ext/experimental/ggml_dequant.hpp>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

#include "hip/device.hip.hpp"
#include "hip/layers.hpp"

// Products of GGML-quantized weights with FP32 activations.
//
// Weights for ProjectGgml are in GroupRows order (kRowGroup = 128 rows,
// 256-column super-blocks stored contiguously). Up to kMaxGemvRows (16)
// activation rows use one FP16-WMMA pass over the weights (GemvWmmaKernel),
// bit-identical across batch sizes 1..16. Longer batches use a 128x128 tiled
// FP16-WMMA prefill GEMM (GemmKernel). Same-format projections passed together
// are fused into one kernel launch.
namespace gufo::models::muse_glimmer::rocm {
namespace {

__constant__ std::int8_t kIq4Values[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
__constant__ std::uint32_t kIq3sGridDev[512];

void EnsureIq3sGrid() {
  static std::once_flag once;
  std::call_once(once, [] {
    const hipError_t status =
        hipMemcpyToSymbol(HIP_SYMBOL(kIq3sGridDev), quant::Iq3sGrid(),
                          512 * sizeof(std::uint32_t));
    if (status != hipSuccess)
      throw std::runtime_error(std::string("IQ3_S grid upload: ") +
                               hipGetErrorString(status));
  });
}

using Half16 = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using Float8 = __attribute__((__vector_size__(8 * sizeof(float)))) float;

__device__ __forceinline__ std::uint16_t Load16(const std::uint8_t* at) {
  return static_cast<std::uint16_t>(at[0] | (at[1] << 8));
}

__device__ __forceinline__ std::uint32_t Load32(const std::uint8_t* at) {
  std::uint32_t v;
  __builtin_memcpy(&v, at, 4);
  return v;
}

__device__ __forceinline__ _Float16 ToHalf(float value) {
  return __builtin_bit_cast(_Float16, SaturateToHalf(value));
}

__device__ __forceinline__ std::uint32_t Pack2Half(float a, float b) {
  const std::uint16_t ha = __builtin_bit_cast(std::uint16_t, SaturateToHalf(a));
  const std::uint16_t hb = __builtin_bit_cast(std::uint16_t, SaturateToHalf(b));
  return std::uint32_t{ha} | (std::uint32_t{hb} << 16U);
}

__device__ __forceinline__ Half16 LoadHalf16(const _Float16* at) {
  uint4 words[2] = {reinterpret_cast<const uint4*>(at)[0],
                    reinterpret_cast<const uint4*>(at)[1]};
  Half16 out;
  __builtin_memcpy(&out, words, sizeof(out));
  return out;
}

/// The scale and minimum of sub-block `s` of a Q4_K or Q5_K block.
__device__ __forceinline__ void ScaleMin(const std::uint8_t* scales,
                                         std::uint32_t s, float* scale,
                                         float* min) {
  std::uint32_t sc, m;
  if (s < 4) {
    sc = scales[s] & 63U;
    m = scales[s + 4] & 63U;
  } else {
    sc = (scales[s + 4] & 0xFU) | ((scales[s - 4] >> 6U) << 4U);
    m = (scales[s + 4] >> 4U) | ((scales[s] >> 6U) << 4U);
  }
  *scale = static_cast<float>(sc);
  *min = static_cast<float>(m);
}

/// Values `at .. at + 7` inside one 256-element super-block `b` (`at` a
/// multiple of 8, 0..248), as ggml dequantizes them.
template<GgmlKind K>
__device__ __forceinline__ void Decode8Block(const std::uint8_t* b,
                                             std::uint32_t at,
                                             float (&out)[8]) {
  if constexpr (K == GgmlKind::kF32) {
    const float4 a = *reinterpret_cast<const float4*>(b + 4 * at);
    const float4 c = *reinterpret_cast<const float4*>(b + 4 * at + 16);
    out[0] = a.x, out[1] = a.y, out[2] = a.z, out[3] = a.w;
    out[4] = c.x, out[5] = c.y, out[6] = c.z, out[7] = c.w;
  } else if constexpr (K == GgmlKind::kF16) {
    const uint4 v = *reinterpret_cast<const uint4*>(b + 2 * at);
    const std::uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 8; ++i)
      out[i] = Half(static_cast<std::uint16_t>(words[i / 2] >> (16 * (i % 2))));
  } else if constexpr (K == GgmlKind::kBF16) {
    const uint4 v = *reinterpret_cast<const uint4*>(b + 2 * at);
    const std::uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 8; ++i)
      out[i] = __uint_as_float((words[i / 2] >> (16 * (i % 2))) << 16U);
  } else if constexpr (K == GgmlKind::kQ8_0) {
    const std::uint8_t* sb = b + (at / 32) * 34;
    const float d = Half(Load16(sb));
    const auto* q = reinterpret_cast<const std::int8_t*>(sb + 2 + at % 32);
#pragma unroll
    for (int i = 0; i < 8; ++i)
      out[i] = d * static_cast<float>(q[i]);
  } else if constexpr (K == GgmlKind::kQ4_0 || K == GgmlKind::kIQ4_NL) {
    const std::uint8_t* sb = b + (at / 32) * 18;
    const float d = Half(Load16(sb));
    const std::uint32_t o = at % 32;
    const std::uint8_t* q = sb + 2 + (o % 16);
    const std::uint32_t shift = o < 16 ? 0 : 4;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const std::uint32_t nibble = (q[i] >> shift) & 0xFU;
      out[i] = K == GgmlKind::kQ4_0
                   ? d * static_cast<float>(static_cast<int>(nibble) - 8)
                   : d * static_cast<float>(kIq4Values[nibble]);
    }
  } else if constexpr (K == GgmlKind::kQ4_K || K == GgmlKind::kQ5_K) {
    const std::uint32_t group = at / 64;
    const std::uint32_t half = at % 64 / 32;
    const std::uint32_t inside = at % 32;
    const std::uint32_t sub = 2 * group + half;
    const float d = Half(Load16(b));
    const float dmin = Half(Load16(b + 2));
    float sc, m;
    ScaleMin(b + 4, sub, &sc, &m);
    const float scale = d * sc;
    const float min = dmin * m;
    const std::uint8_t* qs =
        b + (K == GgmlKind::kQ4_K ? 16 : 48) + 32 * group + inside;
    const std::uint32_t qw0 = Load32(qs);
    const std::uint32_t qw1 = Load32(qs + 4);
    const std::uint32_t shift = 4 * half;
    if constexpr (K == GgmlKind::kQ4_K) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        out[i] = fmaf(
            scale, static_cast<float>((qw0 >> (8 * i + shift)) & 0xFU), -min);
        out[4 + i] = fmaf(
            scale, static_cast<float>((qw1 >> (8 * i + shift)) & 0xFU), -min);
      }
    } else {
      const std::uint8_t* qh = b + 16 + inside;
      const std::uint32_t hw0 = Load32(qh);
      const std::uint32_t hw1 = Load32(qh + 4);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const std::uint32_t q0 = ((qw0 >> (8 * i + shift)) & 0xFU) |
                                 ((((hw0 >> (8 * i)) >> sub) & 1U) << 4U);
        const std::uint32_t q1 = ((qw1 >> (8 * i + shift)) & 0xFU) |
                                 ((((hw1 >> (8 * i)) >> sub) & 1U) << 4U);
        out[i] = fmaf(scale, static_cast<float>(q0), -min);
        out[4 + i] = fmaf(scale, static_cast<float>(q1), -min);
      }
    }
  } else if constexpr (K == GgmlKind::kQ6_K) {
    const std::uint32_t n = at / 128;
    const std::uint32_t quarter = at % 128 / 32;
    const std::uint32_t l = at % 32;
    const std::uint8_t* ql = b + 64 * n + (quarter % 2) * 32 + l;
    const std::uint8_t* qh = b + 128 + 32 * n + l;
    const auto* scales = reinterpret_cast<const std::int8_t*>(b + 192);
    const float d = Half(Load16(b + 208));
    const float scale =
        d * static_cast<float>(scales[8 * n + 2 * quarter + l / 16]);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const std::uint32_t low = quarter < 2 ? ql[i] & 0xFU : ql[i] >> 4U;
      const std::uint32_t high = (qh[i] >> (2 * quarter)) & 3U;
      out[i] =
          scale * static_cast<float>(static_cast<int>(low | high << 4U) - 32);
    }
  } else if constexpr (K == GgmlKind::kIQ3_S) {
    const std::uint32_t ib32 = at / 32;
    const std::uint32_t l = (at % 32) / 8;
    const std::uint32_t qh = b[66 + ib32];
    const std::uint32_t qs0 = b[2 + ib32 * 8 + 2 * l];
    const std::uint32_t qs1 = b[2 + ib32 * 8 + 2 * l + 1];
    const std::uint32_t g0 = kIq3sGridDev[qs0 | ((qh << (8 - 2 * l)) & 256U)];
    const std::uint32_t g1 = kIq3sGridDev[qs1 | ((qh << (7 - 2 * l)) & 256U)];
    const std::uint32_t signs = b[74 + ib32 * 4 + l];
    const std::uint32_t sbyte = b[106 + ib32 / 2];
    const std::uint32_t sn = (ib32 % 2 == 0) ? (sbyte & 0xFU) : (sbyte >> 4U);
    const float db = Half(Load16(b)) * static_cast<float>(1 + 2 * sn);
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) {
      const float m0 = static_cast<float>((g0 >> (8 * jj)) & 0xFFU);
      const float m1 = static_cast<float>((g1 >> (8 * jj)) & 0xFFU);
      out[jj] = ((signs >> jj) & 1U) ? -db * m0 : db * m0;
      out[4 + jj] = ((signs >> (4 + jj)) & 1U) ? -db * m1 : db * m1;
    }
  } else {  // kIQ4_XS
    const std::uint32_t ib = at / 32;
    const std::uint32_t j = at % 32;
    const float d = Half(Load16(b));
    const std::uint32_t scales_h = Load16(b + 2);
    const std::uint32_t low = (b[4 + ib / 2] >> (4 * (ib % 2))) & 0xFU;
    const std::uint32_t level = low | (((scales_h >> (2 * ib)) & 3U) << 4U);
    const float dl = d * static_cast<float>(static_cast<int>(level) - 32);
    const std::uint8_t* q = b + 8 + 16 * ib + (j % 16);
    const std::uint32_t shift = j < 16 ? 0 : 4;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      out[i] = dl * static_cast<float>(kIq4Values[(q[i] >> shift) & 0xFU]);
  }
}

struct GgmlParts {
  struct Part {
    const std::uint8_t* data;
    const std::uint8_t* meta;
    float* y;
    std::uint32_t rows;
  };
  Part at[kMaxProjections];
  std::uint32_t count;
};

struct GgmlGroup {
  const std::uint8_t* base;
  const std::uint8_t* meta;
  float* y;
  std::uint32_t m;
  std::uint32_t first_row;
  std::uint32_t tall;
};

__device__ __forceinline__ GgmlGroup FindGgmlGroup(const GgmlParts& parts,
                                                   std::uint32_t block_m,
                                                   std::uint32_t groups,
                                                   std::size_t unit_bytes,
                                                   std::size_t meta_bytes = 0) {
  for (std::uint32_t p = 0; p < parts.count; ++p) {
    const std::uint32_t blocks = (parts.at[p].rows + kRowGroup - 1) / kRowGroup;
    if (block_m < blocks) {
      const std::uint32_t first = block_m * kRowGroup;
      const std::uint32_t tall = min(kRowGroup, parts.at[p].rows - first);
      return {
          .base = parts.at[p].data + std::size_t{first} * groups * unit_bytes,
          .meta =
              parts.at[p].meta != nullptr
                  ? parts.at[p].meta + std::size_t{first} * groups * meta_bytes
                  : nullptr,
          .y = parts.at[p].y,
          .m = parts.at[p].rows,
          .first_row = first,
          .tall = tall};
    }
    block_m -= blocks;
  }
  return {};
}

constexpr std::size_t GgmlUnitBytes(GgmlKind kind) {
  switch (kind) {
    case GgmlKind::kF32:
      return 256 * 4;
    case GgmlKind::kF16:
    case GgmlKind::kBF16:
      return 256 * 2;
    case GgmlKind::kQ4_0:
    case GgmlKind::kIQ4_NL:
      return 8 * 18;
    case GgmlKind::kQ8_0:
      return 8 * 34;
    case GgmlKind::kIQ3_S:
      return 110;
    case GgmlKind::kQ4_K:
    case GgmlKind::kQ4_KUniform:
      return 144;
    case GgmlKind::kQ5_K:
      return 176;
    case GgmlKind::kQ6_K:
      return 210;
    case GgmlKind::kIQ4_XS:
      return 136;
  }
  return 0;
}

/// Unified small-batch WMMA kernel (1..kMaxGemvRows activation rows).
/// One block computes kRowGroup (128) weight rows across 8 waves (16 rows per
/// wave) x 16 activation rows. For quantized formats, each wave stages its 16
/// contiguous GroupRows blocks into wave-local LDS via coalesced 32-bit loads
/// before decoding, eliminating uncoalesced byte-level global reads.
template<GgmlKind K, std::uint32_t kTiles>
__global__ void __launch_bounds__(kThreads)
    GemvWmmaKernel(GgmlParts parts, std::size_t unit_bytes,
                   const float* __restrict__ x, std::uint32_t cols,
                   std::uint32_t rows) {
  constexpr std::uint32_t kTile = 16;
  constexpr std::uint32_t kStride =
      kGroup + 8;  // 264 halves, bank-conflict free
  constexpr std::size_t kUnit = GgmlUnitBytes(K);
  constexpr bool kStageBlocks = (kUnit <= 272);
  constexpr std::size_t kWaveWords = kStageBlocks ? (kTile * kUnit + 3) / 4 : 1;
  __shared__ _Float16 s_x[kTiles * kTile][kStride];
  __shared__ std::uint32_t s_w[kWaves][kWaveWords];

  const std::uint32_t groups = cols / kGroup;
  const GgmlGroup grp = FindGgmlGroup(parts, blockIdx.x, groups, unit_bytes);
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t wave = tid / kLanes;
  const std::uint32_t lane = tid % kLanes;
  const std::uint32_t sub = lane % kTile;
  const std::uint32_t half = lane / kTile;
  const std::uint32_t w_base = wave * kTile;
  const std::uint32_t w_local = w_base + sub;
  const std::uint32_t wave_rows =
      w_base < grp.tall ? min(kTile, grp.tall - w_base) : 0;
  const bool live = w_local < grp.tall;

  // Zero inactive activation rows once; active rows are overwritten per group.
  for (std::uint32_t r = rows; r < kTiles * kTile; ++r)
    s_x[r][tid] = _Float16(0.0F);

  Float8 acc[kTiles];
#pragma unroll
  for (auto& tile : acc)
    tile = Float8{0, 0, 0, 0, 0, 0, 0, 0};

  for (std::uint32_t g = 0; g < groups; ++g) {
    for (std::uint32_t r = 0; r < rows; ++r)
      s_x[r][tid] = ToHalf(x[std::size_t{r} * cols + g * kGroup + tid]);
    __syncthreads();

    const std::uint8_t* blk = nullptr;
    if constexpr (kStageBlocks) {
      if (wave_rows > 0) {
        const std::uint8_t* const src =
            grp.base + (std::size_t{g} * grp.tall + w_base) * kUnit;
        const std::size_t bytes = std::size_t{wave_rows} * kUnit;
        const std::size_t words = bytes / 4;
        const auto* const src32 = reinterpret_cast<const std::uint32_t*>(src);
        std::uint32_t* const dst32 = s_w[wave];
        for (std::size_t wi = lane; wi < words; wi += kLanes)
          dst32[wi] = src32[wi];
        if ((bytes & 2U) != 0 && lane == 0) {
          reinterpret_cast<std::uint16_t*>(dst32)[words * 2] =
              *reinterpret_cast<const std::uint16_t*>(src + words * 4);
        }
        __builtin_amdgcn_wave_barrier();
        if (live)
          blk = reinterpret_cast<const std::uint8_t*>(dst32) + sub * kUnit;
      }
    } else if (live) {
      blk = grp.base + (std::size_t{g} * grp.tall + w_local) * kUnit;
    }

#pragma unroll 4
    for (std::uint32_t ks = 0; ks < 16; ++ks) {
      std::uint32_t h0 = 0, h1 = 0, h2 = 0, h3 = 0;
      if (live) {
        float vals[8];
        Decode8Block<K>(blk, ks * 16 + half * 8, vals);
        h0 = Pack2Half(vals[0], vals[1]);
        h1 = Pack2Half(vals[2], vals[3]);
        h2 = Pack2Half(vals[4], vals[5]);
        h3 = Pack2Half(vals[6], vals[7]);
      }
      const std::uint32_t o0 = __shfl_xor(h0, 16, 32);
      const std::uint32_t o1 = __shfl_xor(h1, 16, 32);
      const std::uint32_t o2 = __shfl_xor(h2, 16, 32);
      const std::uint32_t o3 = __shfl_xor(h3, 16, 32);
      std::uint32_t words[8];
      if (half == 0) {
        words[0] = h0, words[1] = h1, words[2] = h2, words[3] = h3;
        words[4] = o0, words[5] = o1, words[6] = o2, words[7] = o3;
      } else {
        words[0] = o0, words[1] = o1, words[2] = o2, words[3] = o3;
        words[4] = h0, words[5] = h1, words[6] = h2, words[7] = h3;
      }
      Half16 a;
      __builtin_memcpy(&a, words, sizeof(a));
#pragma unroll
      for (std::uint32_t t = 0; t < kTiles; ++t) {
        const Half16 b = LoadHalf16(&s_x[t * kTile + sub][ks * 16]);
        acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc[t]);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (std::uint32_t t = 0; t < kTiles; ++t) {
    const std::uint32_t row = t * kTile + sub;
    if (row < rows) {
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        const std::uint32_t r = wave * kTile + 2 * i + half;
        if (r < grp.tall)
          grp.y[std::size_t{row} * grp.m + grp.first_row + r] = acc[t][i];
      }
    }
  }
}

/// First token, within its block of 128, of tile `j` of the waves `wn`. A
/// partial block deals its tiles to both in turn and leaves out empty ones.
template<bool kPartial>
__device__ __forceinline__ std::uint32_t TokenTile(std::uint32_t wn,
                                                   std::uint32_t j) {
  return kPartial ? (j * 2 + wn) * 16 : wn * 64 + j * 16;
}

/// Tiled FP16 WMMA prefill GEMM: y[rows][m] = x[rows][cols] * W[m][cols]^T.
/// One block computes a 128 (M = kRowGroup) x 128 (N) tile; 8 waves arranged
/// 4 (M) x 2 (N), each holding 2 x 4 = 8 FP32 16x16 accumulators.
template<GgmlKind K, bool kPartial>
__global__ void __launch_bounds__(kThreads)
    GemmKernel(GgmlParts parts, std::size_t unit_bytes,
               const float* __restrict__ x, std::uint32_t cols,
               std::uint32_t rows, std::uint32_t first_tile) {
  constexpr std::uint32_t kBm = kRowGroup;  // 128
  constexpr std::uint32_t kBn = 128;
  constexpr std::uint32_t kBk = 32;
  constexpr std::uint32_t kStride = kBk + 8;
  __shared__ _Float16 s_w[kBm][kStride];
  __shared__ _Float16 s_x[kBn][kStride];

  const std::uint32_t groups = cols / kGroup;
  const GgmlGroup grp = FindGgmlGroup(parts, blockIdx.x, groups, unit_bytes);
  const std::uint32_t n0 = (first_tile + blockIdx.y) * kBn;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t wave = tid / kLanes;
  const std::uint32_t lane = tid % kLanes;
  const std::uint32_t wm = wave / 2;  // 0..3 -> 32 M rows (2 tiles)
  const std::uint32_t wn = wave % 2;  // 0..1 -> 64 N tokens (4 tiles)
  const std::uint32_t sub = lane % 16;
  const std::uint32_t half = lane / 16;

  // 256 threads load 128x32 weights (2 x 8 each) and 128x32 activations.
  const std::uint32_t load_row = tid / 4;        // 0..63
  const std::uint32_t load_col = (tid % 4) * 8;  // 0, 8, 16, 24

  Float8 acc[2][4];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j)
      acc[i][j] = Float8{0, 0, 0, 0, 0, 0, 0, 0};
  }

  for (std::uint32_t k0 = 0; k0 < cols; k0 += kBk) {
    const std::uint32_t g = k0 / kGroup;
    const std::uint32_t at = (k0 % kGroup) + load_col;
    const std::uint8_t* const g_base =
        grp.base + std::size_t{g} * grp.tall * unit_bytes;
#pragma unroll
    for (std::uint32_t p = 0; p < 2; ++p) {
      const std::uint32_t wr = load_row + p * 64;
      if (wr < grp.tall) {
        float vals[8];
        Decode8Block<K>(g_base + std::size_t{wr} * unit_bytes, at, vals);
#pragma unroll
        for (int i = 0; i < 8; ++i)
          s_w[wr][load_col + i] = ToHalf(vals[i]);
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i)
          s_w[wr][load_col + i] = _Float16(0.0F);
      }

      const std::uint32_t n = n0 + wr;
      if (n < rows) {
        const float* const xp = x + std::size_t{n} * cols + k0 + load_col;
        const float4 a = *reinterpret_cast<const float4*>(xp);
        const float4 b = *reinterpret_cast<const float4*>(xp + 4);
        s_x[wr][load_col + 0] = ToHalf(a.x);
        s_x[wr][load_col + 1] = ToHalf(a.y);
        s_x[wr][load_col + 2] = ToHalf(a.z);
        s_x[wr][load_col + 3] = ToHalf(a.w);
        s_x[wr][load_col + 4] = ToHalf(b.x);
        s_x[wr][load_col + 5] = ToHalf(b.y);
        s_x[wr][load_col + 6] = ToHalf(b.z);
        s_x[wr][load_col + 7] = ToHalf(b.w);
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i)
          s_x[wr][load_col + i] = _Float16(0.0F);
      }
    }
    __syncthreads();

#pragma unroll
    for (std::uint32_t ks = 0; ks < 2; ++ks) {
      const Half16 a0 = LoadHalf16(&s_w[wm * 32 + sub][ks * 16]);
      const Half16 a1 = LoadHalf16(&s_w[wm * 32 + 16 + sub][ks * 16]);
#pragma unroll
      for (std::uint32_t j = 0; j < 4; ++j) {
        if (kPartial && n0 + TokenTile<kPartial>(wn, j) >= rows)
          break;
        const Half16 b =
            LoadHalf16(&s_x[TokenTile<kPartial>(wn, j) + sub][ks * 16]);
        acc[0][j] =
            __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b, acc[0][j]);
        acc[1][j] =
            __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b, acc[1][j]);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (std::uint32_t j = 0; j < 4; ++j) {
    const std::uint32_t n = n0 + TokenTile<kPartial>(wn, j) + sub;
    if (n < rows) {
#pragma unroll
      for (std::uint32_t mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (std::uint32_t i = 0; i < 8; ++i) {
          const std::uint32_t r = wm * 32 + mi * 16 + 2 * i + half;
          if (r < grp.tall)
            grp.y[std::size_t{n} * grp.m + grp.first_row + r] = acc[mi][j][i];
        }
      }
    }
  }
}

using v4i = int __attribute__((ext_vector_type(4)));
using v8i = int __attribute__((ext_vector_type(8)));

struct Q8Scratch {
  void* ptr{nullptr};
  std::size_t capacity_elems{0};
  Q8Activations view{};
  hipStream_t aux_stream{nullptr};
  hipEvent_t ready_event{nullptr};
  hipEvent_t done_event{nullptr};
};

Q8Scratch& GetQ8Scratch(hipStream_t stream, std::uint32_t rows,
                        std::uint32_t cols) {
  static std::mutex mu;
  static std::unordered_map<hipStream_t, Q8Scratch> by_stream;
  const std::size_t needed = std::size_t{rows} * cols;
  std::lock_guard<std::mutex> lock(mu);
  Q8Scratch& s = by_stream[stream];
  if (s.aux_stream == nullptr) {
    if (hipStreamCreateWithFlags(&s.aux_stream, hipStreamNonBlocking) !=
            hipSuccess ||
        hipEventCreateWithFlags(&s.ready_event, hipEventDisableTiming) !=
            hipSuccess ||
        hipEventCreateWithFlags(&s.done_event, hipEventDisableTiming) !=
            hipSuccess) {
      throw std::runtime_error("muse_glimmer: no aux stream for Q8_1 scratch");
    }
  }
  if (needed > s.capacity_elems) {
    if (s.ptr != nullptr) {
      (void)hipStreamSynchronize(stream);
      (void)hipStreamSynchronize(s.aux_stream);
      (void)hipFree(s.ptr);
      s.ptr = nullptr;
    }
    const std::size_t cap = std::max(needed, std::size_t{16} * 19968);
    const std::size_t codes_bytes = (cap + 255) / 256 * 256;
    const std::size_t meta_bytes =
        ((cap / 32) * sizeof(float) + 255) / 256 * 256;
    if (hipMalloc(&s.ptr, codes_bytes + 2 * meta_bytes) != hipSuccess)
      throw std::runtime_error(
          "muse_glimmer: no device memory for Q8_1 scratch");
    s.capacity_elems = cap;
    auto* base = static_cast<std::uint8_t*>(s.ptr);
    s.view.codes = reinterpret_cast<std::uint32_t*>(base);
    s.view.scales = reinterpret_cast<float*>(base + codes_bytes);
    s.view.sums = reinterpret_cast<float*>(base + codes_bytes + meta_bytes);
  }
  return s;
}

/// One block per (row, 256-col group); 8 waves of 32 lanes each quantize one
/// 32-element sub-block to symmetric INT8 (Q8_1).
__global__ void __launch_bounds__(kThreads)
    QuantizeQ8_1Kernel(const float* __restrict__ x, Q8Activations out,
                       std::uint32_t cols) {
  const std::uint32_t groups = cols / kGroup;
  const std::uint32_t row = blockIdx.x / groups;
  const std::uint32_t g = blockIdx.x % groups;
  const std::uint32_t wave = threadIdx.x / kLanes;
  const std::uint32_t lane = threadIdx.x % kLanes;
  const std::size_t sb_idx =
      std::size_t{row} * (cols / 32) + std::size_t{g} * 8 + wave;
  const float v = x[sb_idx * 32 + lane];
  const float top = WaveMax(fabsf(v));
  const float scale = top * (1.0F / 127.0F);
  const float inv = top > 0.0F ? (127.0F / top) : 0.0F;
  const int q = static_cast<int>(fminf(fmaxf(rintf(v * inv), -127.0F), 127.0F));
  const std::uint32_t b0 = static_cast<std::uint32_t>(q) & 0xFFU;
  const std::uint32_t b1 = __shfl_xor(b0, 1, 32);
  const std::uint32_t b2 = __shfl_xor(b0, 2, 32);
  const std::uint32_t b3 = __shfl_xor(b1, 2, 32);
  if ((lane & 3U) == 0U) {
    out.codes[sb_idx * 8 + (lane >> 2U)] =
        b0 | (b1 << 8U) | (b2 << 16U) | (b3 << 24U);
  }
  int qsum = q;
#pragma unroll
  for (int step = 16; step > 0; step >>= 1)
    qsum += __shfl_xor(qsum, step, 32);
  if (lane == 0) {
    out.scales[sb_idx] = scale;
    out.sums[sb_idx] = scale * static_cast<float>(qsum);
  }
}

/// A thread's next piece of an activation row. Two of these stay in registers
/// where an array of two went to scratch memory.
struct StagedRow {
  uint4 codes;
  float scale;
  float sum;
};

/// Fast INT8-WMMA small-batch kernel (1..16 rows, or 17..32 as two tiles that
/// share the weights in registers) for Q4_K, Q5_K and kQ4_KUniform. The
/// two-tile kernels keep to 192 VGPRs and 32 KB of LDS, so that four blocks fit
/// a WGP, not three. Reads split 16-byte headers (`meta`, loaded cooperatively
/// by tid < 128) and 128- or 160-byte payloads (`data`, software-pipelined into
/// VGPRs).
template<GgmlKind K, std::uint32_t kTiles>
__global__ void __launch_bounds__(kThreads)
    __attribute__((amdgpu_num_vgpr(192)))
    GemvQ45KInt8Kernel(GgmlParts parts, Q8Activations xq, std::uint32_t cols,
                       std::uint32_t rows) {
  constexpr std::uint32_t kTile = 16;
  constexpr bool kQ5K = K == GgmlKind::kQ5_K;
  constexpr bool kUniform = K == GgmlKind::kQ4_KUniform;
  constexpr std::size_t kHdr = kUniform ? 8 : 16;
  constexpr std::size_t kPayload = kQ5K ? 160 : 128;
  constexpr std::uint32_t kBlockVecs = kPayload / 16;  // 8 (Q4_K) or 10 (Q5_K)
  __shared__ uint4 s_xq[2][kTiles * kTile][16];
  __shared__ float s_xs[2][kTiles * kTile][8];
  __shared__ float s_xsum[2][kTiles * kTile][8];
  // Scales and minimums of the current group.
  __shared__ float2 s_sm[kWaves][kTile][kUniform ? 1 : 8];
  const auto bank = [](std::uint32_t row, std::uint32_t chunk) {
    return chunk ^ (row & 7U);
  };

  const std::uint32_t groups = cols / kGroup;
  const std::uint32_t sbs_per_row = cols / 32;
  const GgmlGroup grp =
      FindGgmlGroup(parts, blockIdx.x, groups, kPayload, kHdr);
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t wave = tid / kLanes;
  const std::uint32_t lane = tid % kLanes;
  const std::uint32_t sub = lane % kTile;
  const std::uint32_t half = lane / kTile;
  const std::uint32_t w_base = wave * kTile;
  const std::uint32_t w_local = w_base + sub;
  const bool live = w_local < grp.tall;
  const auto* const w_vecs = reinterpret_cast<const uint4*>(grp.base) +
                             std::size_t{live ? w_local : 0} * kBlockVecs;
  const auto* const meta_vecs = reinterpret_cast<const uint4*>(grp.meta);

  // Cooperative Q8_1 load coordinates: 256 threads load 16 rows x 8 sub-blocks
  // (each thread owns 1 row x 1/2 sub-block = 1 uint4 = 16 bytes).
  const std::uint32_t x_r = tid / 16;   // 0..15
  const std::uint32_t x_c = tid % 16;   // 0..15 (chunk = sb * 2 + h)
  const std::uint32_t x_sb = x_c >> 1;  // 0..7
  const std::uint32_t x_h = x_c & 1U;   // 0 or 1

  for (std::uint32_t r = x_r; r < kTiles * kTile; r += kTile) {
    if (r < rows)
      continue;
    for (int st = 0; st < 2; ++st) {
      s_xq[st][r][bank(r, x_c)] = make_uint4(0, 0, 0, 0);
      if (x_h == 0) {
        s_xs[st][r][x_sb] = 0.0F;
        s_xsum[st][r][x_sb] = 0.0F;
      }
    }
  }

  StagedRow next_low{};
  StagedRow next_high{};
  const auto each_tile = [&](const auto& run) {
    run(x_r, next_low);
    if constexpr (kTiles == 2)
      run(kTile + x_r, next_high);
  };
  uint4 hdr_next = make_uint4(0, 0, 0, 0);
  float2 sm_next = make_float2(0.0F, 0.0F);
  const auto fetch_stage = [&](std::uint32_t g) {
    each_tile([&](std::uint32_t r, StagedRow& next) {
      if (r < rows) {
        const std::size_t sb_idx =
            std::size_t{r} * sbs_per_row + std::size_t{g} * 8 + x_sb;
        next.codes =
            *reinterpret_cast<const uint4*>(xq.codes + sb_idx * 8 + x_h * 4);
        if (x_h == 0) {
          next.scale = xq.scales[sb_idx];
          next.sum = xq.sums[sb_idx];
        }
      }
    });
  };
  const auto commit_stage = [&](std::uint32_t g) {
    const std::uint32_t st = g & 1U;
    each_tile([&](std::uint32_t r, StagedRow& next) {
      if (r < rows) {
        s_xq[st][r][bank(r, x_c)] = next.codes;
        if (x_h == 0) {
          s_xs[st][r][x_sb] = next.scale;
          s_xsum[st][r][x_sb] = next.sum;
        }
      }
    });
  };

  uint4 blk_next[kBlockVecs];
  const auto fetch_blk = [&](std::uint32_t g) {
    const std::size_t base = std::size_t{g} * grp.tall * kBlockVecs;
#pragma unroll
    for (std::uint32_t v = 0; v < kBlockVecs; ++v)
      blk_next[v] = live ? w_vecs[base + v] : make_uint4(0, 0, 0, 0);
    if (live && half == 0) {
      const std::size_t at = std::size_t{g} * grp.tall + w_local;
      if constexpr (kUniform)
        sm_next = reinterpret_cast<const float2*>(grp.meta)[at];
      else
        hdr_next = meta_vecs[at];
    }
  };

  float total[kTiles][8] = {};
  fetch_stage(0);
  fetch_blk(0);
  commit_stage(0);
  if (groups > 1)
    fetch_stage(1);

  for (std::uint32_t g = 0; g < groups; ++g) {
    uint4 now[kBlockVecs];
#pragma unroll
    for (std::uint32_t v = 0; v < kBlockVecs; ++v)
      now[v] = blk_next[v];
    const uint4 hdr_now = hdr_next;
    const float2 sm_now = sm_next;
    if (g + 1 < groups)
      fetch_blk(g + 1);
    __syncthreads();
    if (g + 1 < groups)
      commit_stage(g + 1);
    if (g + 2 < groups)
      fetch_stage(g + 2);
    if (kUniform && half == 0) {
      s_sm[wave][sub][0] = sm_now;
    } else if (half == 0) {
      std::uint8_t hdr[16];
      __builtin_memcpy(hdr, &hdr_now, 16);
      const float d = Half(Load16(hdr));
      const float dmin = Half(Load16(hdr + 2));
#pragma unroll
      for (std::uint32_t sb = 0; sb < 8; ++sb) {
        float sc, m;
        ScaleMin(hdr + 4, sb, &sc, &m);
        s_sm[wave][sub][sb] = make_float2(d * sc, -dmin * m);
      }
    }
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_sched_barrier(0);

    const std::uint32_t st = g & 1U;
    constexpr std::uint32_t kQsVec = kQ5K ? 2 : 0;
    const uint4 qh0 = kQ5K ? now[0] : make_uint4(0, 0, 0, 0);
    const uint4 qh1 = kQ5K ? now[1] : make_uint4(0, 0, 0, 0);

#pragma unroll
    for (std::uint32_t grp64 = 0; grp64 < 4; ++grp64) {
      const uint4 qw0 = now[kQsVec + grp64 * 2];
      const uint4 qw1 = now[kQsVec + grp64 * 2 + 1];
#pragma unroll
      for (std::uint32_t qh_half = 0; qh_half < 2; ++qh_half) {
        const std::uint32_t sb = grp64 * 2 + qh_half;
        const std::uint32_t sh = qh_half * 4;
        std::uint32_t a0x = (qw0.x >> sh) & 0x0F0F0F0FU;
        std::uint32_t a0y = (qw0.y >> sh) & 0x0F0F0F0FU;
        std::uint32_t a0z = (qw0.z >> sh) & 0x0F0F0F0FU;
        std::uint32_t a0w = (qw0.w >> sh) & 0x0F0F0F0FU;
        std::uint32_t a1x = (qw1.x >> sh) & 0x0F0F0F0FU;
        std::uint32_t a1y = (qw1.y >> sh) & 0x0F0F0F0FU;
        std::uint32_t a1z = (qw1.z >> sh) & 0x0F0F0F0FU;
        std::uint32_t a1w = (qw1.w >> sh) & 0x0F0F0F0FU;
        if constexpr (kQ5K) {
          a0x |= ((qh0.x >> sb) & 0x01010101U) << 4U;
          a0y |= ((qh0.y >> sb) & 0x01010101U) << 4U;
          a0z |= ((qh0.z >> sb) & 0x01010101U) << 4U;
          a0w |= ((qh0.w >> sb) & 0x01010101U) << 4U;
          a1x |= ((qh1.x >> sb) & 0x01010101U) << 4U;
          a1y |= ((qh1.y >> sb) & 0x01010101U) << 4U;
          a1z |= ((qh1.z >> sb) & 0x01010101U) << 4U;
          a1w |= ((qh1.w >> sb) & 0x01010101U) << 4U;
        }
        const v4i w0{int(a0x), int(a0y), int(a0z), int(a0w)};
        const v4i w1{int(a1x), int(a1y), int(a1z), int(a1w)};
#pragma unroll
        for (std::uint32_t t = 0; t < kTiles; ++t) {
          const std::uint32_t row = t * kTile + sub;
          const uint4 xb0 = s_xq[st][row][bank(row, sb * 2)];
          const uint4 xb1 = s_xq[st][row][bank(row, sb * 2 + 1)];
          const v4i b0{int(xb0.x), int(xb0.y), int(xb0.z), int(xb0.w)};
          const v4i b1{int(xb1.x), int(xb1.y), int(xb1.z), int(xb1.w)};
          v8i sum{0, 0, 0, 0, 0, 0, 0, 0};
          sum = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, w0, true, b0,
                                                           sum, false);
          sum = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, w1, true, b1,
                                                           sum, false);
          const float xs = s_xs[st][row][sb];
          const float xsum = s_xsum[st][row][sb];
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const float2 sm = s_sm[wave][2 * i + half][kUniform ? 0 : sb];
            total[t][i] = fmaf(static_cast<float>(sum[i]) * xs, sm.x,
                               fmaf(xsum, sm.y, total[t][i]));
          }
        }
      }
      __builtin_amdgcn_sched_barrier(0);
    }
  }

#pragma unroll
  for (std::uint32_t t = 0; t < kTiles; ++t) {
    const std::uint32_t row = t * kTile + sub;
    if (row < rows) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const std::uint32_t r = w_base + 2 * i + half;
        if (r < grp.tall)
          grp.y[std::size_t{row} * grp.m + grp.first_row + r] = total[t][i];
      }
    }
  }
}

/// Fast double-buffered INT8-WMMA prefill GEMM (128x128 tiles) for Q4_K / Q5_K.
/// Reads split 16-byte headers once per 256-col block (cached in registers
/// across all 8 sub-blocks) and 128-/160-byte payloads.
template<GgmlKind K, bool kPartial>
__global__ void __launch_bounds__(kThreads)
    GemmQ45KInt8Kernel(GgmlParts parts, Q8Activations xq, std::uint32_t cols,
                       std::uint32_t rows, std::uint32_t first_tile) {
  constexpr std::uint32_t kBm = kRowGroup;  // 128
  constexpr std::uint32_t kBn = 128;
  constexpr bool kQ5K = K == GgmlKind::kQ5_K;
  constexpr bool kUniform = K == GgmlKind::kQ4_KUniform;
  constexpr std::size_t kHdr = kUniform ? 8 : 16;
  constexpr std::size_t kPayload = kQ5K ? 160 : 128;
  __shared__ std::uint32_t s_wq[2][kBm][9];
  __shared__ std::uint32_t s_xq[2][kBn][9];
  __shared__ float2 s_wsm[2][kBm];
  __shared__ float s_xs[2][kBn];
  __shared__ float s_xsum[2][kBn];

  const std::uint32_t groups = cols / kGroup;
  const std::uint32_t total_sbs = cols / 32;
  const GgmlGroup grp =
      FindGgmlGroup(parts, blockIdx.x, groups, kPayload, kHdr);
  const auto* const meta_vecs = reinterpret_cast<const uint4*>(grp.meta);
  const std::uint32_t n0 = (first_tile + blockIdx.y) * kBn;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t wave = tid / kLanes;
  const std::uint32_t lane = tid % kLanes;
  const std::uint32_t wm = wave / 2;  // 0..3 -> 32 M rows (2 tiles)
  const std::uint32_t wn = wave % 2;  // 0..1 -> 64 N tokens (4 tiles)
  const std::uint32_t sub = lane % 16;
  const std::uint32_t half = lane / 16;

  const std::uint32_t lr = tid / 2;    // 0..127
  const std::uint32_t h16 = tid & 1U;  // 0 or 1 (16 bytes each)

  // This thread's share of the next step, as loaded: decoding it here would
  // wait for the loads before the products. The codes last for two steps, the
  // header for a group.
  uint4 codes_next = make_uint4(0, 0, 0, 0);
  uint4 high_next = make_uint4(0, 0, 0, 0);  // Q5_K's fifth bits
  uint4 header_next = make_uint4(0, 0, 0, 0);
  float2 sm_next = make_float2(0.0F, 0.0F);
  uint4 xq_next = make_uint4(0, 0, 0, 0);
  float xs_next = 0.0F;
  float xsum_next = 0.0F;

  const auto fetch = [&](std::uint32_t step) {
    const std::uint32_t g = step >> 3U;
    const std::uint32_t sb = step & 7U;
    if (sb == 0 && tid < grp.tall) {
      const std::size_t at = std::size_t{g} * grp.tall + tid;
      if constexpr (kUniform)
        sm_next = reinterpret_cast<const float2*>(grp.meta)[at];
      else
        header_next = meta_vecs[at];
    }
    if (sb % 2 == 0 && lr < grp.tall) {
      const auto* const block = reinterpret_cast<const uint4*>(
          grp.base + (std::size_t{g} * grp.tall + lr) * kPayload);
      codes_next = block[(kQ5K ? 2 : 0) + sb + h16];
      if (kQ5K && sb == 0)
        high_next = block[h16];
    }
    const std::uint32_t n = n0 + lr;
    if (n < rows) {
      const std::size_t sb_idx = std::size_t{n} * total_sbs + step;
      xq_next =
          *reinterpret_cast<const uint4*>(xq.codes + sb_idx * 8 + h16 * 4);
      if (h16 == 0) {
        xs_next = xq.scales[sb_idx];
        xsum_next = xq.sums[sb_idx];
      }
    }
  };
  const auto commit = [&](std::uint32_t step) {
    const std::uint32_t st = step & 1U;
    const std::uint32_t sb = step & 7U;
    if (tid < kBm) {
      if constexpr (!kUniform) {
        // Of a header's bytes 4..15: the low 6 bits of the first 8 are scales
        // and minimums 0..3, their top bits those of 4..7, whose low ones
        // follow.
        const std::uint32_t at = 8 * (sb & 3U);
        const std::uint32_t sc = (header_next.y >> at) & 0xFFU;
        const std::uint32_t m = (header_next.z >> at) & 0xFFU;
        const std::uint32_t low = (header_next.w >> at) & 0xFFU;
        const float d = Half(static_cast<std::uint16_t>(header_next.x));
        const float dmin =
            Half(static_cast<std::uint16_t>(header_next.x >> 16U));
        sm_next = make_float2(
            d * static_cast<float>(sb < 4 ? sc & 63U
                                          : (low & 15U) | (sc >> 6U) << 4U),
            -dmin * static_cast<float>(sb < 4 ? m & 63U
                                              : (low >> 4U) | (m >> 6U) << 4U));
      }
      s_wsm[st][tid] = sm_next;
    }
    const std::uint32_t sh = (sb & 1U) * 4;
    const auto code = [&](std::uint32_t low, std::uint32_t high) {
      const std::uint32_t four = (low >> sh) & 0x0F0F0F0FU;
      return kQ5K ? four | ((high >> sb) & 0x01010101U) << 4U : four;
    };
    std::uint32_t* const w = &s_wq[st][lr][h16 * 4];
    w[0] = code(codes_next.x, high_next.x);
    w[1] = code(codes_next.y, high_next.y);
    w[2] = code(codes_next.z, high_next.z);
    w[3] = code(codes_next.w, high_next.w);
    std::uint32_t* const x = &s_xq[st][lr][h16 * 4];
    x[0] = xq_next.x;
    x[1] = xq_next.y;
    x[2] = xq_next.z;
    x[3] = xq_next.w;
    if (h16 == 0) {
      s_xs[st][lr] = xs_next;
      s_xsum[st][lr] = xsum_next;
    }
  };

  float acc[2][4][8] = {};
  fetch(0);
  commit(0);
  if (total_sbs > 1)
    fetch(1);

  for (std::uint32_t step = 0; step < total_sbs; ++step) {
    __syncthreads();
    if (step + 1 < total_sbs)
      commit(step + 1);
    if (step + 2 < total_sbs)
      fetch(step + 2);
    __builtin_amdgcn_sched_barrier(0);

    const std::uint32_t st = step & 1U;
    const std::uint32_t* const wa0 = s_wq[st][wm * 32 + sub];
    const std::uint32_t* const wa1 = s_wq[st][wm * 32 + 16 + sub];
    const v4i a0_0{int(wa0[0]), int(wa0[1]), int(wa0[2]), int(wa0[3])};
    const v4i a0_1{int(wa0[4]), int(wa0[5]), int(wa0[6]), int(wa0[7])};
    const v4i a1_0{int(wa1[0]), int(wa1[1]), int(wa1[2]), int(wa1[3])};
    const v4i a1_1{int(wa1[4]), int(wa1[5]), int(wa1[6]), int(wa1[7])};
#pragma unroll
    for (std::uint32_t j = 0; j < 4; ++j) {
      if (kPartial && n0 + TokenTile<kPartial>(wn, j) >= rows)
        break;
      const std::uint32_t xr = TokenTile<kPartial>(wn, j) + sub;
      const std::uint32_t* const xb = s_xq[st][xr];
      const v4i b0{int(xb[0]), int(xb[1]), int(xb[2]), int(xb[3])};
      const v4i b1{int(xb[4]), int(xb[5]), int(xb[6]), int(xb[7])};
      v8i s0{0, 0, 0, 0, 0, 0, 0, 0};
      v8i s1{0, 0, 0, 0, 0, 0, 0, 0};
      s0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, a0_0, true, b0, s0,
                                                      false);
      s0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, a0_1, true, b1, s0,
                                                      false);
      s1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, a1_0, true, b0, s1,
                                                      false);
      s1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, a1_1, true, b1, s1,
                                                      false);
      const float xs = s_xs[st][xr];
      const float xsum = s_xsum[st][xr];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float2 sm0 = s_wsm[st][wm * 32 + 2 * i + half];
        const float2 sm1 = s_wsm[st][wm * 32 + 16 + 2 * i + half];
        acc[0][j][i] = fmaf(static_cast<float>(s0[i]) * xs, sm0.x,
                            fmaf(xsum, sm0.y, acc[0][j][i]));
        acc[1][j][i] = fmaf(static_cast<float>(s1[i]) * xs, sm1.x,
                            fmaf(xsum, sm1.y, acc[1][j][i]));
      }
    }
  }

#pragma unroll
  for (std::uint32_t j = 0; j < 4; ++j) {
    const std::uint32_t n = n0 + TokenTile<kPartial>(wn, j) + sub;
    if (n < rows) {
#pragma unroll
      for (std::uint32_t mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (std::uint32_t i = 0; i < 8; ++i) {
          const std::uint32_t r = wm * 32 + mi * 16 + 2 * i + half;
          if (r < grp.tall)
            grp.y[std::size_t{n} * grp.m + grp.first_row + r] = acc[mi][j][i];
        }
      }
    }
  }
}

__device__ __forceinline__ std::uint32_t ApplySign4(std::uint32_t g,
                                                    std::uint32_t sm) {
  const std::uint32_t ones = (sm * 0x00204081U) & 0x01010101U;
  return (g ^ (ones * 0xFFU)) + ones;
}

__device__ __forceinline__ std::uint32_t Q6Signed4(std::uint32_t ql_w,
                                                   std::uint32_t qh_w,
                                                   std::uint32_t ql_shift,
                                                   std::uint32_t qh_shift) {
  const std::uint32_t u = ((ql_w >> ql_shift) & 0x0F0F0F0FU) |
                          (((qh_w >> qh_shift) & 0x03030303U) << 4U);
  return (u & 0x1F1F1F1FU) | (((~u) & 0x20202020U) * 7U);
}

/// Fast INT8-WMMA small-batch kernel (1..16 rows) for IQ3_S.
/// Software-pipelines 128-element halves (half the VGPR pressure, zero spill)
/// and uses signed x signed INT8-WMMA against Q8_1 activations.
struct Iq3sHalfRaw {
  uint4 qs[2];       // 32 bytes (4 sub-blocks x 8 bytes)
  std::uint32_t qh;  // 4 bytes (4 sub-blocks)
  uint4 signs;       // 16 bytes (4 sub-blocks x 4 bytes)
};

template<std::uint32_t kTiles>
__global__ void __launch_bounds__(kThreads)
    __attribute__((amdgpu_num_vgpr(192)))
    GemvIQ3SInt8Kernel(GgmlParts parts, Q8Activations xq, std::uint32_t cols,
                       std::uint32_t rows) {
  constexpr std::uint32_t kTile = 16;
  constexpr std::size_t kUnit = 110;
  __shared__ uint4 s_xq[2][kTiles * kTile][16];
  __shared__ float s_xs[2][kTiles * kTile][8];
  __shared__ float s_db[kWaves][kTile][8];
  const auto bank = [](std::uint32_t row, std::uint32_t chunk) {
    return chunk ^ (row & 7U);
  };

  const std::uint32_t groups = cols / kGroup;
  const std::uint32_t sbs_per_row = cols / 32;
  const GgmlGroup grp = FindGgmlGroup(parts, blockIdx.x, groups, kUnit);
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t wave = tid / kLanes;
  const std::uint32_t lane = tid % kLanes;
  const std::uint32_t sub = lane % kTile;
  const std::uint32_t half = lane / kTile;
  const std::uint32_t w_base = wave * kTile;
  const std::uint32_t w_local = w_base + sub;
  const bool live = w_local < grp.tall;

  const std::uint32_t x_r = tid / 16;
  const std::uint32_t x_c = tid % 16;
  const std::uint32_t x_sb = x_c >> 1;
  const std::uint32_t x_h = x_c & 1U;

  for (std::uint32_t r = x_r; r < kTiles * kTile; r += kTile) {
    if (r < rows)
      continue;
    for (int st = 0; st < 2; ++st) {
      s_xq[st][r][bank(r, x_c)] = make_uint4(0, 0, 0, 0);
      if (x_h == 0)
        s_xs[st][r][x_sb] = 0.0F;
    }
  }

  StagedRow next_low{};
  StagedRow next_high{};
  const auto each_tile = [&](const auto& run) {
    run(x_r, next_low);
    if constexpr (kTiles == 2)
      run(kTile + x_r, next_high);
  };
  const auto fetch_x = [&](std::uint32_t g) {
    each_tile([&](std::uint32_t r, StagedRow& next) {
      if (r < rows) {
        const std::size_t sb_idx =
            std::size_t{r} * sbs_per_row + std::size_t{g} * 8 + x_sb;
        next.codes =
            *reinterpret_cast<const uint4*>(xq.codes + sb_idx * 8 + x_h * 4);
        if (x_h == 0)
          next.scale = xq.scales[sb_idx];
      }
    });
  };
  const auto commit_x = [&](std::uint32_t g) {
    const std::uint32_t st = g & 1U;
    each_tile([&](std::uint32_t r, StagedRow& next) {
      if (r < rows) {
        s_xq[st][r][bank(r, x_c)] = next.codes;
        if (x_h == 0)
          s_xs[st][r][x_sb] = next.scale;
      }
    });
  };

  Iq3sHalfRaw h_next{};
  std::uint16_t d_next = 0;
  std::uint32_t sc_next = 0;
  const auto fetch_half = [&](std::uint32_t g, std::uint32_t n) {
    if (live) {
      const std::uint8_t* const p =
          grp.base + (std::size_t{g} * grp.tall + w_local) * kUnit;
      __builtin_memcpy(&h_next.qs[0], p + 2 + n * 32, 16);
      __builtin_memcpy(&h_next.qs[1], p + 18 + n * 32, 16);
      __builtin_memcpy(&h_next.qh, p + 66 + n * 4, 4);
      __builtin_memcpy(&h_next.signs, p + 74 + n * 16, 16);
      if (n == 0 && half == 0) {
        __builtin_memcpy(&d_next, p, 2);
        __builtin_memcpy(&sc_next, p + 106, 4);
      }
    }
  };

  float total[kTiles][8] = {};
  fetch_x(0);
  fetch_half(0, 0);
  commit_x(0);
  if (groups > 1)
    fetch_x(1);

  for (std::uint32_t g = 0; g < groups; ++g) {
    __syncthreads();
    if (g + 1 < groups)
      commit_x(g + 1);
    if (g + 2 < groups)
      fetch_x(g + 2);

    if (half == 0) {
      const float d = live ? Half(d_next) : 0.0F;
#pragma unroll
      for (std::uint32_t sb = 0; sb < 8; ++sb) {
        const std::uint32_t sn = (sc_next >> (4U * sb)) & 0xFU;
        s_db[wave][sub][sb] = d * static_cast<float>(1 + 2 * sn);
      }
    }
    __builtin_amdgcn_wave_barrier();

    const std::uint32_t st = g & 1U;
#pragma unroll
    for (std::uint32_t n = 0; n < 2; ++n) {
      const Iq3sHalfRaw now = h_next;
      if (n == 0)
        fetch_half(g, 1);
      else if (g + 1 < groups)
        fetch_half(g + 1, 0);
      __builtin_amdgcn_sched_barrier(0);

      const std::uint32_t qs_w[8] = {now.qs[0].x, now.qs[0].y, now.qs[0].z,
                                     now.qs[0].w, now.qs[1].x, now.qs[1].y,
                                     now.qs[1].z, now.qs[1].w};
      const std::uint32_t sg_w[4] = {now.signs.x, now.signs.y, now.signs.z,
                                     now.signs.w};
#pragma unroll
      for (std::uint32_t k = 0; k < 4; ++k) {
        const std::uint32_t sb = n * 4 + k;
        const std::uint32_t qh = (now.qh >> (8U * k)) & 0xFFU;
        const std::uint32_t qw0 = qs_w[2 * k];
        const std::uint32_t qw1 = qs_w[2 * k + 1];
        const std::uint32_t sg = sg_w[k];
        const std::uint32_t a0 = ApplySign4(
            kIq3sGridDev[(qw0 & 0xFFU) | ((qh << 8U) & 256U)], sg & 0xFU);
        const std::uint32_t a1 = ApplySign4(
            kIq3sGridDev[((qw0 >> 8U) & 0xFFU) | ((qh << 7U) & 256U)],
            (sg >> 4U) & 0xFU);
        const std::uint32_t a2 = ApplySign4(
            kIq3sGridDev[((qw0 >> 16U) & 0xFFU) | ((qh << 6U) & 256U)],
            (sg >> 8U) & 0xFU);
        const std::uint32_t a3 = ApplySign4(
            kIq3sGridDev[((qw0 >> 24U) & 0xFFU) | ((qh << 5U) & 256U)],
            (sg >> 12U) & 0xFU);
        const std::uint32_t a4 =
            ApplySign4(kIq3sGridDev[(qw1 & 0xFFU) | ((qh << 4U) & 256U)],
                       (sg >> 16U) & 0xFU);
        const std::uint32_t a5 = ApplySign4(
            kIq3sGridDev[((qw1 >> 8U) & 0xFFU) | ((qh << 3U) & 256U)],
            (sg >> 20U) & 0xFU);
        const std::uint32_t a6 = ApplySign4(
            kIq3sGridDev[((qw1 >> 16U) & 0xFFU) | ((qh << 2U) & 256U)],
            (sg >> 24U) & 0xFU);
        const std::uint32_t a7 = ApplySign4(
            kIq3sGridDev[((qw1 >> 24U) & 0xFFU) | ((qh << 1U) & 256U)],
            (sg >> 28U) & 0xFU);
        const v4i w0{int(a0), int(a1), int(a2), int(a3)};
        const v4i w1{int(a4), int(a5), int(a6), int(a7)};
#pragma unroll
        for (std::uint32_t t = 0; t < kTiles; ++t) {
          const std::uint32_t row = t * kTile + sub;
          const uint4 xb0 = s_xq[st][row][bank(row, sb * 2)];
          const uint4 xb1 = s_xq[st][row][bank(row, sb * 2 + 1)];
          const v4i b0{int(xb0.x), int(xb0.y), int(xb0.z), int(xb0.w)};
          const v4i b1{int(xb1.x), int(xb1.y), int(xb1.z), int(xb1.w)};
          v8i sum{0, 0, 0, 0, 0, 0, 0, 0};
          sum = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, w0, true, b0,
                                                           sum, false);
          sum = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, w1, true, b1,
                                                           sum, false);
          const float xs = s_xs[st][row][sb];
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            total[t][i] = fmaf(static_cast<float>(sum[i]) * xs,
                               s_db[wave][2 * i + half][sb], total[t][i]);
          }
        }
        __builtin_amdgcn_sched_barrier(0);
      }
    }
  }

#pragma unroll
  for (std::uint32_t t = 0; t < kTiles; ++t) {
    const std::uint32_t row = t * kTile + sub;
    if (row < rows) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const std::uint32_t r = w_base + 2 * i + half;
        if (r < grp.tall)
          grp.y[std::size_t{row} * grp.m + grp.first_row + r] = total[t][i];
      }
    }
  }
}

/// Double-buffered INT8-WMMA prefill GEMM (128x128 tiles) for IQ3_S.
template<bool kPartial>
__global__ void __launch_bounds__(kThreads)
    GemmIQ3SInt8Kernel(GgmlParts parts, Q8Activations xq, std::uint32_t cols,
                       std::uint32_t rows, std::uint32_t first_tile) {
  constexpr std::uint32_t kBm = kRowGroup;
  constexpr std::uint32_t kBn = 128;
  constexpr std::size_t kUnit = 110;
  __shared__ std::uint32_t s_wq[2][kBm][9];
  __shared__ std::uint32_t s_xq[2][kBn][9];
  __shared__ std::uint32_t s_grid[512];
  __shared__ float s_wdb[2][kBm];
  __shared__ float s_xs[2][kBn];

  const std::uint32_t groups = cols / kGroup;
  const std::uint32_t total_sbs = cols / 32;
  const GgmlGroup grp = FindGgmlGroup(parts, blockIdx.x, groups, kUnit);
  const std::uint32_t n0 = (first_tile + blockIdx.y) * kBn;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t wave = tid / kLanes;
  const std::uint32_t lane = tid % kLanes;
  const std::uint32_t wm = wave / 2;
  const std::uint32_t wn = wave % 2;
  const std::uint32_t sub = lane % 16;
  const std::uint32_t half = lane / 16;

  const std::uint32_t lr = tid / 2;
  const std::uint32_t h16 = tid & 1U;

  s_grid[tid] = kIq3sGridDev[tid];
  s_grid[tid + kThreads] = kIq3sGridDev[tid + kThreads];

  // This thread's share of the next step, as loaded (GemmQ45KInt8Kernel).
  std::uint32_t qs_next = 0;     // four grid indices, without their top bits
  std::uint32_t signs_next = 0;  // of their 16 values
  std::uint32_t qh_next = 0;     // the top bits of a sub-block's eight
  std::uint32_t scales_next = 0;
  std::uint16_t d_next = 0;
  uint4 xq_next = make_uint4(0, 0, 0, 0);
  float xs_next = 0.0F;

  const auto fetch = [&](std::uint32_t step) {
    const std::uint32_t g = step >> 3U;
    const std::uint32_t sb = step & 7U;
    const std::uint8_t* const g_base =
        grp.base + std::size_t{g} * grp.tall * kUnit;
    if (sb == 0 && tid < grp.tall) {
      const std::uint8_t* const wb = g_base + std::size_t{tid} * kUnit;
      __builtin_memcpy(&d_next, wb, 2);
      __builtin_memcpy(&scales_next, wb + 106, 4);
    }
    if (lr < grp.tall) {
      const std::uint8_t* const wb = g_base + std::size_t{lr} * kUnit;
      __builtin_memcpy(&qs_next, wb + 2 + sb * 8 + h16 * 4, 4);
      signs_next = Load16(wb + 74 + sb * 4 + h16 * 2);
      qh_next = wb[66 + sb];
    }
    const std::uint32_t n = n0 + lr;
    if (n < rows) {
      const std::size_t sb_idx = std::size_t{n} * total_sbs + step;
      xq_next =
          *reinterpret_cast<const uint4*>(xq.codes + sb_idx * 8 + h16 * 4);
      if (h16 == 0)
        xs_next = xq.scales[sb_idx];
    }
  };
  const auto commit = [&](std::uint32_t step) {
    const std::uint32_t st = step & 1U;
    const std::uint32_t sb = step & 7U;
    if (tid < kBm)
      s_wdb[st][tid] =
          Half(d_next) *
          static_cast<float>(1 + 2 * ((scales_next >> (4 * sb)) & 15U));
    if (h16 == 0)
      s_xs[st][lr] = xs_next;
#pragma unroll
    for (std::uint32_t k = 0; k < 4; ++k) {
      const std::uint32_t index = ((qs_next >> (8 * k)) & 0xFFU) |
                                  (((qh_next >> (h16 * 4 + k)) & 1U) << 8U);
      s_wq[st][lr][h16 * 4 + k] =
          ApplySign4(s_grid[index], (signs_next >> (4 * k)) & 15U);
    }
    s_xq[st][lr][h16 * 4 + 0] = xq_next.x;
    s_xq[st][lr][h16 * 4 + 1] = xq_next.y;
    s_xq[st][lr][h16 * 4 + 2] = xq_next.z;
    s_xq[st][lr][h16 * 4 + 3] = xq_next.w;
  };
  __syncthreads();

  float acc[2][4][8] = {};
  fetch(0);
  commit(0);
  if (total_sbs > 1)
    fetch(1);

  for (std::uint32_t step = 0; step < total_sbs; ++step) {
    __syncthreads();
    if (step + 1 < total_sbs)
      commit(step + 1);
    if (step + 2 < total_sbs)
      fetch(step + 2);
    __builtin_amdgcn_sched_barrier(0);

    const std::uint32_t st = step & 1U;
    const std::uint32_t* const wa0 = s_wq[st][wm * 32 + sub];
    const std::uint32_t* const wa1 = s_wq[st][wm * 32 + 16 + sub];
    const v4i a0_0{int(wa0[0]), int(wa0[1]), int(wa0[2]), int(wa0[3])};
    const v4i a0_1{int(wa0[4]), int(wa0[5]), int(wa0[6]), int(wa0[7])};
    const v4i a1_0{int(wa1[0]), int(wa1[1]), int(wa1[2]), int(wa1[3])};
    const v4i a1_1{int(wa1[4]), int(wa1[5]), int(wa1[6]), int(wa1[7])};
#pragma unroll
    for (std::uint32_t j = 0; j < 4; ++j) {
      if (kPartial && n0 + TokenTile<kPartial>(wn, j) >= rows)
        break;
      const std::uint32_t xr = TokenTile<kPartial>(wn, j) + sub;
      const std::uint32_t* const xb = s_xq[st][xr];
      const v4i b0{int(xb[0]), int(xb[1]), int(xb[2]), int(xb[3])};
      const v4i b1{int(xb[4]), int(xb[5]), int(xb[6]), int(xb[7])};
      v8i s0{0, 0, 0, 0, 0, 0, 0, 0};
      v8i s1{0, 0, 0, 0, 0, 0, 0, 0};
      s0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0_0, true, b0, s0,
                                                      false);
      s0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0_1, true, b1, s0,
                                                      false);
      s1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1_0, true, b0, s1,
                                                      false);
      s1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1_1, true, b1, s1,
                                                      false);
      const float xs = s_xs[st][xr];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        acc[0][j][i] = fmaf(static_cast<float>(s0[i]) * xs,
                            s_wdb[st][wm * 32 + 2 * i + half], acc[0][j][i]);
        acc[1][j][i] =
            fmaf(static_cast<float>(s1[i]) * xs,
                 s_wdb[st][wm * 32 + 16 + 2 * i + half], acc[1][j][i]);
      }
    }
  }

#pragma unroll
  for (std::uint32_t j = 0; j < 4; ++j) {
    const std::uint32_t n = n0 + TokenTile<kPartial>(wn, j) + sub;
    if (n < rows) {
#pragma unroll
      for (std::uint32_t mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (std::uint32_t i = 0; i < 8; ++i) {
          const std::uint32_t r = wm * 32 + mi * 16 + 2 * i + half;
          if (r < grp.tall)
            grp.y[std::size_t{n} * grp.m + grp.first_row + r] = acc[mi][j][i];
        }
      }
    }
  }
}

struct Q6kHalfRaw {
  uint4 ql[4];
  uint4 qh[2];
};

/// Fast INT8-WMMA small-batch kernel (1..16 rows) for Q6_K.
/// Software-pipelines 128-element halves directly into VGPRs (keeping register
/// pressure low) and uses signed x signed INT8-WMMA per 16-element sub-block.
template<std::uint32_t kTiles>
__global__ void __launch_bounds__(kThreads)
    GemvQ6KInt8Kernel(GgmlParts parts, Q8Activations xq, std::uint32_t cols,
                      std::uint32_t rows) {
  constexpr std::uint32_t kTile = 16;
  constexpr std::size_t kUnit = 210;
  __shared__ std::uint32_t s_xq[2][kTiles * kTile][8][9];
  __shared__ float s_xs[2][kTiles * kTile][8];
  __shared__ float s_sc[kWaves][kTile][16];

  const std::uint32_t groups = cols / kGroup;
  const std::uint32_t sbs_per_row = cols / 32;
  const GgmlGroup grp = FindGgmlGroup(parts, blockIdx.x, groups, kUnit);
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t wave = tid / kLanes;
  const std::uint32_t lane = tid % kLanes;
  const std::uint32_t sub = lane % kTile;
  const std::uint32_t half = lane / kTile;
  const std::uint32_t w_base = wave * kTile;
  const std::uint32_t w_local = w_base + sub;
  const bool live = w_local < grp.tall;

  const std::uint32_t x_r = tid / 16;
  const std::uint32_t x_sb = (tid % 16) / 2;
  const std::uint32_t x_h = tid & 1U;

  for (std::uint32_t r = x_r; r < kTiles * kTile; r += kTile) {
    if (r < rows)
      continue;
    for (int st = 0; st < 2; ++st) {
      s_xq[st][r][x_sb][x_h * 4 + 0] = 0;
      s_xq[st][r][x_sb][x_h * 4 + 1] = 0;
      s_xq[st][r][x_sb][x_h * 4 + 2] = 0;
      s_xq[st][r][x_sb][x_h * 4 + 3] = 0;
      if (x_h == 0)
        s_xs[st][r][x_sb] = 0.0F;
    }
  }

  StagedRow next_low{};
  StagedRow next_high{};
  const auto each_tile = [&](const auto& run) {
    run(x_r, next_low);
    if constexpr (kTiles == 2)
      run(kTile + x_r, next_high);
  };
  const auto fetch_x = [&](std::uint32_t g) {
    each_tile([&](std::uint32_t r, StagedRow& next) {
      if (r < rows) {
        const std::size_t sb_idx =
            std::size_t{r} * sbs_per_row + std::size_t{g} * 8 + x_sb;
        next.codes =
            *reinterpret_cast<const uint4*>(xq.codes + sb_idx * 8 + x_h * 4);
        if (x_h == 0)
          next.scale = xq.scales[sb_idx];
      }
    });
  };
  const auto commit_x = [&](std::uint32_t g) {
    const std::uint32_t st = g & 1U;
    each_tile([&](std::uint32_t r, StagedRow& next) {
      if (r < rows) {
        s_xq[st][r][x_sb][x_h * 4 + 0] = next.codes.x;
        s_xq[st][r][x_sb][x_h * 4 + 1] = next.codes.y;
        s_xq[st][r][x_sb][x_h * 4 + 2] = next.codes.z;
        s_xq[st][r][x_sb][x_h * 4 + 3] = next.codes.w;
        if (x_h == 0)
          s_xs[st][r][x_sb] = next.scale;
      }
    });
  };

  Q6kHalfRaw h_next{};
  uint4 sc_next = make_uint4(0, 0, 0, 0);
  std::uint16_t d_next = 0;
  const auto fetch_half = [&](std::uint32_t g, std::uint32_t n) {
    if (live) {
      const std::uint8_t* const p =
          grp.base + (std::size_t{g} * grp.tall + w_local) * kUnit;
#pragma unroll
      for (int i = 0; i < 4; ++i)
        __builtin_memcpy(&h_next.ql[i], p + n * 64 + i * 16, 16);
      __builtin_memcpy(&h_next.qh[0], p + 128 + n * 32, 16);
      __builtin_memcpy(&h_next.qh[1], p + 128 + n * 32 + 16, 16);
      if (n == 0 && half == 0) {
        __builtin_memcpy(&sc_next, p + 192, 16);
        __builtin_memcpy(&d_next, p + 208, 2);
      }
    }
  };

  float total[kTiles][8] = {};
  fetch_x(0);
  fetch_half(0, 0);
  commit_x(0);
  if (groups > 1)
    fetch_x(1);

  for (std::uint32_t g = 0; g < groups; ++g) {
    __syncthreads();
    if (g + 1 < groups)
      commit_x(g + 1);
    if (g + 2 < groups)
      fetch_x(g + 2);

    if (half == 0) {
      std::int8_t sc_bytes[16];
      __builtin_memcpy(sc_bytes, &sc_next, 16);
      const float d = live ? Half(d_next) : 0.0F;
#pragma unroll
      for (std::uint32_t s = 0; s < 16; ++s)
        s_sc[wave][sub][s] = d * static_cast<float>(sc_bytes[s]);
    }
    __builtin_amdgcn_wave_barrier();

    const std::uint32_t st = g & 1U;
#pragma unroll
    for (std::uint32_t n = 0; n < 2; ++n) {
      const Q6kHalfRaw now = h_next;
      if (n == 0)
        fetch_half(g, 1);
      else if (g + 1 < groups)
        fetch_half(g + 1, 0);
      __builtin_amdgcn_sched_barrier(0);

#pragma unroll
      for (std::uint32_t q = 0; q < 4; ++q) {
        const std::uint32_t ql_pair = q & 1U;
        const std::uint32_t ql_shift = q < 2 ? 0U : 4U;
        const std::uint32_t qh_shift = 2U * q;
        const std::uint32_t sb32 = 4 * n + q;
#pragma unroll
        for (std::uint32_t l16 = 0; l16 < 2; ++l16) {
          const uint4 qlv = now.ql[ql_pair * 2 + l16];
          const uint4 qhv = now.qh[l16];
          const v4i a{int(Q6Signed4(qlv.x, qhv.x, ql_shift, qh_shift)),
                      int(Q6Signed4(qlv.y, qhv.y, ql_shift, qh_shift)),
                      int(Q6Signed4(qlv.z, qhv.z, ql_shift, qh_shift)),
                      int(Q6Signed4(qlv.w, qhv.w, ql_shift, qh_shift))};
          const std::uint32_t sb16 = 8 * n + 2 * q + l16;
#pragma unroll
          for (std::uint32_t t = 0; t < kTiles; ++t) {
            const std::uint32_t row = t * kTile + sub;
            const std::uint32_t* const xb = s_xq[st][row][sb32];
            const float xs = s_xs[st][row][sb32];
            const v4i b{int(xb[l16 * 4 + 0]), int(xb[l16 * 4 + 1]),
                        int(xb[l16 * 4 + 2]), int(xb[l16 * 4 + 3])};
            v8i sum{0, 0, 0, 0, 0, 0, 0, 0};
            sum = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b,
                                                             sum, false);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              total[t][i] = fmaf(static_cast<float>(sum[i]) * xs,
                                 s_sc[wave][2 * i + half][sb16], total[t][i]);
            }
          }
        }
      }
    }
  }

#pragma unroll
  for (std::uint32_t t = 0; t < kTiles; ++t) {
    const std::uint32_t row = t * kTile + sub;
    if (row < rows) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const std::uint32_t r = w_base + 2 * i + half;
        if (r < grp.tall)
          grp.y[std::size_t{row} * grp.m + grp.first_row + r] = total[t][i];
      }
    }
  }
}

/// Double-buffered INT8-WMMA prefill GEMM (128x128 tiles) for Q6_K.
template<bool kPartial>
__global__ void __launch_bounds__(kThreads)
    GemmQ6KInt8Kernel(GgmlParts parts, Q8Activations xq, std::uint32_t cols,
                      std::uint32_t rows, std::uint32_t first_tile) {
  constexpr std::uint32_t kBm = kRowGroup;
  constexpr std::uint32_t kBn = 128;
  constexpr std::size_t kUnit = 210;
  __shared__ std::uint32_t s_wq[2][kBm][9];
  __shared__ std::uint32_t s_xq[2][kBn][9];
  __shared__ float2 s_wsc[2][kBm];
  __shared__ float s_xs[2][kBn];

  const std::uint32_t groups = cols / kGroup;
  const std::uint32_t total_sbs = cols / 32;
  const GgmlGroup grp = FindGgmlGroup(parts, blockIdx.x, groups, kUnit);
  const std::uint32_t n0 = (first_tile + blockIdx.y) * kBn;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t wave = tid / kLanes;
  const std::uint32_t lane = tid % kLanes;
  const std::uint32_t wm = wave / 2;
  const std::uint32_t wn = wave % 2;
  const std::uint32_t sub = lane % 16;
  const std::uint32_t half = lane / 16;

  const std::uint32_t lr = tid / 2;
  const std::uint32_t h16 = tid & 1U;

  // This thread's share of the next step, as loaded (GemmQ45KInt8Kernel).
  uint4 low_next = make_uint4(0, 0, 0, 0);
  uint4 high_next = make_uint4(0, 0, 0, 0);
  std::uint32_t scales_next = 0;  // two of 8 bits
  std::uint16_t d_next = 0;
  uint4 xq_next = make_uint4(0, 0, 0, 0);
  float xs_next = 0.0F;

  const auto fetch = [&](std::uint32_t step) {
    const std::uint32_t g = step >> 3U;
    const std::uint32_t sb32 = step & 7U;
    const std::uint32_t n = sb32 >> 2U;
    const std::uint32_t q = sb32 & 3U;
    const std::uint8_t* const g_base =
        grp.base + std::size_t{g} * grp.tall * kUnit;
    if (tid < grp.tall) {
      const std::uint8_t* const wb = g_base + std::size_t{tid} * kUnit;
      scales_next = Load16(wb + 192 + 2 * sb32);
      if (sb32 == 0)
        __builtin_memcpy(&d_next, wb + 208, 2);
    }
    if (lr < grp.tall) {
      const std::uint8_t* const wb = g_base + std::size_t{lr} * kUnit;
      __builtin_memcpy(&low_next, wb + 64 * n + (q & 1U) * 32 + h16 * 16, 16);
      if (q == 0)
        __builtin_memcpy(&high_next, wb + 128 + 32 * n + h16 * 16, 16);
    }
    const std::uint32_t row = n0 + lr;
    if (row < rows) {
      const std::size_t sb_idx = std::size_t{row} * total_sbs + step;
      xq_next =
          *reinterpret_cast<const uint4*>(xq.codes + sb_idx * 8 + h16 * 4);
      if (h16 == 0)
        xs_next = xq.scales[sb_idx];
    }
  };
  const auto commit = [&](std::uint32_t step) {
    const std::uint32_t st = step & 1U;
    const std::uint32_t q = step & 3U;
    if (tid < kBm) {
      const float d = Half(d_next);
      const auto low = static_cast<std::int8_t>(scales_next);
      const auto high = static_cast<std::int8_t>(scales_next >> 8U);
      s_wsc[st][tid] = make_float2(d * static_cast<float>(low),
                                   d * static_cast<float>(high));
    }
    if (h16 == 0)
      s_xs[st][lr] = xs_next;
    const std::uint32_t low_shift = q < 2 ? 0U : 4U;
    std::uint32_t* const w = &s_wq[st][lr][h16 * 4];
    w[0] = Q6Signed4(low_next.x, high_next.x, low_shift, 2 * q);
    w[1] = Q6Signed4(low_next.y, high_next.y, low_shift, 2 * q);
    w[2] = Q6Signed4(low_next.z, high_next.z, low_shift, 2 * q);
    w[3] = Q6Signed4(low_next.w, high_next.w, low_shift, 2 * q);
    std::uint32_t* const x = &s_xq[st][lr][h16 * 4];
    x[0] = xq_next.x;
    x[1] = xq_next.y;
    x[2] = xq_next.z;
    x[3] = xq_next.w;
  };

  float acc[2][4][8] = {};
  fetch(0);
  commit(0);
  if (total_sbs > 1)
    fetch(1);

  for (std::uint32_t step = 0; step < total_sbs; ++step) {
    __syncthreads();
    if (step + 1 < total_sbs)
      commit(step + 1);
    if (step + 2 < total_sbs)
      fetch(step + 2);
    __builtin_amdgcn_sched_barrier(0);

    const std::uint32_t st = step & 1U;
    const std::uint32_t* const wa0 = s_wq[st][wm * 32 + sub];
    const std::uint32_t* const wa1 = s_wq[st][wm * 32 + 16 + sub];
    const v4i a0_0{int(wa0[0]), int(wa0[1]), int(wa0[2]), int(wa0[3])};
    const v4i a0_1{int(wa0[4]), int(wa0[5]), int(wa0[6]), int(wa0[7])};
    const v4i a1_0{int(wa1[0]), int(wa1[1]), int(wa1[2]), int(wa1[3])};
    const v4i a1_1{int(wa1[4]), int(wa1[5]), int(wa1[6]), int(wa1[7])};
#pragma unroll
    for (std::uint32_t j = 0; j < 4; ++j) {
      if (kPartial && n0 + TokenTile<kPartial>(wn, j) >= rows)
        break;
      const std::uint32_t xr = TokenTile<kPartial>(wn, j) + sub;
      const std::uint32_t* const xb = s_xq[st][xr];
      const v4i b0{int(xb[0]), int(xb[1]), int(xb[2]), int(xb[3])};
      const v4i b1{int(xb[4]), int(xb[5]), int(xb[6]), int(xb[7])};
      v8i s0_0{0, 0, 0, 0, 0, 0, 0, 0};
      v8i s0_1{0, 0, 0, 0, 0, 0, 0, 0};
      v8i s1_0{0, 0, 0, 0, 0, 0, 0, 0};
      v8i s1_1{0, 0, 0, 0, 0, 0, 0, 0};
      s0_0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0_0, true, b0,
                                                        s0_0, false);
      s0_1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0_1, true, b1,
                                                        s0_1, false);
      s1_0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1_0, true, b0,
                                                        s1_0, false);
      s1_1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1_1, true, b1,
                                                        s1_1, false);
      const float xs = s_xs[st][xr];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float2 sc0 = s_wsc[st][wm * 32 + 2 * i + half];
        const float2 sc1 = s_wsc[st][wm * 32 + 16 + 2 * i + half];
        acc[0][j][i] =
            fmaf(static_cast<float>(s0_1[i]) * xs, sc0.y,
                 fmaf(static_cast<float>(s0_0[i]) * xs, sc0.x, acc[0][j][i]));
        acc[1][j][i] =
            fmaf(static_cast<float>(s1_1[i]) * xs, sc1.y,
                 fmaf(static_cast<float>(s1_0[i]) * xs, sc1.x, acc[1][j][i]));
      }
    }
  }

#pragma unroll
  for (std::uint32_t j = 0; j < 4; ++j) {
    const std::uint32_t n = n0 + TokenTile<kPartial>(wn, j) + sub;
    if (n < rows) {
#pragma unroll
      for (std::uint32_t mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (std::uint32_t i = 0; i < 8; ++i) {
          const std::uint32_t r = wm * 32 + mi * 16 + 2 * i + half;
          if (r < grp.tall)
            grp.y[std::size_t{n} * grp.m + grp.first_row + r] = acc[mi][j][i];
        }
      }
    }
  }
}

constexpr bool UsesQ8Int8(GgmlKind kind) {
  return kind == GgmlKind::kQ4_K || kind == GgmlKind::kQ5_K ||
         kind == GgmlKind::kIQ3_S || kind == GgmlKind::kQ6_K ||
         kind == GgmlKind::kQ4_KUniform;
}

/// Launches a narrow kernel for one tile of 16 rows or for two.
template<class Launch>
void LaunchTiles(std::uint32_t rows, const Launch& launch) {
  if (rows <= kMaxGemvRows)
    launch.template operator()<1>();
  else
    launch.template operator()<2>();
}

/// Launches the whole blocks of 128 rows, then the partial one.
template<class Launch>
void LaunchBlocks(std::uint32_t rows, const Launch& launch) {
  const std::uint32_t whole = rows / 128;
  if (whole != 0)
    launch.template operator()<false>(0, whole);
  if (rows % 128 != 0)
    launch.template operator()<true>(whole, 1);
}

template<GgmlKind K>
void RunParts(const GgmlParts& parts, std::uint32_t total_blocks,
              const float* x, Q8Activations xq, std::uint32_t cols,
              std::uint32_t rows, hipStream_t stream) {
  if constexpr (UsesQ8Int8(K)) {
    if constexpr (K == GgmlKind::kQ4_K || K == GgmlKind::kQ5_K ||
                  K == GgmlKind::kQ4_KUniform) {
      if (rows <= 2 * kMaxGemvRows) {
        LaunchTiles(rows, [&]<std::uint32_t kTiles>() {
          GemvQ45KInt8Kernel<K, kTiles>
              <<<total_blocks, kThreads, 0, stream>>>(parts, xq, cols, rows);
        });
      } else {
        LaunchBlocks(
            rows, [&]<bool kPartial>(std::uint32_t first, std::uint32_t count) {
              const dim3 grid(total_blocks, count);
              GemmQ45KInt8Kernel<K, kPartial>
                  <<<grid, kThreads, 0, stream>>>(parts, xq, cols, rows, first);
            });
      }
    } else if constexpr (K == GgmlKind::kIQ3_S) {
      if (rows <= 2 * kMaxGemvRows) {
        LaunchTiles(rows, [&]<std::uint32_t kTiles>() {
          GemvIQ3SInt8Kernel<kTiles>
              <<<total_blocks, kThreads, 0, stream>>>(parts, xq, cols, rows);
        });
      } else {
        LaunchBlocks(
            rows, [&]<bool kPartial>(std::uint32_t first, std::uint32_t count) {
              const dim3 grid(total_blocks, count);
              GemmIQ3SInt8Kernel<kPartial>
                  <<<grid, kThreads, 0, stream>>>(parts, xq, cols, rows, first);
            });
      }
    } else {
      if (rows <= 2 * kMaxGemvRows) {
        LaunchTiles(rows, [&]<std::uint32_t kTiles>() {
          GemvQ6KInt8Kernel<kTiles>
              <<<total_blocks, kThreads, 0, stream>>>(parts, xq, cols, rows);
        });
      } else {
        LaunchBlocks(
            rows, [&]<bool kPartial>(std::uint32_t first, std::uint32_t count) {
              const dim3 grid(total_blocks, count);
              GemmQ6KInt8Kernel<kPartial>
                  <<<grid, kThreads, 0, stream>>>(parts, xq, cols, rows, first);
            });
      }
    }
    CheckLaunch("ProjectGgml");
    return;
  }
  const std::size_t unit_bytes = GgmlRowBytes(K, kGroup);
  if (rows <= 2 * kMaxGemvRows) {
    LaunchTiles(rows, [&]<std::uint32_t kTiles>() {
      GemvWmmaKernel<K, kTiles><<<total_blocks, kThreads, 0, stream>>>(
          parts, unit_bytes, x, cols, rows);
    });
  } else {
    LaunchBlocks(rows,
                 [&]<bool kPartial>(std::uint32_t first, std::uint32_t count) {
                   const dim3 grid(total_blocks, count);
                   GemmKernel<K, kPartial><<<grid, kThreads, 0, stream>>>(
                       parts, unit_bytes, x, cols, rows, first);
                 });
  }
  CheckLaunch("ProjectGgml");
}

/// One block per token; `table` is in file (row-major) order.
template<GgmlKind K>
__global__ void __launch_bounds__(kThreads)
    EmbedKernel(const std::uint8_t* __restrict__ table, std::size_t row_bytes,
                std::size_t unit_bytes, const std::int32_t* __restrict__ tokens,
                float* x, std::uint32_t cols, float eps, bool normalize) {
  __shared__ float scratch[kWaves];
  const std::uint8_t* const row =
      table + static_cast<std::size_t>(tokens[blockIdx.x]) * row_bytes;
  float* const out = x + std::size_t{blockIdx.x} * cols;
  float squares = 0.0F;
  for (std::uint32_t at = threadIdx.x * 8; at < cols; at += kThreads * 8) {
    float values[8];
    Decode8Block<K>(row + (at / kGroup) * unit_bytes, at % kGroup, values);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      out[at + i] = values[i];
      squares = fmaf(values[i], values[i], squares);
    }
  }
  const float scale =
      normalize ? 1.0F / sqrtf(BlockSum(squares, scratch) / cols + eps) : 1.0F;
  if (!normalize)
    return;
  for (std::uint32_t at = threadIdx.x * 8; at < cols; at += kThreads * 8) {
#pragma unroll
    for (int i = 0; i < 8; ++i)
      out[at + i] *= scale;
  }
}

template<GgmlKind K>
void Embed(const DeviceGgml& t, const std::int32_t* tokens, float* x,
           std::uint32_t rows, float eps, hipStream_t stream, bool normalize) {
  EmbedKernel<K><<<rows, kThreads, 0, stream>>>(t.data, GgmlRowBytes(K, t.cols),
                                                GgmlRowBytes(K, kGroup), tokens,
                                                x, t.cols, eps, normalize);
  CheckLaunch("EmbedGgml");
}

}  // namespace

void GroupSplitRows(const std::uint8_t* from, std::uint8_t* to_payload,
                    std::uint8_t* to_header, std::size_t rows,
                    std::size_t units, std::size_t unit_bytes,
                    std::size_t hdr_bytes) {
  const std::size_t payload_bytes = unit_bytes - hdr_bytes;
  for (std::size_t first = 0; first < rows; first += kRowGroup) {
    const std::size_t tall = std::min<std::size_t>(kRowGroup, rows - first);
    for (std::size_t unit = 0; unit < units; ++unit) {
      for (std::size_t row = 0; row < tall; ++row) {
        const std::uint8_t* src =
            from + ((first + row) * units + unit) * unit_bytes;
        std::memcpy(to_header, src, hdr_bytes);
        std::memcpy(to_payload, src + hdr_bytes, payload_bytes);
        to_header += hdr_bytes;
        to_payload += payload_bytes;
      }
    }
  }
}

namespace {
/// The 6-bit scales and minimums of a Q4_K header's 8 sub-blocks are bit fields
/// of these three words: low 6 bits of the first four, then the other four's
/// low 4 bits, with their high 2 bits on top of the first four's bytes.
struct Q4KHeader {
  std::uint16_t d, dmin;
  std::uint32_t scales, mins, rest;
  [[nodiscard]] std::uint32_t Scale() const { return scales & 63U; }
  [[nodiscard]] std::uint32_t Min() const { return mins & 63U; }
  [[nodiscard]] bool Uniform() const {
    constexpr std::uint32_t kEach = 0x01010101U;
    const std::uint32_t s = Scale();
    const std::uint32_t m = Min();
    return scales == (s | (s >> 4U) << 6U) * kEach &&
           mins == (m | (m >> 4U) << 6U) * kEach &&
           rest == ((s & 15U) | (m & 15U) << 4U) * kEach;
  }
};
static_assert(sizeof(Q4KHeader) == 16);
Q4KHeader ReadQ4KHeader(const std::uint8_t* block) {
  Q4KHeader header;
  std::memcpy(&header, block, sizeof(header));
  return header;
}
}  // namespace

bool UniformQ4K(const std::uint8_t* blocks, std::size_t rows,
                std::size_t units) {
  for (std::size_t i = 0; i < rows * units; ++i) {
    if (!ReadQ4KHeader(blocks + i * GgmlUnitBytes(GgmlKind::kQ4_K)).Uniform())
      return false;
  }
  return true;
}

void GroupUniformRows(const std::uint8_t* from, std::uint8_t* to_payload,
                      float* to_scale_min, std::size_t rows,
                      std::size_t units) {
  constexpr std::size_t kUnit = GgmlUnitBytes(GgmlKind::kQ4_K);
  constexpr std::size_t kPayload = kUnit - sizeof(Q4KHeader);
  for (std::size_t first = 0; first < rows; first += kRowGroup) {
    const std::size_t tall = std::min<std::size_t>(kRowGroup, rows - first);
    for (std::size_t unit = 0; unit < units; ++unit) {
      for (std::size_t row = first; row < first + tall; ++row) {
        const std::uint8_t* const block = from + (row * units + unit) * kUnit;
        const Q4KHeader h = ReadQ4KHeader(block);
        *to_scale_min++ = static_cast<float>(std::bit_cast<_Float16>(h.d)) *
                          static_cast<float>(h.Scale());
        *to_scale_min++ = -static_cast<float>(std::bit_cast<_Float16>(h.dmin)) *
                          static_cast<float>(h.Min());
        std::memcpy(to_payload, block + sizeof(Q4KHeader), kPayload);
        to_payload += kPayload;
      }
    }
  }
}

bool ReadsQ8(GgmlKind kind) {
  return UsesQ8Int8(kind);
}

std::size_t GgmlRowBytes(GgmlKind kind, std::uint32_t cols) {
  switch (kind) {
    case GgmlKind::kF32:
      return std::size_t{cols} * 4;
    case GgmlKind::kF16:
    case GgmlKind::kBF16:
      return std::size_t{cols} * 2;
    case GgmlKind::kQ4_0:
    case GgmlKind::kIQ4_NL:
      return std::size_t{cols} / 32 * 18;
    case GgmlKind::kQ8_0:
      return std::size_t{cols} / 32 * 34;
    case GgmlKind::kIQ3_S:
      return std::size_t{cols} / 256 * 110;
    case GgmlKind::kQ4_K:
    case GgmlKind::kQ4_KUniform:
      return std::size_t{cols} / 256 * 144;
    case GgmlKind::kQ5_K:
      return std::size_t{cols} / 256 * 176;
    case GgmlKind::kQ6_K:
      return std::size_t{cols} / 256 * 210;
    case GgmlKind::kIQ4_XS:
      return std::size_t{cols} / 256 * 136;
  }
  return 0;
}

#define MUSE_GGML_DISPATCH(CALL, ...)       \
  switch (CALL##_kind) {                    \
    case GgmlKind::kF32:                    \
      CALL<GgmlKind::kF32>(__VA_ARGS__);    \
      return;                               \
    case GgmlKind::kF16:                    \
      CALL<GgmlKind::kF16>(__VA_ARGS__);    \
      return;                               \
    case GgmlKind::kBF16:                   \
      CALL<GgmlKind::kBF16>(__VA_ARGS__);   \
      return;                               \
    case GgmlKind::kQ4_0:                   \
      CALL<GgmlKind::kQ4_0>(__VA_ARGS__);   \
      return;                               \
    case GgmlKind::kQ8_0:                   \
      CALL<GgmlKind::kQ8_0>(__VA_ARGS__);   \
      return;                               \
    case GgmlKind::kIQ4_NL:                 \
      CALL<GgmlKind::kIQ4_NL>(__VA_ARGS__); \
      return;                               \
    case GgmlKind::kIQ3_S:                  \
      EnsureIq3sGrid();                     \
      CALL<GgmlKind::kIQ3_S>(__VA_ARGS__);  \
      return;                               \
    case GgmlKind::kQ4_K:                   \
      CALL<GgmlKind::kQ4_K>(__VA_ARGS__);   \
      return;                               \
    case GgmlKind::kQ5_K:                   \
      CALL<GgmlKind::kQ5_K>(__VA_ARGS__);   \
      return;                               \
    case GgmlKind::kQ6_K:                   \
      CALL<GgmlKind::kQ6_K>(__VA_ARGS__);   \
      return;                               \
    case GgmlKind::kIQ4_XS:                 \
      CALL<GgmlKind::kIQ4_XS>(__VA_ARGS__); \
      return;                               \
    case GgmlKind::kQ4_KUniform:            \
      break;                                \
  }                                         \
  throw std::invalid_argument("muse_glimmer: unsupported GGML type")

void DispatchParts(GgmlKind RunParts_kind, const GgmlParts& parts,
                   std::uint32_t total_blocks, const float* x, Q8Activations xq,
                   std::uint32_t cols, std::uint32_t rows, hipStream_t stream) {
  if (RunParts_kind == GgmlKind::kQ4_KUniform) {  // not one of a file's
    RunParts<GgmlKind::kQ4_KUniform>(parts, total_blocks, x, xq, cols, rows,
                                     stream);
    return;
  }
  MUSE_GGML_DISPATCH(RunParts, parts, total_blocks, x, xq, cols, rows, stream);
}

void ProjectGgml(std::span<const GgmlProjection> projections, const float* x,
                 std::uint32_t rows, hipStream_t stream,
                 const Q8Activations* prequantized) {
  if (projections.empty() || projections.size() > kMaxProjections || rows == 0)
    throw std::invalid_argument("muse_glimmer: unsupported GGML projection");
  const std::uint32_t cols = projections[0].w.cols;
  if (cols % kGroup != 0)
    throw std::invalid_argument("muse_glimmer: unsupported GGML projection");
  bool any_q8 = false;
  for (const auto& p : projections) {
    if (p.w.cols != cols)
      throw std::invalid_argument("muse_glimmer: mismatched projection width");
    any_q8 = any_q8 || UsesQ8Int8(p.w.kind);
  }
  // Two passes of the narrow kernels beat one of the prefill kernels, which
  // read the weights less evenly.
  constexpr std::uint32_t kNarrow = 2 * kMaxGemvRows;
  if (rows > kNarrow && rows <= 2 * kNarrow) {
    std::array<GgmlProjection, kMaxProjections> rest{};
    for (std::size_t i = 0; i < projections.size(); ++i)
      rest[i] = {
          .w = projections[i].w,
          .y = projections[i].y + std::size_t{kNarrow} * projections[i].w.rows};
    Q8Activations after{};
    if (prequantized != nullptr && prequantized->codes != nullptr)
      after = {.codes = prequantized->codes + kNarrow * (cols / 4),
               .scales = prequantized->scales + kNarrow * (cols / 32),
               .sums = prequantized->sums + kNarrow * (cols / 32)};
    ProjectGgml(projections, x, kNarrow, stream, prequantized);
    ProjectGgml(std::span(rest).first(projections.size()),
                x + std::size_t{kNarrow} * cols, rows - kNarrow, stream,
                &after);
    return;
  }
  Q8Scratch* scratch = nullptr;
  Q8Activations xq{};
  if (any_q8) {
    if (prequantized != nullptr && prequantized->codes != nullptr) {
      xq = *prequantized;
      scratch = &GetQ8Scratch(stream, 1, kGroup);
    } else {
      scratch = &GetQ8Scratch(stream, rows, cols);
      xq = scratch->view;
      QuantizeQ8_1Kernel<<<rows*(cols / kGroup), kThreads, 0, stream>>>(x, xq,
                                                                        cols);
      CheckLaunch("QuantizeQ8_1");
    }
  }
  // Collect distinct-kind groups; when there are 2+ groups (e.g. UD-IQ4_XS
  // q/k/v + attn_gate) during small-batch decode, run the second group
  // concurrently on aux_stream to avoid 40-CU wave-tail bubbles.
  struct GroupLaunch {
    GgmlKind kind;
    GgmlParts parts;
    std::uint32_t total_blocks;
  };
  GroupLaunch launches[kMaxProjections];
  std::uint32_t launch_count = 0;
  bool done[kMaxProjections] = {};
  for (std::size_t i = 0; i < projections.size(); ++i) {
    if (done[i])
      continue;
    const GgmlKind kind = projections[i].w.kind;
    GgmlParts parts{};
    std::uint32_t total_blocks = 0;
    for (std::size_t j = i; j < projections.size(); ++j) {
      if (done[j] || projections[j].w.kind != kind)
        continue;
      done[j] = true;
      parts.at[parts.count++] = {.data = projections[j].w.data,
                                 .meta = projections[j].w.meta,
                                 .y = projections[j].y,
                                 .rows = projections[j].w.rows};
      total_blocks += (projections[j].w.rows + kRowGroup - 1) / kRowGroup;
    }
    launches[launch_count++] = {kind, parts, total_blocks};
  }
  const bool overlap =
      launch_count > 1 && rows <= 2 * kMaxGemvRows && scratch != nullptr;
  if (overlap) {
    (void)hipEventRecord(scratch->ready_event, stream);
    (void)hipStreamWaitEvent(scratch->aux_stream, scratch->ready_event, 0);
  }
  for (std::uint32_t l = 0; l < launch_count; ++l) {
    hipStream_t target =
        (overlap && (l & 1U) == 1U) ? scratch->aux_stream : stream;
    DispatchParts(launches[l].kind, launches[l].parts, launches[l].total_blocks,
                  x, xq, cols, rows, target);
  }
  if (overlap) {
    (void)hipEventRecord(scratch->done_event, scratch->aux_stream);
    (void)hipStreamWaitEvent(stream, scratch->done_event, 0);
  }
}

void EmbedGgml(const DeviceGgml& table, const std::int32_t* tokens, float* x,
               std::uint32_t rows, float eps, hipStream_t stream,
               bool normalize) {
  if (table.cols > kMaxNormColumns || table.cols % kGroup != 0)
    throw std::invalid_argument("EmbedGgml: row too wide");
  const GgmlKind Embed_kind = table.kind;
  MUSE_GGML_DISPATCH(Embed, table, tokens, x, rows, eps, stream, normalize);
}

}  // namespace gufo::models::muse_glimmer::rocm
