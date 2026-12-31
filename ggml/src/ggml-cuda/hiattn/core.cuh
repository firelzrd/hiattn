// The model- and engine-independent part of indexed attention: the summaries and boxes of the index, the choice of
// the rows a query reads, and attention over them. No ggml here: an engine passes its KV cache as ha_rows.
#pragma once

#if defined(GGML_USE_HIP)
#include "../vendors/hip.h"
#define HA_FULL 0xffffffffffffffffull   // HIP's lane masks have 64 bits (a wave of 32 lanes uses the low half)
// names the ggml HIP header does not map
#define cudaEventCreate hipEventCreate
#define cudaEventElapsedTime hipEventElapsedTime
#define cudaMemcpyDefault hipMemcpyDefault
#define cudaStreamCaptureStatus hipStreamCaptureStatus
#define cudaStreamCaptureStatusNone hipStreamCaptureStatusNone
#define cudaStreamIsCapturing hipStreamIsCapturing
#else
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define HA_FULL 0xffffffffu
#endif
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <tuple>

#define HA_CHECK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "hiattn: %s: %s\n", #x, cudaGetErrorString(e_)); abort(); } } while (0)

#define HA_QLIM 8               // most query heads per key head (the columns of an mma tile)
#define HA_MAXL 8
#define HA_BLOCK 256
#define HA_WIDE 1024           // for the kernels that have only one block per head or query head
#define HA_CHUNK 128
#define HA_CLUSTER 8
#define HA_FANOUT 8
#define HA_SWAP(v, step) __shfl_xor_sync(__activemask(), v, step)

static const float HA_OUT = -1.0e30f;

// how a cell is stored: f16; q8_0 (blocks of 32: a half scale, then 32 int8); the same with 4 bits; and in two planes (see
// planes.cuh) with a scale per 32 dimensions of a row, or with a range per dimension of the item
enum { HA_FMT_F16 = 0, HA_FMT_Q8 = 1, HA_FMT_Q4 = 2, HA_FMT_ROWS = 3, HA_FMT_DIMS = 4, HA_FMT_FOLD = 5 };

// a row of keys or of values: cells of the KV cache, then summaries in a buffer [H, total, d] of our own
// an additive bias from the engine, per query head and row (optional, table nullptr): table[qh * head_stride + i], with i =
// idx[cell] for a cell of the cache and i = far for a summary
struct ha_ebias {
    const float * table = nullptr;
    long long head_stride = 0;
    const int * idx = nullptr;
    int far = 0;
};

// in the map of the upper planes: the item is gone, only the summary of its chunk is left (see tiers.cuh)
#define HA_PRUNED (-2)

struct ha_rows {
    const char * kv;            // cell c of head h is at kv + c * cell_stride + h * head_stride
    size_t       cell_stride, head_stride;
    const half * sum;
    long long    total, capacity;   // rows >= capacity are summary row - capacity
    bool         q8;            // cells in q8_0 (blocks of 32: a half scale, then 32 int8), else f16
    int          rot;           // keys and queries rotated by an orthonormal Walsh-Hadamard of this size (0: none)
    // copies in VRAM, see pool.cuh: item i of head h is in slot map[h * items + i] of the pool, -1: not there
    const char * pool = nullptr;
    const int *  map = nullptr;
    int          items = 0, item = 1, row_bytes = 0, item_bytes = 0, pool_fmt = 0;   // item: cells per item
    // closed chunks in two planes, see planes.cuh: slots of the items as above; low == nullptr: the upper plane alone
    const int *  up = nullptr, * low = nullptr;
    const char * up_data = nullptr, * low_data = nullptr;
    int          up_bytes = 0, low_bytes = 0, plane_fmt = 0;
    // HIATTN_KPLANES: the cells before `folded`, whole chunks of q8_0 keys, are in bit planes, in their place in the cache; the
    // scan reads their top kbits planes
    long long    folded = 0;
    int          kbits = 0;
};

// where a cell is. p: its row (of the upper plane), nullptr: none, read as zeros; low: of the lower plane, nullptr: gone;
// dims: the ranges of HA_FMT_DIMS
struct ha_at {
    const char * p = nullptr, * low = nullptr;
    const half * dims = nullptr;
    int fmt = 0;
};

// 8 values of q8_0 with the scale d, as halfs
__device__ __forceinline__ uint4 ha_q8_halfs(uint32_t lo, uint32_t hi, half2 d) {
    // int8 -> half: the byte with its sign bit flipped is the low byte of 1024 + 128 + x
    uint4 o;
    uint32_t * w = (uint32_t *) &o;
    const uint32_t src[2] = {lo ^ 0x80808080u, hi ^ 0x80808080u};
    for (int e = 0; e < 4; e++) {
        const uint32_t r = __byte_perm(src[e / 2], 0x64646464u, e & 1 ? 0x4342 : 0x4140);
        const half2 h = __hmul2(__hsub2(*(const half2 *) &r, __float2half2_rn(1152.0f)), d);
        w[e] = *(const uint32_t *) &h;
    }
    return o;
}

// dimensions j..j+7 (j a multiple of 8) of a row at p, as 8 halfs; fmt 0: f16, 1: q8_0, 2: blocks of 32: half the step as a
// half, then 32 levels of 4 bits
__device__ __forceinline__ uint4 ha_row8(const char * p, int j, int fmt) {
    if (fmt == 0) return *(const uint4 *)(p + 2 * j);
    if (fmt == 2) {
        const char * b = p + (j / 32) * 18;
        const half2 d = __half2half2(*(const half *) b);
        const unsigned short * x = (const unsigned short *)(b + 2 + (j % 32) / 2);
        const uint32_t v = x[0] | ((uint32_t) x[1] << 16);
        // level n is (2 n - 15) half steps: 2 n is the low byte of 1024 + 2 n
        const uint32_t even = (v & 0x0f0f0f0fu) << 1, odd = ((v >> 4) & 0x0f0f0f0fu) << 1;
        uint4 o;
        uint32_t * w = (uint32_t *) &o;
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const uint32_t r = ((even >> (8 * e)) & 0xffu) | (((odd >> (8 * e)) & 0xffu) << 16) | 0x64006400u;
            const half2 h = __hmul2(__hsub2(*(const half2 *) &r, __float2half2_rn(1039.0f)), d);
            w[e] = *(const uint32_t *) &h;
        }
        return o;
    }
    const char * b = p + (j / 32) * 34;
    const half2 d = __half2half2(*(const half *) b);
    const unsigned short * x = (const unsigned short *)(b + 2 + j % 32);     // 2-byte aligned only
    const uint32_t lo = x[0] | ((uint32_t) x[1] << 16), hi = x[2] | ((uint32_t) x[3] << 16);
    return ha_q8_halfs(lo, hi, d);
}

// A folded chunk: the 128 rows of a head, 136 bytes each in q8_0, are 16 plane items of 8 rows in the same bytes: first the
// scales of all items (half [16][8 rows][4 blocks of 32]), then plane 0 of all items, the signs ([16][8 rows][128 bits]),
// then planes 1 to 7, the bits of the magnitudes from the top. So the top b planes of a chunk are one run of bytes. A chunk
// of all heads is one run in the cache
#define HA_VP_BYTES (64 + 8 * 128)                  // of a plane item, as of 8 rows in q8_0
#define HA_FOLD_ITEMS (HA_CHUNK / HA_CLUSTER)
#define HA_FOLD_BYTES (HA_FOLD_ITEMS * HA_VP_BYTES) // of a chunk of one head
// Where the parts of plane item i of a head are, the head's items at `head`. g items are kept together (1: one item after
// the other). Row r has its scales at sc + 8 r and plane k at pl + k * ps + 16 r
struct ha_vpa { char * sc, * pl; int ps; };
static __device__ __forceinline__ ha_vpa ha_vpa_of(char * head, long long i, int g) {
    char * group = head + (i - i % g) * HA_VP_BYTES;
    const int at = (int)(i % g);
    return {group + at * 64, group + g * 64 + at * 128, g * 128};
}
// the item of a row of a folded chunk
static __device__ __forceinline__ ha_vpa ha_folded_item(const ha_rows & R, int h, long long row) {
    char * chunk = (char *) R.kv + (row / HA_CHUNK) * (HA_CHUNK * R.cell_stride) + h * (HA_CHUNK * R.head_stride);
    return ha_vpa_of(chunk, (int)(row % HA_CHUNK) / HA_CLUSTER, HA_FOLD_ITEMS);
}
// 8 planes of 8 dimensions (byte k: plane k) to 8 numbers: byte e has the sign in bit 7 and the magnitude below
__device__ __forceinline__ void ha_bits8(uint32_t & lo, uint32_t & hi) {
    uint32_t a = __byte_perm(hi, 0, 0x0123), b = __byte_perm(lo, 0, 0x0123), t;   // plane 7 first
    t = (a ^ (a >> 7)) & 0x00aa00aau;  a ^= t ^ (t << 7);
    t = (b ^ (b >> 7)) & 0x00aa00aau;  b ^= t ^ (t << 7);
    t = (a ^ (a >> 14)) & 0x0000ccccu; a ^= t ^ (t << 14);
    t = (b ^ (b >> 14)) & 0x0000ccccu; b ^= t ^ (t << 14);
    lo = (a & 0x0f0f0f0fu) | ((b & 0x0f0f0f0fu) << 4);
    hi = ((a >> 4) & 0x0f0f0f0fu) | (b & 0xf0f0f0f0u);
}
// numbers of ha_bits8 times the scale d, as halfs: what ha_q8_halfs makes of the q8_0 bytes
__device__ __forceinline__ uint4 ha_sm_halfs(uint32_t lo, uint32_t hi, half2 d) {
    uint4 o;
    uint32_t * w = (uint32_t *) &o;
    const uint32_t src[2] = {lo, hi};
#pragma unroll
    for (int e = 0; e < 4; e++) {
        const uint32_t x = src[e / 2], m = __byte_perm(x & 0x7f7f7f7fu, 0x64646464u, e & 1 ? 0x4342 : 0x4140);
        const uint32_t g = __byte_perm(x & 0x80808080u, 0, e & 1 ? 0x3424 : 0x1404);   // the signs, in the upper bytes
        const half2 h = __hmul2(__hsub2(*(const half2 *) &m, __float2half2_rn(1024.0f)), d);
        w[e] = *(const uint32_t *) &h ^ g;
    }
    return o;
}
// Row r of a plane item by 16 lanes (l = lane & 15), all lanes of the warp at once. Lane l reads plane l & 7 of 64 dimensions;
// then the lanes swap bytes, and lane l has all planes of the dimensions 8 l .. 8 l + 7
struct ha_early_pl { uint32_t lo, hi; half d; };
__device__ __forceinline__ ha_early_pl ha_plane8_early(const ha_vpa & a, int r, int l) {
    const uint2 x = *(const uint2 *)(a.pl + (l & 7) * a.ps + r * 16 + (l & 8));
    return {x.x, x.y, ((const half *) a.sc)[r * 4 + l / 4]};
}
__device__ __forceinline__ uint4 ha_plane8_late(const ha_early_pl & e, int l) {
    const uint32_t E = 0x00ff00ffu;
    uint32_t w0 = e.lo, w1 = e.hi, r;
    r = __shfl_xor_sync(HA_FULL, l & 4 ? w0 : w1, 4);
    if (l & 4) w0 = r; else w1 = r;
    r = __shfl_xor_sync(HA_FULL, l & 2 ? (w0 & 0xffffu) | (w1 << 16) : (w0 >> 16) | (w1 & 0xffff0000u), 2);
    if (l & 2) { w0 = (r & 0xffffu) | (w0 & 0xffff0000u); w1 = (r >> 16) | (w1 & 0xffff0000u); }
    else       { w0 = (w0 & 0xffffu) | (r << 16); w1 = (w1 & 0xffffu) | (r & 0xffff0000u); }
    r = __shfl_xor_sync(HA_FULL, l & 1 ? (w0 & E) | ((w1 & E) << 8) : ((w0 >> 8) & E) | (w1 & ~E), 1);
    if (l & 1) { w0 = (r & E) | (w0 & ~E); w1 = ((r >> 8) & E) | (w1 & ~E); }
    else       { w0 = (w0 & E) | ((r & E) << 8); w1 = (w1 & E) | (r & ~E); }
    ha_bits8(w0, w1);
    return ha_sm_halfs(w0, w1, __half2half2(e.d));
}

// the same for any cell
__device__ __forceinline__ uint4 ha_row8(const ha_at & c, int j) {
#if defined(GGML_USE_HIP)
    if (c.fmt == HA_FMT_FOLD) {
        uint32_t w[2] = {0, 0};
#pragma unroll
        for (int k = 0; k < 8; k++) w[k / 4] |= (uint32_t) ((const unsigned char *) c.p)[k * HA_FOLD_ITEMS * 128 + j / 8] << (8 * (k % 4));
        ha_bits8(w[0], w[1]);
        return ha_sm_halfs(w[0], w[1], __half2half2(c.dims[j / 32]));
    }
#endif
    if (c.fmt < HA_FMT_ROWS) return ha_row8(c.p, j, c.fmt);
    const bool dims = c.fmt == HA_FMT_DIMS;
    const char * u = dims ? c.p + j / 2 : c.p + (j / 32) * 18 + 2 + (j % 32) / 2;
    const uint32_t hi = ((const unsigned short *) u)[0] | ((uint32_t)((const unsigned short *) u)[1] << 16);
    uint32_t even, odd;                                             // a byte for each of the dimensions j + 0, 2, 4, 6 and 1, 3, 5, 7
    if (c.low) {
        const uint32_t lo = *(const uint32_t *)(c.low + j / 2);
        even = ((hi & 0x0f0f0f0fu) << 4) | (lo & 0x0f0f0f0fu);
        odd = (hi & 0xf0f0f0f0u) | ((lo >> 4) & 0x0f0f0f0fu);
    } else {
        even = (hi & 0x0f0f0f0fu) << 1;                             // in units of 8 levels
        odd = ((hi >> 4) & 0x0f0f0f0fu) << 1;
    }
    half2 scale = __half2half2(__float2half(0.0f));
    if (!dims) scale = __half2half2(*(const half *)(c.p + (j / 32) * 18));
    uint4 o;
    uint32_t * w = (uint32_t *) &o;
#pragma unroll
    for (int e = 0; e < 4; e++) {
        // a byte is the low byte of 1024 + itself
        const uint32_t v = ((even >> (8 * e)) & 0xffu) | (((odd >> (8 * e)) & 0xffu) << 16) | 0x64006400u;
        const half2 x = *(const half2 *) &v;
        half2 y;
        if (dims) {
            const half2 least = ((const half2 *)(c.dims + j))[e], step = ((const half2 *)(c.dims + 128 + j))[e];
            // without the lower bits: the middle of the 16 levels, 7.5 = 8 * 0.9375
            y = c.low ? __hfma2(__hsub2(x, __float2half2_rn(1024.0f)), step, least)
                      : __hfma2(__hadd2(__hsub2(x, __float2half2_rn(1024.0f)), __float2half2_rn(0.9375f)), __hmul2(step, __float2half2_rn(8.0f)), least);
        } else {
            // the same middle: 16 n + 7.5 - 128 = 8 (2 n - 15) - 0.5
            y = c.low ? __hmul2(__hsub2(x, __float2half2_rn(1152.0f)), scale)
                      : __hmul2(__hsub2(__hmul2(__hsub2(x, __float2half2_rn(1039.0f)), __float2half2_rn(8.0f)), __float2half2_rn(0.5f)), scale);
        }
        w[e] = *(const uint32_t *) &y;
    }
    return o;
}

// where cell `row` of head h is
__device__ __forceinline__ ha_at ha_cell(const ha_rows & R, int h, long long row) {
    ha_at c;
#if defined(GGML_USE_HIP)                           // only there are chunks folded (ggml_cuda_hiattn_prepare)
    if (row < R.folded) {
        const ha_vpa a = ha_folded_item(R, h, row);
        const int r = (int)(row % HA_CLUSTER);
        c.fmt = HA_FMT_FOLD;
        c.p = a.pl + r * 16;
        c.dims = (const half *)(a.sc + r * 8);
        return c;
    }
#endif
    if (R.up) {
        const int at = h * R.items + (int)(row / R.item), slot = R.up[at], r = (int)(row % R.item);
        if (slot >= 0) {
            const char * item = R.up_data + (size_t) slot * R.up_bytes;
            c.fmt = R.plane_fmt;
            c.dims = (const half *) item;
            c.p = c.fmt == HA_FMT_DIMS ? item + 512 + r * 64 : item + r * 72;
            const int lower = R.low ? R.low[at] : -1;
            if (lower >= 0) c.low = R.low_data + (size_t) lower * R.low_bytes + r * 64;
            return c;
        }
    }
    if (R.map) {
        const int slot = R.map[h * R.items + row / R.item];
        if (slot >= 0) {
            c.fmt = R.pool_fmt;
            c.p = R.pool + (size_t) slot * R.item_bytes + (row % R.item) * R.row_bytes;
            return c;
        }
    }
    c.fmt = R.q8;
    c.p = R.kv + row * R.cell_stride + h * R.head_stride;
    return c;
}

// row of head h: a cell or a summary
__device__ __forceinline__ uint4 ha_get8(const ha_rows & R, int h, long long row, int j) {
    if (row >= R.capacity) return *(const uint4 *)(R.sum + (h * R.total + row - R.capacity) * 128 + j);
    return ha_row8(ha_cell(R, h, row), j);
}

// the cells are all in the cache itself, no pool and no planes. The kernel for that case (PLAIN) is apart: with the other ways
// to read a row in it, its code is several times as long
__host__ __device__ __forceinline__ bool ha_plain(const ha_rows & R) { return !R.up && !R.map; }
// ha_get8 in two steps, for a cache in one place (ha_plain): the reads of several rows, then the numbers. Row by row, the
// conversion of a row waits for it before the next one is asked for. The same reads in either format, no branch
struct ha_early { uint32_t a[3], b[2]; int shift; bool q8; };
__device__ __forceinline__ ha_early ha_get8_early(const ha_rows & R, int h, long long row, int j) {
    const bool cell = row < R.capacity, q8 = cell && R.q8;
    const char * p = cell ? R.kv + row * R.cell_stride + h * R.head_stride : (const char *)(R.sum + (h * R.total + row - R.capacity) * 128);
    const char * block = p + (j / 32) * 34;
    const char * a = q8 ? block + 2 + j % 32 : p + 2 * j, * b = q8 ? block : p + 2 * j + 8;    // the bytes and the scale
    // blocks are at even addresses only: whole words around the bytes, shifted later
    const int oa = (int)((size_t) a & 2), ob = (int)((size_t) b & 2);
    const uint32_t * wa = (const uint32_t *)(a - oa), * wb = (const uint32_t *)(b - ob);
    ha_early e;
    e.a[0] = wa[0]; e.a[1] = wa[1]; e.a[2] = wa[oa ? 2 : 1];
    e.b[0] = wb[0]; e.b[1] = wb[q8 ? 0 : 1];
    e.shift = 8 * oa | (8 * ob) << 8;
    e.q8 = q8;
    return e;
}
__device__ __forceinline__ uint4 ha_get8_late(const ha_early & e) {
    const int sa = e.shift & 0xff;
    const uint32_t lo = __funnelshift_r(e.a[0], e.a[1], sa), hi = __funnelshift_r(e.a[1], e.a[2], sa), d = e.b[0] >> (e.shift >> 8);
    if (!e.q8) return make_uint4(lo, hi, e.b[0], e.b[1]);
    return ha_q8_halfs(lo, hi, __half2half2(*(const half *) &d));
}

__device__ __forceinline__ void ha_load8(const ha_rows & R, int h, long long row, int j, float * v) {
    const uint4 w = ha_get8(R, h, row, j);
    const half * x = (const half *) &w;
#pragma unroll
    for (int e = 0; e < 8; e++) v[e] = __half2float(x[e]);
}

// ---------------------------------------------------------------- the index
// means of the clusters of chunks [from, from + n) and mean and box of the chunks: one thread per (chunk, head, 8 dims)
// cluster c of chunk ch, head h, dimensions j..j+7: its mean; with the other 15 clusters of the chunk (lanes c of one
// half warp, all active) the chunk's mean and box
static __device__ void ha_cluster_one(const ha_rows & K, const ha_rows & V, half * sk, half * sv, float * lo, float * hi, long long total,
                               long long level0, long long cap0, int ch, int h, int j, int c, bool spread) {
    float ck[8] = {0}, cv[8] = {0}, sq[8] = {0}, mn[8], mx[8], v[8];
#pragma unroll
    for (int e = 0; e < 8; e++) { mn[e] = 1e30f; mx[e] = -1e30f; }
    for (int t = 0; t < HA_CLUSTER; t++) {
        const long long row = (long long)(ch * HA_CHUNK + c * HA_CLUSTER + t);
        ha_load8(K, h, row, j, v);
#pragma unroll
        for (int e = 0; e < 8; e++) { ck[e] += v[e]; sq[e] += v[e] * v[e]; mn[e] = fminf(mn[e], v[e]); mx[e] = fmaxf(mx[e], v[e]); }
        ha_load8(V, h, row, j, v);
#pragma unroll
        for (int e = 0; e < 8; e++) cv[e] += v[e];
    }
    const long long at = (h * total + (long long) ch * (HA_CHUNK / HA_CLUSTER) + c) * 128 + j;
    for (int e = 0; level0 > 0 && e < 8; e++) {     // level0 == 0: no summaries of clusters are kept
        sk[at + e] = __float2half(ck[e] / HA_CLUSTER);
        sv[at + e] = __float2half(cv[e] / HA_CLUSTER);
    }
    for (int step = 1; step < HA_CHUNK / HA_CLUSTER; step <<= 1)
#pragma unroll
        for (int e = 0; e < 8; e++) {
            ck[e] += __shfl_xor_sync(HA_FULL, ck[e], step);
            cv[e] += __shfl_xor_sync(HA_FULL, cv[e], step);
            sq[e] += __shfl_xor_sync(HA_FULL, sq[e], step);
            mn[e] = fminf(mn[e], __shfl_xor_sync(HA_FULL, mn[e], step));
            mx[e] = fmaxf(mx[e], __shfl_xor_sync(HA_FULL, mx[e], step));
        }
    if (c == 0) {
        const long long node = (h * total + level0 + ch) * 128 + j, box = (h * cap0 + ch) * 128 + j;
#pragma unroll
        for (int e = 0; e < 8; e++) {
            sk[node + e] = __float2half(ck[e] / HA_CHUNK);
            sv[node + e] = __float2half(cv[e] / HA_CHUNK);
            if (!K.rot && lo) {
                const float mean = ck[e] / HA_CHUNK;
                lo[box + e] = spread ? mean : mn[e];
                hi[box + e] = spread ? fmaxf(sq[e] / HA_CHUNK - mean * mean, 0.0f) : mx[e];
            }
        }
    }
}

// `subs` rows per chunk (8, 16 or 32), the means of as many runs of its keys, in q8_0: the ranking of the chunks scores them
// as it scores the keys of a cluster. One warp per 32 dimensions b of row r
#define HA_SUB_MAX 32
static __device__ void ha_sub_one(const ha_rows & K, char * sub, long long cap0, int subs, int ch, int h, int r, int b) {
    const int lane = threadIdx.x & 31, j = lane % 4, per = HA_CHUNK / subs;
    float s[8] = {0}, v[8];
    for (int t = lane / 4; t < per; t += 8) {
        ha_load8(K, h, (long long) ch * HA_CHUNK + r * per + t, 32 * b + 8 * j, v);
#pragma unroll
        for (int e = 0; e < 8; e++) s[e] += v[e] / per;
    }
    float most = 0;
#pragma unroll
    for (int e = 0; e < 8; e++) {
        for (int step = 4; step < 32; step <<= 1) s[e] += __shfl_xor_sync(HA_FULL, s[e], step);
        most = fmaxf(most, fabsf(s[e]));
    }
    for (int step = 1; step < 4; step <<= 1) most = fmaxf(most, __shfl_xor_sync(HA_FULL, most, step));
    if (lane >= 4) return;
    char * at = sub + ((h * cap0 + ch) * subs + r) * 136 + b * 34;
    const half d = __float2half(most / 127);
    const float f = __half2float(d);
    if (lane == 0) *(half *) at = d;
#pragma unroll
    for (int e = 0; e < 8; e++)
        ((signed char *)(at + 2))[8 * j + e] = f > 0 ? (signed char) fminf(127, fmaxf(-127, rintf(s[e] / f))) : 0;
}

// The same rows as means of keys that are alike wherever they are in the chunk (k-means, `rounds` rounds from evenly
// spaced keys): a mean of unlike keys scores low for all of them. Distances do not depend on the rotation of the keys.
// One block of HA_BLOCK threads per (chunk, head)
struct ha_alike_space { half x[HA_CHUNK][128], c[HA_SUB_MAX][128]; int of[HA_CHUNK]; };
static __device__ void ha_sub_alike(const ha_rows & K, char * sub, long long cap0, int subs, int ch, int h, int rounds, ha_alike_space & A) {
    half (* x)[128] = A.x, (* c)[128] = A.c;
    int * of = A.of;
    const int t = threadIdx.x, lane = t & 31, warps = blockDim.x / 32;
    for (int i = t; i < HA_CHUNK * 16; i += blockDim.x) {
        float v[8];
        ha_load8(K, h, (long long) ch * HA_CHUNK + i / 16, i % 16 * 8, v);
#pragma unroll
        for (int e = 0; e < 8; e++) x[i / 16][i % 16 * 8 + e] = __float2half(v[e]);
    }
    __syncthreads();
    for (int i = t; i < subs * 128; i += blockDim.x) c[i / 128][i % 128] = x[i / 128 * (HA_CHUNK / subs)][i % 128];
    __syncthreads();
    for (int n = 0; n < rounds; n++) {
        for (int r = t / 32; r < HA_CHUNK; r += warps) {         // a warp per key, 4 dimensions per lane
            float best = 1e30f;
            int at = 0;
            for (int m = 0; m < subs; m++) {
                float d = 0;
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const float u = __half2float(x[r][4 * lane + e]) - __half2float(c[m][4 * lane + e]);
                    d += u * u;
                }
                for (int step = 1; step < 32; step <<= 1) d += __shfl_xor_sync(HA_FULL, d, step);
                if (d < best) { best = d; at = m; }
            }
            if (lane == 0) of[r] = at;
        }
        __syncthreads();
        for (int i = t; i < subs * 128; i += blockDim.x) {
            float sum = 0;
            int count = 0;
            for (int r = 0; r < HA_CHUNK; r++)
                if (of[r] == i / 128) { sum += __half2float(x[r][i % 128]); count++; }
            if (count) c[i / 128][i % 128] = __float2half(sum / count);
        }
        __syncthreads();
    }
    for (int i = t / 32; i < subs * 4; i += warps) {           // a warp per 32 dimensions of a row
        const float v = __half2float(c[i / 4][i % 4 * 32 + lane]);
        float most = fabsf(v);
        for (int step = 1; step < 32; step <<= 1) most = fmaxf(most, __shfl_xor_sync(HA_FULL, most, step));
        char * at = sub + ((h * cap0 + ch) * subs + i / 4) * 136 + i % 4 * 34;
        const half d = __float2half(most / 127);
        const float f = __half2float(d);
        if (lane == 0) *(half *) at = d;
        ((signed char *)(at + 2))[lane] = f > 0 ? (signed char) fminf(127, fmaxf(-127, rintf(v / f))) : 0;
    }
    __syncthreads();
}

// nodes [from, from + n) of a level from their HA_FANOUT children
// node `node` of a level from its HA_FANOUT children, head h, dimension j
static __device__ void ha_node_one(half * sk, half * sv, const float * blo, const float * bhi, float * lo, float * hi,
                            long long total, long long below, long long here, long long bcap, long long cap, int node, int h, int j, bool spread) {
    float mk = 0, mv = 0, mn = 1e30f, mx = -1e30f, sum = 0, sq = 0;
    for (int c = node * HA_FANOUT; c < (node + 1) * HA_FANOUT; c++) {
        mk += __half2float(sk[(h * total + below + c) * 128 + j]);
        mv += __half2float(sv[(h * total + below + c) * 128 + j]);
        const float low = blo[(h * bcap + c) * 128 + j], top = bhi[(h * bcap + c) * 128 + j];
        mn = fminf(mn, low);
        mx = fmaxf(mx, top);
        sum += low;
        sq += top + low * low;
    }
    sk[(h * total + here + node) * 128 + j] = __float2half(mk / HA_FANOUT);
    sv[(h * total + here + node) * 128 + j] = __float2half(mv / HA_FANOUT);
    const float mean = sum / HA_FANOUT;
    lo[(h * cap + node) * 128 + j] = spread ? mean : mn;
    hi[(h * cap + node) * 128 + j] = spread ? fmaxf(sq / HA_FANOUT - mean * mean, 0.0f) : mx;
}

// ---------------------------------------------------------------- one token
// candidate x of a level: child x % f of opened parent x / f, then the loose nodes that no parent covers
struct ha_ids {
    const int * parent;
    int k, kmax, f, covered;
    __device__ __forceinline__ int at(int h, int x) const {
        return x < k * f ? parent[h * kmax + x / f] * f + x % f : covered + (x - k * f);
    }
};

// HIATTN_OPEN: nodes opened per level and key head (default 384). Longer contexts need more for the same quality
// HIATTN_OPEN_GROUPS="a,b,c,d": a number for each quarter of the layers instead (28 layers in 4 groups)
struct ha_opens {
    int n[4], most;
    ha_opens() {
        const char * one = getenv("HIATTN_OPEN"), * all = getenv("HIATTN_OPEN_GROUPS");
        if (!all || sscanf(all, "%d,%d,%d,%d", n, n + 1, n + 2, n + 3) != 4) n[0] = n[1] = n[2] = n[3] = one ? atoi(one) : 384;
        most = 0;
        for (int & x : n) {
            x = x < 16 ? 16 : x > 4096 ? 4096 : x;
            most = most > x ? most : x;
        }
    }
};
static const ha_opens & ha_opens_all() { static const ha_opens all; return all; }
// the most of any layer, which the work space is made for
static int ha_budget() { return ha_opens_all().most; }
// by group of layers (ha_group_of), -1: unknown
static int ha_open_of(int group) { return group < 0 ? ha_budget() : ha_opens_all().n[group]; }
#define HA_NEAR_MAX 8192          // most cells an engine can ask to be read exactly at the end
#define HA_C HA_MAXL                // index of the cluster level in ha_lay

// Everything one call reads, writes and launches depends on the end of the context only. The host launches for the largest
// sizes the cache length allows (so a CUDA graph can replay the launches); the kernels take the actual sizes from here.
// Level l (0 = chunks) and the clusters (HA_C): X candidates, of which k are opened; candidate x is child x % f of opened
// parent x / f (par parents), then the loose nodes from `covered` on; their summaries are listed from entry `at`.
struct ha_lay {
    int end, older, recent, lo_cell, read, tokens_at, rest, N, parts;
    int X[HA_MAXL + 1], k[HA_MAXL + 1], par[HA_MAXL + 1], covered[HA_MAXL + 1], at[HA_MAXL + 1], f[HA_MAXL + 1];
};

// near: the last near cells are read exactly as well (at most HA_NEAR_MAX)
__host__ __device__ inline void ha_layout(int end, int used, int kread, bool rest, int near, int open, ha_lay & o) {
    o.end = end;
    o.older = end > 0 ? (end - 1) / HA_CHUNK - 1 : 0;
    if (near > 0 && o.older > (end - near) / HA_CHUNK) o.older = end > near ? (end - near) / HA_CHUNK : 0;
    if (o.older < 0) o.older = 0;
    o.lo_cell = o.older * HA_CHUNK;
    o.recent = end - o.lo_cell;
    int N = o.recent, chosen = 0;
    for (int l = HA_MAXL - 1; l >= 0; l--) {
        o.X[l] = o.k[l] = o.par[l] = o.covered[l] = 0;
        o.f[l] = HA_FANOUT;
        o.at[l] = N;
        if (l >= used) continue;
        long long width = 1;
        for (int i = 0; i < l; i++) width *= HA_FANOUT;
        const int have = (int)(o.older / width);
        const int covered = l < used - 1 ? (int)(o.older / (width * HA_FANOUT)) * HA_FANOUT : 0;
        const int X = chosen * HA_FANOUT + have - covered;
        o.par[l] = chosen;
        o.covered[l] = covered;
        o.X[l] = X;
        chosen = X < open ? X : open;
        o.k[l] = chosen;
        N += X;
    }
    const int per = HA_CHUNK / HA_CLUSTER, X = chosen * per;
    o.par[HA_C] = chosen;
    o.covered[HA_C] = 0;
    o.f[HA_C] = per;
    o.X[HA_C] = X;
    o.k[HA_C] = o.read = kread < X ? kread : X;
    o.at[HA_C] = N;
    o.rest = rest && chosen > 0;
    N += o.rest ? chosen : X;
    o.tokens_at = N;
    N += o.read * HA_CLUSTER;
    o.N = N;
    o.parts = (N + 127) / 128;
}

// the candidates of level lv: their parents are the opened nodes of the level above (of level 0 for the clusters)
__device__ __forceinline__ ha_ids ha_ids_of(const ha_lay & L, const int * lists, int lv, int H, int kmax) {
    return {lists + (long long)(lv == HA_C ? 0 : lv + 1) * H * kmax, L.par[lv], kmax, L.f[lv], L.covered[lv]};
}

#include "pool.cuh"
#include "planes.cuh"

// the unread clusters of each opened chunk as one summary: the mean of their means, written to scratch slots at the end
// of the summaries. `listed` is the bias of the chunk's clusters in the list (HA_OUT: read exactly).
// mode 2: the mean of the whole chunk instead, which needs no summaries of clusters; 3: nothing for the unread clusters
static __global__ void ha_rest(half * sk, half * sv, const int * lists, const ha_lay * lay, const float * listed, int * rows, float * bias,
                        long long total, long long slot0, long long capacity, long long level0, int H, int kmax, int nmax, int mode) {
    const int per = HA_CHUNK / HA_CLUSTER;
    const ha_lay & L = *lay;
    if (!L.rest) return;
    const int chunks = L.par[HA_C];
    const ha_ids clusters = ha_ids_of(L, lists, HA_C, H, kmax);
    rows += L.at[HA_C];
    bias += L.at[HA_C];
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < H * chunks * 16; i += gridDim.x * blockDim.x) {
        const int j = (i % 16) * 8, c = (i / 16) % chunks, h = i / (16 * chunks);
        const long long first = (h * total + clusters.at(h, c * per)) * 128 + j;      // cluster summaries start at row 0
        float k[8] = {0}, v[8] = {0};
        unsigned unread = 0;
        for (int u = 0; u < per; u++) unread |= (listed[h * nmax + c * per + u] > HA_OUT ? 1u : 0u) << u;
        const int left = __popc(unread);
        // few clusters read: the chunk's sum less the read ones is fewer loads (and at least half of it is kept, so the
        // difference loses little precision)
        const bool less = mode == 2 || 1 + (per - left) < left;
        if (less) {
            const long long chunk = (h * total + level0 + clusters.at(h, c * per) / per) * 128 + j;
            const uint4 a = *(const uint4 *)(sk + chunk), b = *(const uint4 *)(sv + chunk);
            const half * x = (const half *) &a, * y = (const half *) &b;
#pragma unroll
            for (int e = 0; e < 8; e++) { k[e] = per * __half2float(x[e]); v[e] = per * __half2float(y[e]); }
        }
        for (int u = 0; u < per && mode != 2; u++) {
            if (((unread >> u) & 1) == (less ? 1u : 0u)) continue;
            const uint4 a = *(const uint4 *)(sk + first + u * 128), b = *(const uint4 *)(sv + first + u * 128);
            const half * x = (const half *) &a, * y = (const half *) &b;
            const float sign = less ? -1.0f : 1.0f;
#pragma unroll
            for (int e = 0; e < 8; e++) { k[e] += sign * __half2float(x[e]); v[e] += sign * __half2float(y[e]); }
        }
        const long long at = (h * total + slot0 + c) * 128 + j;
        const int parts = mode == 2 ? per : left ? left : 1;
#pragma unroll
        for (int e = 0; e < 8; e++) {
            sk[at + e] = __float2half(k[e] / parts);
            sv[at + e] = __float2half(v[e] / parts);
        }
        if (j == 0) {
            rows[h * nmax + c] = (int)(capacity + slot0 + c);
            bias[h * nmax + c] = left && mode != 3 ? logf((float)(left * HA_CLUSTER)) : HA_OUT;
        }
    }
}

#if defined(GGML_USE_HIP)
// the m16n8k16 product of mma.sync (f16 inputs, f32 sums), from the same fragments, with shuffles: lane 4 g + t holds
// rows g and g + 8 of A at columns 2 t, 2 t + 1 (a0, a1) and 2 t + 8, 2 t + 9 (a2, a3), column g of B at rows 2 t, 2 t + 1
// (b0) and 2 t + 8, 2 t + 9 (b1), and gets rows g, g + 8 at columns 2 t, 2 t + 1 of the product
__device__ __forceinline__ float ha_dot2(uint32_t x, uint32_t y) {
    const float2 u = __half22float2(*(const half2 *) &x), v = __half22float2(*(const half2 *) &y);
    return u.x * v.x + u.y * v.y;
}
__device__ __forceinline__ void ha_mma_emu(float & c0, float & c1, float & c2, float & c3, uint32_t a0, uint32_t a1, uint32_t a2,
                                           uint32_t a3, uint32_t b0, uint32_t b1) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int u = 0; u < 4; u++) {
        const int ra = g * 4 + u, rb0 = (2 * t) * 4 + u, rb1 = (2 * t + 1) * 4 + u;
        const uint32_t x0 = __shfl((int) a0, ra, 32), x1 = __shfl((int) a1, ra, 32), x2 = __shfl((int) a2, ra, 32), x3 = __shfl((int) a3, ra, 32);
        const uint32_t p0 = __shfl((int) b0, rb0, 32), p1 = __shfl((int) b1, rb0, 32), q0 = __shfl((int) b0, rb1, 32), q1 = __shfl((int) b1, rb1, 32);
        c0 += ha_dot2(x0, p0) + ha_dot2(x2, p1);
        c1 += ha_dot2(x0, q0) + ha_dot2(x2, q1);
        c2 += ha_dot2(x1, p0) + ha_dot2(x3, p1);
        c3 += ha_dot2(x1, q0) + ha_dot2(x3, q1);
    }
}
#define HA_MMA(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1) ha_mma_emu(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1)
#else
#define HA_MMA(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1)                                                                   \
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" \
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1))
#endif

// block t (dimensions 32*t..32*t+31) of a q8_0 row at p, 8-byte aligned: 5 loads of 8 bytes instead of 20 of 2 bytes.
// w[it] holds the dimensions 4*it..4*it+3 as two half2, scaled as in ha_row8
__device__ __forceinline__ void ha_q8_block(const char * p, int t, uint32_t (* w)[2]) {
    const int at = 34 * t, base = at & ~7, shift = at - base;
    uint32_t x[10];
#pragma unroll
    for (int i = 0; i < 5; i++) {
        const uint2 v = *(const uint2 *)(p + base + 8 * i);
        x[2 * i] = v.x;
        x[2 * i + 1] = v.y;
    }
    // shift is 0, 2, 4 or 6: the scale is the 2 bytes at shift, the levels start 2 bytes later. The words are picked with
    // constant indices only, so that x stays in registers
    const int off = shift & 3, first = (shift + 2) >> 2, bits = 8 * ((shift + 2) & 3);
    const uint32_t scale = __funnelshift_r(shift >> 2 ? x[1] : x[0], shift >> 2 ? x[2] : x[1], 8 * off) & 0xffffu;
    const half2 d = __half2half2(*(const half *) &scale);
    uint32_t y[9];
#pragma unroll
    for (int k = 0; k < 9; k++) y[k] = first == 0 ? x[k] : first == 1 ? x[k + 1] : (k + 2 < 10 ? x[k + 2] : 0u);
#pragma unroll
    for (int it = 0; it < 8; it++) {
        const uint32_t src = __funnelshift_r(y[it], y[it + 1], bits) ^ 0x80808080u;
#pragma unroll
        for (int e = 0; e < 2; e++) {
            const uint32_t r = __byte_perm(src, 0x64646464u, e ? 0x4342 : 0x4140);
            const half2 h = __hmul2(__hsub2(*(const half2 *) &r, __float2half2_rn(1152.0f)), d);
            w[it][e] = *(const uint32_t *) &h;
        }
    }
}

// a[it] for one key row: e = 0 for row g, 1 for row g + 8
__device__ __forceinline__ void ha_key_frag_row(const ha_at & c, int t, int e, uint32_t (* a)[4]) {
    if (!c.p) {
#pragma unroll
        for (int it = 0; it < 8; it++) a[it][e] = a[it][2 + e] = 0;
        return;
    }
    if (c.fmt == HA_FMT_Q8 && ((size_t) c.p & 7) == 0) {
        uint32_t w[8][2];
        ha_q8_block(c.p, t, w);
#pragma unroll
        for (int it = 0; it < 8; it++) { a[it][e] = w[it][0]; a[it][2 + e] = w[it][1]; }
        return;
    }
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const uint4 u = ha_row8(c, 32 * t + 8 * k);
        a[2 * k][e] = u.x; a[2 * k][2 + e] = u.y; a[2 * k + 1][e] = u.z; a[2 * k + 1][2 + e] = u.w;
    }
}

// a[it] for the key rows c0 (row g) and c1 (row g + 8), in the order of ha_query_frag
__device__ __forceinline__ void ha_key_frag(const ha_at & c0, const ha_at & c1, int t, uint32_t (* a)[4]) {
    ha_key_frag_row(c0, t, 0, a);
    ha_key_frag_row(c1, t, 1, a);
}

static __device__ float ha_block_sum(float v, float * shared) {
    for (int step = 1; step < 32; step <<= 1) v += HA_SWAP(v, step);
    if ((threadIdx.x & 31) == 0) shared[threadIdx.x >> 5] = v;
    __syncthreads();
    float t = 0;
    for (int i = 0; i < (int)(blockDim.x >> 5); i++) t += shared[i];
    __syncthreads();
    return t;
}

static __device__ float ha_block_max(float v, float * shared) {
    for (int step = 1; step < 32; step <<= 1) v = fmaxf(v, HA_SWAP(v, step));
    if ((threadIdx.x & 31) == 0) shared[threadIdx.x >> 5] = v;
    __syncthreads();
    float t = HA_OUT;
    for (int i = 0; i < (int)(blockDim.x >> 5); i++) t = fmaxf(t, shared[i]);
    __syncthreads();
    return t;
}

// largest logit and softmax denominator of each query head over one part of the candidates, in one pass:
// blocks (key head * query head, part); ha_choose combines the parts
#define HA_PARTS 16
#define HA_GMAX 16                 // query tokens of a prompt piece that take part in choosing
#define HA_QMAX (HA_QLIM * HA_GMAX)
#define HA_BINS (2 * 256)          // per key head: histograms of bits 31..24 and 23..16 of the masses
__device__ __forceinline__ int ha_parts_of(int X) {
    const int p = (X + 511) / 512;
    return p < 1 ? 1 : p > HA_PARTS ? HA_PARTS : p;
}

static __global__ void ha_stats(const float * logits, float2 * stats, int * bins, const ha_lay * lay, int lv, int xmax, int qn) {
    __shared__ float shared[HA_BLOCK / 32];
    if (blockIdx.x % qn == 0 && blockIdx.y == 0)
        for (int i = threadIdx.x; i < HA_BINS; i += blockDim.x) bins[blockIdx.x / qn * HA_BINS + i] = 0;
    const int X = lay->X[lv], parts = ha_parts_of(X);
    if ((int) blockIdx.y >= parts) return;
    const float * l = logits + (long long) blockIdx.x * xmax;
    const int per = (X + parts - 1) / parts, from = blockIdx.y * per, to = min(X, from + per);
    float top = HA_OUT, sum = 0;
    for (int x = from + threadIdx.x; x < to; x += blockDim.x) {
        const float v = l[x];
        if (v > top) { sum = sum * expf(top - v) + 1.0f; top = v; } else sum += expf(v - top);
    }
    const float all = ha_block_max(top, shared);
    sum = ha_block_sum(sum * expf(top - all), shared);
    if (threadIdx.x == 0) stats[blockIdx.x * HA_PARTS + blockIdx.y] = make_float2(all, sum);
}

// the softmax mass of every candidate summed over the query heads, and the histogram of the top 8 bits of the masses:
// blocks (key head, part)
// gone: with the chunks as candidates, the map of their keys in the planes, [H][chunks]: a chunk that is pruned is never chosen
static __global__ void ha_mass(const float * logits, const float2 * stats, float * mass, int * bins, const ha_lay * lay, int lv, int xmax,
                        int qn, const int * gone = nullptr, int chunks = 0) {
    const int X = lay->X[lv], parts = ha_parts_of(X);
    __shared__ float2 combined[HA_QMAX];
    __shared__ int local[256];
    const int h = blockIdx.x, t = threadIdx.x;
    local[t] = 0;                                   // 256 threads
    if (t < qn) {
        float best = HA_OUT, sum = 0;
        for (int p = 0; p < parts; p++) best = fmaxf(best, stats[(h * qn + t) * HA_PARTS + p].x);
        for (int p = 0; p < parts; p++) {
            const float2 s = stats[(h * qn + t) * HA_PARTS + p];
            sum += s.y * expf(s.x - best);
        }
        combined[t] = make_float2(best, 1.0f / sum);
    }
    __syncthreads();
    for (int x = blockIdx.y * blockDim.x + t; x < X; x += gridDim.y * blockDim.x) {
        float m = 0;
        for (int a = 0; a < qn; a++) m += expf(logits[(h * qn + a) * xmax + x] - combined[a].x) * combined[a].y;
        if (gone) m = gone[h * chunks + x] == HA_PRUNED ? 0.0f : fmaxf(m, 1e-30f);
        mass[h * xmax + x] = m;
        atomicAdd(&local[__float_as_uint(m) >> 24], 1);
    }
    __syncthreads();
    if (local[t]) atomicAdd(&bins[h * HA_BINS + t], local[t]);
}

// by a whole warp: the bin of a 256-bin histogram that holds the need-th largest entry; need becomes its rank in the bin
__device__ __forceinline__ int ha_pick(const int * bins, int & need) {
    const int lane = threadIdx.x & 31;
    int above = 0;
#pragma unroll
    for (int e = 0; e < 8; e++) above += bins[lane * 8 + e];
    for (int step = 1; step < 32; step <<= 1) {
        const int up = __shfl_down_sync(HA_FULL, above, step);
        if (lane + step < 32) above += up;
    }
    const uint32_t reaching = __ballot_sync(HA_FULL, above >= need);
    const int group = reaching ? 31 - __clz(reaching) : 0;
    const int higher = __shfl_sync(HA_FULL, above, group < 31 ? group + 1 : 0);
    int b = 0, left = need;
    if (lane == 0) {
        if (group < 31) left -= higher;
        b = group * 8 + 7;
        while (b > 0 && bins[b] < left) left -= bins[b--];
    }
    need = __shfl_sync(HA_FULL, left, 0);
    return __shfl_sync(HA_FULL, b, 0);
}

// the histogram of bits 23..16 of the masses in the bin of bits 31..24 that holds the k-th largest: blocks (key head, part)
static __global__ void ha_hist2(const float * mass, int * bins, const ha_lay * lay, int lv, int xmax) {
    __shared__ int local[256];
    __shared__ int top;
    const int h = blockIdx.x, t = threadIdx.x, X = lay->X[lv], k = lay->k[lv];
    if (k >= X) return;
    local[t] = 0;                                   // 256 threads
    if (t < 32) {
        int need = k;
        const int b = ha_pick(bins + h * HA_BINS, need);
        if (t == 0) top = b;
    }
    __syncthreads();
    for (int x = blockIdx.y * blockDim.x + t; x < X; x += gridDim.y * blockDim.x) {
        const uint32_t u = __float_as_uint(mass[h * xmax + x]);
        if ((int)(u >> 24) == top) atomicAdd(&local[(u >> 16) & 255], 1);
    }
    __syncthreads();
    if (local[t]) atomicAdd(&bins[h * HA_BINS + 256 + t], local[t]);
}

// the k candidates of largest mass are opened, all are listed as summaries (bias HA_OUT for the opened): blocks (key head, part)
// the slots follow the order of the candidates, so that ties and the order of the list are the same in each run
static __global__ void ha_assign(const float * mass, int * bins, int * lists, const ha_lay * lay, int lv, int * rows, float * bias,
                          float * listed, int H, int xmax, int kmax, int nmax, long long row0, float logn) {
    __shared__ uint32_t cut, marks[2][HA_BLOCK / 32];
    __shared__ int larger, sums[2][HA_BLOCK / 32];
    const int h = blockIdx.x, t = threadIdx.x;
    const ha_lay & L = *lay;
    const int X = L.X[lv], k = L.k[lv];
    const ha_ids ids = ha_ids_of(L, lists, lv, H, kmax);
    int * opened = lists + (long long) lv * H * kmax;
    rows += L.at[lv];
    bias = lv == HA_C && L.rest ? listed : bias + L.at[lv];
    if (k >= X) {                                   // all of them
        for (int x = blockIdx.y * blockDim.x + t; x < X; x += gridDim.y * blockDim.x) {
            const int node = ids.at(h, x);
            opened[h * kmax + x] = node;
            rows[h * nmax + x] = (int)(row0 + node);
            bias[h * nmax + x] = HA_OUT;
        }
        return;
    }
    if (t < 32) {
        int need = k;
        const int b1 = ha_pick(bins + h * HA_BINS, need);
        const int b2 = ha_pick(bins + h * HA_BINS + 256, need);
        if (t == 0) { cut = (uint32_t) b1 << 8 | b2; larger = k - need; }
    }
    __syncthreads();
    // this block's candidates, one per thread (the grid covers all of them), take the slots after those of the blocks before it
    const int from = blockIdx.y * blockDim.x, x = from + t;
    int slot = -1, before[2] = {0, 0};
    const uint4 * four = (const uint4 *)(mass + (long long) h * xmax);
    for (int i = t; i < min(from, X) / 4; i += blockDim.x) {
        const uint4 m = four[i];
        const uint32_t u[4] = {m.x >> 16, m.y >> 16, m.z >> 16, m.w >> 16};
#pragma unroll
        for (int e = 0; e < 4; e++) { before[0] += u[e] > cut; before[1] += u[e] == cut; }
    }
#pragma unroll
    for (int e = 0; e < 2; e++)
        for (int step = 1; step < 32; step <<= 1) before[e] += __shfl_xor_sync(HA_FULL, before[e], step);
    const uint32_t u = x < X ? __float_as_uint(mass[h * xmax + x]) >> 16 : 0;
    const uint32_t over = __ballot_sync(HA_FULL, x < X && u > cut), tied = __ballot_sync(HA_FULL, x < X && u == cut);
    if ((t & 31) == 0) {
        marks[0][t >> 5] = over; marks[1][t >> 5] = tied;
        sums[0][t >> 5] = before[0]; sums[1][t >> 5] = before[1];
    }
    __syncthreads();
    if (x >= X) return;
    const bool is_over = u > cut;
    if (u >= cut) {
        const int e = is_over ? 0 : 1, w = t >> 5;
        int at = is_over ? 0 : larger;
        for (int i = 0; i < HA_BLOCK / 32; i++) at += sums[e][i] + (i < w ? __popc(marks[e][i]) : 0);
        at += __popc(marks[e][w] & ((1u << (t & 31)) - 1));
        slot = at < k ? at : -1;
    }
    const int node = ids.at(h, x);
    if (slot >= 0) opened[h * kmax + slot] = node;
    rows[h * nmax + x] = (int)(row0 + node);
    bias[h * nmax + x] = slot >= 0 ? HA_OUT : logn;
}

#define HA_CHOOSE_MAX 2048         // most candidates ha_choose can rank
// one block per key head: the k candidates of largest softmax mass over the queries; all listed as summaries
static __global__ void ha_choose(const int * first_bins, const float * mass, int * lists, const ha_lay * lay, int lv, int * rows,
                          float * bias, float * listed, int H, int xmax, int kmax, int nmax, long long row0, float logn) {
    __shared__ int bins[8][256];          // eight copies: the masses crowd into few bins
    __shared__ int need, first[2][HA_CHOOSE_MAX / 32];
    __shared__ uint32_t marks[2][HA_CHOOSE_MAX / 32];
    __shared__ uint32_t prefix;
    const int h = blockIdx.x, t = threadIdx.x;
    const ha_lay & L = *lay;
    const int X = L.X[lv], k = L.k[lv];
    const ha_ids ids = ha_ids_of(L, lists, lv, H, kmax);
    int * opened = lists + (long long) lv * H * kmax;
    rows += L.at[lv];
    bias = lv == HA_C && L.rest ? listed : bias + L.at[lv];
    if (k >= X) {                                   // all of them
        for (int x = t; x < X; x += blockDim.x) {
            const int node = ids.at(h, x);
            opened[h * kmax + x] = node;
            rows[h * nmax + x] = (int)(row0 + node);
            bias[h * nmax + x] = HA_OUT;
        }
        return;
    }
    if (t == 0) { prefix = 0; need = k; }
    for (int shift = 24; shift >= 16; shift -= 8) {
        if (shift == 24) {
            if (t < 256) bins[0][t] = first_bins[h * HA_BINS + t];
        } else {
            for (int b = t; b < 8 * 256; b += blockDim.x) bins[b >> 8][b & 255] = 0;
            __syncthreads();
            for (int x = t; x < X; x += blockDim.x) {
                union { float f; uint32_t u; } m;
                m.f = mass[h * xmax + x];
                if ((m.u >> (shift + 8)) == prefix) atomicAdd(&bins[t & 7][(m.u >> shift) & 255], 1);
            }
            __syncthreads();
            if (t < 256)
                for (int copy = 1; copy < 8; copy++) bins[0][t] += bins[copy][t];
        }
        __syncthreads();
        if (t < 32) {
            // the bin that holds the need-th mass from the top: the lanes take 8 bins each, most of them empty
            int above_ = 0;
#pragma unroll
            for (int e = 0; e < 8; e++) above_ += bins[0][t * 8 + e];
            for (int step = 1; step < 32; step <<= 1) {
                const int up = __shfl_down_sync(HA_FULL, above_, step);
                if (t + step < 32) above_ += up;
            }
            const uint32_t reaching = __ballot_sync(HA_FULL, above_ >= need);
            const int group = reaching ? 31 - __clz(reaching) : 0;
            const int higher = __shfl_sync(HA_FULL, above_, group < 31 ? group + 1 : 0);
            if (t == 0) {
                if (group < 31) need -= higher;
                int b = group * 8 + 7;
                while (b > 0 && bins[0][b] < need) need -= bins[0][b--];
                prefix = (prefix << 8) | b;
            }
        }
        __syncthreads();
    }
    const uint32_t cut = prefix;                    // the upper half of the float: within 1% of the k-th mass
    const int larger = k - need;
    // the slots follow the order of the candidates, so that ties and the order of the list are the same in each run
    const auto upper = [&](int x) { return __float_as_uint(mass[h * xmax + x]) >> 16; };
    for (int x = t; x < HA_CHOOSE_MAX; x += blockDim.x) {
        const uint32_t u = x < X ? upper(x) : 0;
        const uint32_t over = __ballot_sync(HA_FULL, x < X && u > cut), same = __ballot_sync(HA_FULL, x < X && u == cut);
        if ((t & 31) == 0) { marks[0][x >> 5] = over; marks[1][x >> 5] = same; }
    }
    __syncthreads();
    if (t < HA_CHOOSE_MAX / 32) {
        int a = 0, b = larger;
        for (int w = 0; w < t; w++) { a += __popc(marks[0][w]); b += __popc(marks[1][w]); }
        first[0][t] = a; first[1][t] = b;
    }
    __syncthreads();
    for (int x = t; x < X; x += blockDim.x) {
        const int node = ids.at(h, x), w = x >> 5;
        const uint32_t bit = 1u << (x & 31);
        int slot = -1;
#pragma unroll
        for (int e = 0; e < 2; e++)
            if (marks[e][w] & bit) slot = first[e][w] + __popc(marks[e][w] & (bit - 1));
        if (slot >= k) slot = -1;
        if (slot >= 0) opened[h * kmax + slot] = node;
        rows[h * nmax + x] = (int)(row0 + node);
        bias[h * nmax + x] = slot >= 0 ? HA_OUT : logn;
    }
}

// ha_choose when every candidate is taken anyway: nothing to rank
static __global__ void ha_take_all(int * lists, const ha_lay * lay, int lv, int * rows, float * bias, int H, int kmax, int nmax,
                            long long row0) {
    const ha_lay & L = *lay;
    const int X = L.X[lv];
    const ha_ids ids = ha_ids_of(L, lists, lv, H, kmax);
    int * opened = lists + (long long) lv * H * kmax;
    rows += L.at[lv];
    bias += L.at[lv];
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < H * X; i += gridDim.x * blockDim.x) {
        const int h = i / X, x = i % X, node = ids.at(h, x);
        opened[h * kmax + x] = node;
        rows[h * nmax + x] = (int)(row0 + node);
        bias[h * nmax + x] = HA_OUT;
    }
}

// the cells of the k read clusters at list entry `at`, and the recent cells first, from cell `first`, at entry 0
static __global__ void ha_tokens(const int * lists, const ha_lay * lay, int * rows, float * bias, int H, int kmax, int nmax) {
    const ha_lay & L = *lay;
    const int k = L.read, at = L.tokens_at, recent = L.recent, first = L.lo_cell;
    const int * opened = lists + (long long) HA_C * H * kmax;
    const int w = HA_CLUSTER, n = recent + k * w;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < H * n; i += gridDim.x * blockDim.x) {
        const int h = i / n, x = i % n;
        if (x < recent) {
            rows[h * nmax + x] = first + x;
            bias[h * nmax + x] = 0;
        } else {
            const int y = x - recent;
            rows[h * nmax + at + y] = opened[h * kmax + y / w] * w + y % w;
            bias[h * nmax + at + y] = 0;
        }
    }
}

// as ha_scan, over the listed rows (cells or summaries): one warp per 16 entries of the list
__device__ __forceinline__ uint32_t ha_pair(float u, float v) {
    const half2 pair = __floats2half2_rn(u, v);
    return *(const uint32_t *) &pair;
}

// the last cell the mask lets this query see, plus one
static __global__ void ha_end(const half * mask, int n, int * out) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        if (__half2float(mask[i]) > -1e4f) atomicMax(out, i + 1);
    }
}

static __global__ void ha_set(ha_lay * dst, const ha_lay v) { *dst = v; }

// the listed rows of each key head, keys and values, as rows [H][Lp][128] for flash attention; past N and the rows not to
// be read (bias HA_OUT) are zero
static __global__ void ha_gather(const ha_rows K, const ha_rows V, const int * rows, const float * bias, const ha_lay * lay,
                          half * kp, half * vp, int H, int nmax, int Lp) {
    const int N = lay->N;
    for (long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x; i < (long long) H * Lp * 16; i += (long long) gridDim.x * blockDim.x) {
        const int j = (int)(i % 16) * 8, r = (int)((i / 16) % Lp), h = (int)(i / (16 * (long long) Lp));
        uint4 a = make_uint4(0, 0, 0, 0), b = a;
        const bool read = r < N && bias[h * nmax + r] > HA_OUT;
        const long long row = read ? rows[h * nmax + r] : 0;
        const bool folded = read && row < K.folded;
        if (K.folded > 0) {                         // the lanes swap bytes: all of them, whatever their rows are
            ha_early_pl e = {0, 0, __float2half(0.0f)};
            if (folded) e = ha_plane8_early(ha_folded_item(K, h, row), (int)(row % HA_CLUSTER), j / 8);
            const uint4 x = ha_plane8_late(e, j / 8);
            if (folded) a = x;
        }
        if (read) {
            if (!folded) a = ha_get8(K, h, row, j);
            b = ha_get8(V, h, row, j);
        }
        *(uint4 *)(kp + i * 8) = a;
        *(uint4 *)(vp + i * 8) = b;
    }
}

// the mask [H][n][Lp] of those rows: the recent cells as the causal rule wants (query t is cell cell0 + t), the summaries
// with their bias, the rest -inf
static __global__ void ha_gather_mask(const float * bias, const ha_lay * lay, half * mask, int H, int nmax, int Lp, int n, int cell0) {
    const ha_lay & L = *lay;
    const int N = L.N, recent = L.recent, lo = L.lo_cell, per = Lp / 8;
    for (long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x; i < (long long) H * n * per; i += (long long) gridDim.x * blockDim.x) {
        const int r0 = (int)(i % per) * 8, t = (int)((i / per) % n), h = (int)(i / ((long long) per * n));
        union { uint4 u; half x[8]; } m;
#pragma unroll
        for (int e = 0; e < 8; e++) {
            const int r = r0 + e;
            float v = -INFINITY;
            if (r < N) {
                const float b = bias[h * nmax + r];
                if (b > HA_OUT) v = r < recent ? (lo + r <= cell0 + t ? 0.0f : -INFINITY) : b;
            }
            m.x[e] = __float2half(v);
        }
        *(uint4 *)(mask + i * 8) = m.u;
    }
}

// the mask [H][Q][n][Lp] of those rows when each query head has its own: as ha_gather_mask, plus the op's bias of query head
// qh = h Q + a and token t (table[t][qh][i], i = idx[t][cell] for a cell, far for a summary), and the sink of the head on
// row N, whose key and value ha_gather left zero
static __global__ void ha_gather_mask_q(const int * rows, const float * bias, const ha_lay * lay, half * mask, int H, int Q, int nmax,
                                        int Lp, int n, int cell0, long long capacity, const ha_ebias E, long long table_tok,
                                        long long idx_tok, const float * sinks) {
    const ha_lay & L = *lay;
    const int N = L.N, recent = L.recent, lo = L.lo_cell, per = Lp / 8;
    for (long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x; i < (long long) H * Q * n * per; i += (long long) gridDim.x * blockDim.x) {
        const int r0 = (int)(i % per) * 8, t = (int)((i / per) % n), a = (int)((i / ((long long) per * n)) % Q);
        const int h = (int)(i / ((long long) per * n * Q)), qh = h * Q + a;
        const float * tb = E.table ? E.table + t * table_tok + qh * E.head_stride : nullptr;
        const int * ix = E.table ? E.idx + t * idx_tok : nullptr;
        union { uint4 u; half x[8]; } m;
#pragma unroll
        for (int e = 0; e < 8; e++) {
            const int r = r0 + e;
            float v = -INFINITY;
            if (r < N) {
                const float b = bias[h * nmax + r];
                if (b > HA_OUT) v = r < recent ? (lo + r <= cell0 + t ? 0.0f : -INFINITY) : b;
                if (tb && v > -INFINITY) {
                    const long long row = rows[h * nmax + r];
                    v += tb[row < capacity ? ix[row] : E.far];
                }
            } else if (r == N && sinks) {
                v = sinks[qh];
            }
            m.x[e] = __float2half(v);
        }
        *(uint4 *)(mask + i * 8) = m.u;
    }
}

// the layouts of all layers (their read sizes differ), from the end found by ha_end
struct ha_kreads { int k[64], open[64]; };
static __global__ void ha_plan(const int * end, ha_lay * lays, int used, ha_kreads kreads, bool rest, int near) {
    ha_lay o;
    ha_layout(*end, used, kreads.k[threadIdx.x], rest, near, kreads.open[threadIdx.x], o);
    lays[threadIdx.x] = o;
}

// the summaries of one layer: built as chunks complete, by the kernel ha_build at the start of every call
struct ha_tree {
    half * sk, * sv;
    float * lo[HA_MAXL], * hi[HA_MAXL];
    long long row[HA_MAXL], cap[HA_MAXL], total;
    int nlevels;
    bool spread;                    // lo and hi hold the mean and the variance, not the box
    char * sub;                     // or the rows of ha_sub_one, without lo and hi
    int subs;                       // their number per chunk
    int alike;                      // rounds of ha_sub_alike, which makes these rows instead if not 0
};
struct ha_state {
    int indexed;                    // chunks summarised
    int done[HA_MAXL];              // complete nodes per level
    unsigned ticket;                // blocks of ha_build that have finished
    long long built, dropped;       // chunks, for the report
};

// x[r][0..127] for r < rows, in place: each block of n dimensions times the orthonormal Walsh-Hadamard matrix of size n,
// which is its own inverse (all threads of the block take part)
static __device__ void ha_fwht(float (* x)[128], int rows, int n) {
    for (int s = 1; s < n; s <<= 1) {
        __syncthreads();
        for (int i = threadIdx.x; i < rows * 64; i += blockDim.x) {
            const int r = i / 64, b = i % 64, lo = (b / s) * 2 * s + b % s;
            const float u = x[r][lo], v = x[r][lo + s];
            x[r][lo] = u + v;
            x[r][lo + s] = u - v;
        }
    }
    __syncthreads();
    const float f = rsqrtf((float) n);
    for (int i = threadIdx.x; i < rows * 128; i += blockDim.x) x[i / 128][i % 128] *= f;
    __syncthreads();
}

// rotated keys: the box of a chunk in the original dimensions, where the keys have their large dimensions (the box of
// rotated keys is wide in all of them). One block per (chunk, head); 16 rows at a time.
static __device__ __forceinline__ void ha_box_unrotated(const ha_rows & K, float * lo, float * hi, long long cap0, int ch, int h, bool spread, float (* x)[128]) {
    const int t = threadIdx.x, r = t / 16, j = (t % 16) * 8;
    float mn[8], mx[8], v[8];
#pragma unroll
    for (int e = 0; e < 8; e++) { mn[e] = spread ? 0.0f : 1e30f; mx[e] = spread ? 0.0f : -1e30f; }     // spread: sums of x and of x^2
    for (int r0 = 0; r0 < HA_CHUNK; r0 += 16) {
        ha_load8(K, h, (long long) ch * HA_CHUNK + r0 + r, j, v);
#pragma unroll
        for (int e = 0; e < 8; e++) x[r][j + e] = v[e];
        ha_fwht(x, 16, K.rot);
#pragma unroll
        for (int e = 0; e < 8; e++) {
            const float y = x[r][j + e];
            mn[e] = spread ? mn[e] + y : fminf(mn[e], y);
            mx[e] = spread ? mx[e] + y * y : fmaxf(mx[e], y);
        }
        __syncthreads();
    }
#pragma unroll
    for (int e = 0; e < 8; e++) x[r][j + e] = mn[e];
    __syncthreads();
    if (t < 128) {
        float m = spread ? 0.0f : 1e30f;
        for (int i = 0; i < 16; i++) m = spread ? m + x[i][t] / HA_CHUNK : fminf(m, x[i][t]);
        lo[(h * cap0 + ch) * 128 + t] = m;
    }
    __syncthreads();
#pragma unroll
    for (int e = 0; e < 8; e++) x[r][j + e] = mx[e];
    __syncthreads();
    if (t < 128) {
        float m = spread ? 0.0f : -1e30f;
        for (int i = 0; i < 16; i++) m = spread ? m + x[i][t] / HA_CHUNK : fmaxf(m, x[i][t]);
        const float mean = lo[(h * cap0 + ch) * 128 + t];
        hi[(h * cap0 + ch) * 128 + t] = spread ? fmaxf(m - mean * mean, 0.0f) : m;
    }
    __syncthreads();
}

// test of fewer bits (HIATTN_FAKE_K, HIATTN_FAKE_V, HIATTN_FAKE_BITS): the cells of a summarised chunk are rounded in place
// mode 1: one scale per row and 32 dimensions; 2: the same on the difference from the cluster's mean; 3: that difference with
// one scale per dimension; 4: the upper bits of the q8_0 values alone, as if the lower ones were dropped
// keys only, with the smallest and largest value of each dimension over the chunk, before the rotation: 5: rounded to the
// levels between them; 6: rounded to 8 bits, then the upper bits alone; 7 and 8: as 5 and 6, of the rotated keys
// s: bits of the cluster summaries of keys and values, as mode 1 (0: they stay f16)
struct ha_fake { int k = 0, v = 0, bits = 4, s = 0; };

// x[i * step], i < n, to 2^bits levels +-s/2, +-3s/2, ...: the scale with the least squared error of a few
static __device__ void ha_fake_round(float * x, int n, int step, int bits) {
    float most = 0;
    for (int i = 0; i < n; i++) most = fmaxf(most, fabsf(x[i * step]));
    if (most == 0) return;
    const float half_levels = (float)(1 << (bits - 1));
    float best = 1e30f, scale = 0;
    for (int c = 0; c < 8; c++) {
        const float s = most * (1.0f - 0.07f * c) / (half_levels - 0.5f);
        float err = 0;
        for (int i = 0; i < n; i++) {
            const float y = (fminf(fmaxf(floorf(x[i * step] / s), -half_levels), half_levels - 1) + 0.5f) * s - x[i * step];
            err += y * y;
        }
        if (err < best) { best = err; scale = s; }
    }
    for (int i = 0; i < n; i++) x[i * step] = (fminf(fmaxf(floorf(x[i * step] / scale), -half_levels), half_levels - 1) + 0.5f) * scale;
}

// modes 5 to 8 of ha_fake, by all threads of one block
static __device__ void ha_fake_dims(const ha_rows & K, int ch, int h, int mode, int bits, ha_alike_space & A) {
    const bool turn = K.rot && mode <= 6;
    if (mode > 6) mode -= 2;
    half (* x)[128] = A.x;
    float (* f)[128] = (float (*)[128]) A.c;             // 16 rows
    const int t = threadIdx.x, r = t / 16, j = t % 16 * 8;
    for (int r0 = 0; r0 < HA_CHUNK; r0 += 16) {
        ha_load8(K, h, (long long) ch * HA_CHUNK + r0 + r, j, f[r] + j);
        if (turn) ha_fwht(f, 16, K.rot); else __syncthreads();
#pragma unroll
        for (int e = 0; e < 8; e++) x[r0 + r][j + e] = __float2half(f[r][j + e]);
        __syncthreads();
    }
    if (t < 128) {
        float lo = 1e30f, hi = -1e30f;
        for (int i = 0; i < HA_CHUNK; i++) { const float v = __half2float(x[i][t]); lo = fminf(lo, v); hi = fmaxf(hi, v); }
        const int levels = mode == 5 ? (1 << bits) - 1 : 255, drop = 1 << (8 - bits);
        const float step = (hi - lo) / levels;
        for (int i = 0; i < HA_CHUNK && step > 0; i++) {
            float u = rintf((__half2float(x[i][t]) - lo) / step);
            if (mode == 6) u = floorf(u / drop) * drop + (drop - 1) * 0.5f;
            x[i][t] = __float2half(lo + u * step);
        }
    }
    __syncthreads();
    for (int r0 = 0; r0 < HA_CHUNK; r0 += 16) {
#pragma unroll
        for (int e = 0; e < 8; e++) f[r][j + e] = __half2float(x[r0 + r][j + e]);
        __syncthreads();
        if (turn) ha_fwht(f, 16, K.rot);
        if (t < 64) {                                   // 32 dimensions of a row each
            char * row = (char *) K.kv + ((long long) ch * HA_CHUNK + r0 + t / 4) * K.cell_stride + h * K.head_stride;
            const float * v = f[t / 4] + t % 4 * 32;
            float most = 0;
#pragma unroll
            for (int e = 0; e < 32; e++) most = fmaxf(most, fabsf(v[e]));
            const half d = __float2half(most / 127);
            const float s = __half2float(d);
            if (K.q8) *(half *)(row + t % 4 * 34) = d;
#pragma unroll
            for (int e = 0; e < 32; e++) {
                if (K.q8) ((signed char *)(row + t % 4 * 34 + 2))[e] = s > 0 ? (signed char) fminf(127, fmaxf(-127, rintf(v[e] / s))) : 0;
                else ((half *) row)[t % 4 * 32 + e] = __float2half(v[e]);
            }
        }
        __syncthreads();
    }
}

// 32 dimensions from 32 * b of the cells of one cluster
static __device__ void ha_fake_one(const ha_rows & R, int h, long long cluster, int b, int mode, int bits) {
    float x[HA_CLUSTER][32], mean[32];
    if (mode == 4) {
        const int drop = 1 << (8 - bits);
        for (int r = 0; R.q8 && r < HA_CLUSTER; r++) {
            signed char * at = (signed char *) R.kv + (cluster * HA_CLUSTER + r) * R.cell_stride + h * R.head_stride + b * 34 + 2;
            // the middle of the values with these upper bits, towards zero: -8 and 7 for 4 bits dropped of -16..-1 and 0..15
            for (int j = 0; j < 32; j++) at[j] = (signed char)((at[j] & -drop) + (at[j] < 0 ? drop / 2 : drop / 2 - 1));
        }
        return;
    }
    for (int r = 0; r < HA_CLUSTER; r++)
        for (int j = 0; j < 32; j += 8) ha_load8(R, h, cluster * HA_CLUSTER + r, 32 * b + j, x[r] + j);
    for (int j = 0; j < 32; j++) {
        mean[j] = 0;
        if (mode >= 2) for (int r = 0; r < HA_CLUSTER; r++) mean[j] += x[r][j] / HA_CLUSTER;
        for (int r = 0; r < HA_CLUSTER; r++) x[r][j] -= mean[j];
    }
    if (mode == 3) for (int j = 0; j < 32; j++) ha_fake_round(&x[0][j], HA_CLUSTER, 32, bits);
    else for (int r = 0; r < HA_CLUSTER; r++) ha_fake_round(x[r], 32, 1, bits);
    for (int r = 0; r < HA_CLUSTER; r++) {
        char * row = (char *) R.kv + (cluster * HA_CLUSTER + r) * R.cell_stride + h * R.head_stride;
        float most = 0;
        for (int j = 0; j < 32; j++) { x[r][j] += mean[j]; most = fmaxf(most, fabsf(x[r][j])); }
        if (R.q8) {
            char * at = row + b * 34;
            const half d = __float2half(most / 127);
            const float f = __half2float(d);
            *(half *) at = d;
            for (int j = 0; j < 32; j++) ((signed char *)(at + 2))[j] = f > 0 ? (signed char) fminf(127, fmaxf(-127, rintf(x[r][j] / f))) : 0;
        } else {
            for (int j = 0; j < 32; j++) ((half *) row)[32 * b + j] = __float2half(x[r][j]);
        }
    }
}

// HIATTN_KPLANES: cluster c of head h of the q8_0 rows V as a plane item (see HA_VP_BYTES), a sign and 7 bits of magnitude per
// number, by one warp
static __device__ __forceinline__ void ha_vp_one(const ha_rows & V, char * vp, int h, long long c, int g) {
    const int lane = threadIdx.x & 31, r = lane >> 2, b = lane & 3;
    const char * p = V.kv + (c * HA_CLUSTER + r) * V.cell_stride + h * V.head_stride;
    int q[32];
    const char * blk = p + b * 34;
    const half d = *(const half *) blk;
#pragma unroll
    for (int e = 0; e < 32; e++) q[e] = max(-127, (int) ((const signed char *)(blk + 2))[e]);
    const ha_vpa a = ha_vpa_of(vp, c, g);
    ((half *) a.sc)[r * 4 + b] = d;
    unsigned w = 0;
#pragma unroll
    for (int e = 0; e < 32; e++) w |= (unsigned)(q[e] < 0) << e;
    *(unsigned *)(a.pl + r * 16 + b * 4) = w;
    for (int k = 1; k < 8; k++) {
        w = 0;
#pragma unroll
        for (int e = 0; e < 32; e++) w |= (unsigned)((abs(q[e]) >> (7 - k)) & 1) << e;
        *(unsigned *)(a.pl + k * a.ps + r * 16 + b * 4) = w;
    }
}

// HIATTN_KPLANES: chunks [from, from + n) of the q8_0 keys as folded chunks, and back, at `out` in the order of the cache
static __global__ void ha_fold(const ha_rows K, char * out, int from, int n, int H) {
    const int warps = blockDim.x >> 5;
    for (int i = blockIdx.x * warps + (threadIdx.x >> 5); i < n * H * HA_FOLD_ITEMS; i += gridDim.x * warps) {
        const int ch = i / (HA_FOLD_ITEMS * H), h = i / HA_FOLD_ITEMS % H;
        // ha_vp_one counts the items from the first chunk of the cache
        ha_vp_one(K, out + ((long long) ch * H + h) * HA_FOLD_BYTES - (long long)(from + ch) * HA_FOLD_BYTES, h,
                  (long long)(from + ch) * HA_FOLD_ITEMS + i % HA_FOLD_ITEMS, HA_FOLD_ITEMS);
    }
}
static __global__ void ha_unfold(const ha_rows K, char * out, int from, int n, int H) {
    // one thread per 32 dimensions of a row
    for (long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x; i < (long long) n * H * HA_CHUNK * 4; i += (long long) gridDim.x * blockDim.x) {
        const int b = (int)(i % 4), h = (int)(i / 4 % H);
        const long long cell = i / (4 * H), row = (long long) from * HA_CHUNK + cell;
        const ha_vpa a = ha_folded_item(K, h, row);
        const int r = (int)(row % HA_CLUSTER);
        uint32_t w[8];
#pragma unroll
        for (int k = 0; k < 8; k++) w[k] = *(const uint32_t *)(a.pl + k * a.ps + r * 16 + b * 4);
        char * to = out + (cell * H + h) * 136 + b * 34;
        *(half *) to = ((const half *) a.sc)[r * 4 + b];
        for (int e = 0; e < 32; e++) {
            int m = 0;
#pragma unroll
            for (int k = 1; k < 8; k++) m |= (int)((w[k] >> e) & 1) << (7 - k);
            to[2 + e] = (char)((w[0] >> e) & 1 ? -m : m);
        }
    }
}

// A complete chunk never changes, so neither do its summaries: chunks are only added here. Cells written again are the
// engine's to tell (ha_drop). P: the pool's state, if there is one
// FAKE: the rounding of HIATTN_FAKE_* is compiled in (its arrays need much stack, which is slow to set up on AMD GPUs)
template <bool FAKE>
static __global__ void ha_build(ha_rows K, ha_rows V, ha_tree T, ha_state * S, const ha_lay * lay, int H, ha_fake F, ha_pool_state * P) {
    __shared__ int last;
    __shared__ union { ha_alike_space alike; float box[16][128]; } space;
    K.map = V.map = nullptr;                        // new chunks are read from the cache, or from the store if it has them
    const int t = threadIdx.x, older = lay->older, start = S->indexed, n = older - start;
    // one thread per (chunk, head, 8 dimensions, cluster): a multiple of 32, so whole warps run each round
    const int per = HA_CHUNK / HA_CLUSTER;
    for (int i = blockIdx.x * blockDim.x + t; i < n * H * 16 * per; i += gridDim.x * blockDim.x)
        ha_cluster_one(K, V, T.sk, T.sv, T.lo[0], T.hi[0], T.total, T.row[0], T.cap[0], start + i / (16 * per * H), (i / (16 * per)) % H,
                       (i / per) % 16 * 8, i % per, T.spread);
    if (T.sub && T.alike)
        for (int p = blockIdx.x; p < n * H; p += gridDim.x) ha_sub_alike(K, T.sub, T.cap[0], T.subs, start + p / H, p % H, T.alike, space.alike);
    else if (T.sub)
        for (int i = blockIdx.x * (blockDim.x >> 5) + (t >> 5); i < n * H * T.subs * 4; i += gridDim.x * (blockDim.x >> 5))
            ha_sub_one(K, T.sub, T.cap[0], T.subs, start + i / (4 * T.subs * H), i / (4 * T.subs) % H, i / 4 % T.subs, i % 4);
    else if (K.rot)
        for (int p = blockIdx.x; p < n * H; p += gridDim.x) ha_box_unrotated(K, T.lo[0], T.hi[0], T.cap[0], start + p / H, p % H, T.spread, space.box);
    // the last block to finish builds the nodes above and records what is done
    __syncthreads();
    if (t == 0) {
        __threadfence();
        last = atomicAdd(&S->ticket, 1) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (n > 0) {
        int done[HA_MAXL];
        for (int l = 0; l < HA_MAXL; l++) done[l] = S->done[l];
        done[0] = older;
        for (int l = 1; l < T.nlevels; l++) {
            const int complete = done[l - 1] / HA_FANOUT, more = complete - done[l];
            for (int i = t; i < more * H * 128; i += blockDim.x)
                ha_node_one(T.sk, T.sv, T.lo[l - 1], T.hi[l - 1], T.lo[l], T.hi[l], T.total, T.row[l - 1], T.row[l],
                            T.cap[l - 1], T.cap[l], done[l] + i / (128 * H), (i / 128) % H, i % 128, T.spread);
            __syncthreads();
            done[l] = complete;
        }
        if (FAKE && F.s && T.row[0] > 0) {
            for (long long i = t; i < (long long) n * per * H * 8; i += blockDim.x) {
                half * row = (i & 1 ? T.sv : T.sk) + ((i / 8 % H) * T.total + (long long) start * per + i / (8 * H)) * 128 + (i / 2 % 4) * 32;
                float x[32];
                for (int j = 0; j < 32; j++) x[j] = __half2float(row[j]);
                ha_fake_round(x, 32, 1, F.s);
                for (int j = 0; j < 32; j++) row[j] = __float2half(x[j]);
            }
            __syncthreads();
        }
        if (FAKE && F.k >= 5) {
            for (int p = 0; p < n * H; p++) ha_fake_dims(K, start + p / H, p % H, F.k, F.bits, space.alike);
            F.k = 0;
        }
        if (FAKE && (F.k || F.v)) {
            const int clusters = n * per;
            for (long long i = t; i < (long long) clusters * H * 4; i += blockDim.x) {
                const int h = (int)(i / 4 % H), b = (int)(i % 4);
                const long long c = (long long) start * per + i / (4 * H);
                if (F.k) ha_fake_one(K, h, c, b, F.k, F.bits);
                if (F.v) ha_fake_one(V, h, c, b, F.v, F.bits);
            }
            __syncthreads();
        }
        if (t < HA_MAXL) S->done[t] = done[t];
        if (t == 0) { S->indexed = older; S->built += n; }
    }
    if (t == 0) {
        S->ticket = 0;
        if (P) { P->now++; P->missing[0] = P->missing[1] = 0; }
    }
}

// the cells from chunk `from` on are written again: their summaries and copies are forgotten
static __global__ void ha_drop(ha_state * S, int from, int * keys, int * values, int H, int chunks) {
    const int t = threadIdx.x, per = HA_CHUNK / HA_CLUSTER;
    if (blockIdx.x == 0 && t == 0 && S->indexed > from) {
        S->dropped += S->indexed - from;
        S->indexed = from;
        for (int l = 0, left = from; l < HA_MAXL; l++, left /= HA_FANOUT) S->done[l] = min(S->done[l], left);
    }
    for (long long i = blockIdx.x * blockDim.x + t; keys && i < (long long)(chunks - from) * H; i += gridDim.x * blockDim.x) {
        const long long at = (i % H) * chunks + from + i / H;
        keys[at] = -1;
        for (int c = 0; c < per; c++) values[at * per + c] = -1;
    }
}

// ---------------------------------------------------------------- state and the call
// the k of X candidates with the largest mass: one block per key head while X is small, else two passes over many blocks
// (each launch costs about 3 us with its gap; one block per head takes 4 us at 766 candidates, 9.4 at 6144)
static void ha_select(cudaStream_t st, const float * mass, int * bins, int * lists, const ha_lay * lay, int lv, int * rows,
                      float * bias, float * listed, int H, int Xmax, int xmax, int kmax, int nmax, long long row0, float logn) {
    if (Xmax <= HA_CHOOSE_MAX) {
        ha_choose<<<H, HA_WIDE, 0, st>>>(bins, mass, lists, lay, lv, rows, bias, listed, H, xmax, kmax, nmax, row0, logn);
        return;
    }
    const dim3 grid(H, (Xmax + HA_BLOCK - 1) / HA_BLOCK);
    ha_hist2<<<grid, HA_BLOCK, 0, st>>>(mass, bins, lay, lv, xmax);
    ha_assign<<<grid, HA_BLOCK, 0, st>>>(mass, bins, lists, lay, lv, rows, bias, listed, H, xmax, kmax, nmax, row0, logn);
}

// HIATTN_PROF=1: time per section, printed every 1000 sections (synchronizes after each, so the total is slower)
struct ha_prof {
    cudaStream_t st;
    bool on;
    std::chrono::steady_clock::time_point at;
    ha_prof(cudaStream_t st) : st(st), on(getenv("HIATTN_PROF") != nullptr) {
        cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
        if (on && cudaStreamIsCapturing(st, &capturing) == cudaSuccess && capturing != cudaStreamCaptureStatusNone) on = false;
        if (on) { cudaStreamSynchronize(st); at = std::chrono::steady_clock::now(); }
    }
    void lap(const char * name) {
        if (!on) return;
        cudaStreamSynchronize(st);
        const auto now = std::chrono::steady_clock::now();
        static std::map<std::string, std::pair<double, long>> sums;
        static long calls = 0;
        auto & e = sums[name];
        e.first += std::chrono::duration<double, std::milli>(now - at).count();
        e.second++;
        at = now;
        if (++calls % 4000 == 0) {
            for (auto & it : sums) fprintf(stderr, "hiattn prof: %-10s %.3f ms per layer\n", it.first.c_str(), it.second.first / it.second.second);
        }
    }
};

struct ha_layer {
    int H = 0, nlevels = 0;
    ha_state * state = nullptr;
    long long capacity = 0, total = 0;          // cells covered; summary rows per head
    long long row[HA_MAXL] = {0}, cap[HA_MAXL] = {0};
    int done[HA_MAXL] = {0};                    // complete nodes per level
    half * sk = nullptr, * sv = nullptr;
    char * sub = nullptr;
    float * lo[HA_MAXL] = {nullptr}, * hi[HA_MAXL] = {nullptr};
    bool failed = false;                        // the summaries of this cache do not fit: full attention
    int * map[2] = {nullptr, nullptr};          // the pool's copies of the keys and values
    ha_planes planes;                           // the closed chunks, if they are kept in the store
    void release() {
        cudaFree(sk); cudaFree(sv); cudaFree(sub); cudaFree(state);
        sub = nullptr;
        state = nullptr;
        for (int l = 0; l < HA_MAXL; l++) { cudaFree(lo[l]); cudaFree(hi[l]); lo[l] = hi[l] = nullptr; done[l] = 0; }
        sk = sv = nullptr;
        capacity = 0;
        planes.release();
        if (map[0] || map[1]) {                 // slots point into the maps: no cache has copies after this
            HA_CHECK(cudaDeviceSynchronize());
            for (auto & it : ha_pools()) if (it.second.state) ha_pool_reset(it.second);
            cudaFree(map[0]); cudaFree(map[1]);
            map[0] = map[1] = nullptr;
        }
    }
};

static int ha_blocks(long long n, int per) {
    const long long b = (n + per - 1) / per;
    return (int)(b < 1 ? 1 : b > 4096 ? 4096 : b);
}

// Chunks are ranked by the best of the mean scores of 16 keys each, all chunks of the context at once.
// HIATTN_SPREAD=a, to compare: level by level, by the mean score of a node's keys plus a standard deviations (as if the
// dimensions were independent), which misses short passages; a < 0: by the largest score the box of the keys allows, which
// overrates wide boxes
static bool ha_ranks_sub() {
    static const bool on = getenv("HIATTN_SPREAD") == nullptr;
    return on;
}
// Two settings that can differ between caches. The engine sets them before it calls anything here for a cache (ha_use).
static int ha_subs_now = 8, ha_alike_now = 0;
// HIATTN_SUBS: the number of means per chunk, 8, 16 or 32
static int ha_subs() { return ha_subs_now >= 32 ? 32 : ha_subs_now >= 16 ? 16 : 8; }
// HIATTN_ALIKE=n: the keys of a mean are not neighbours but, after n rounds of k-means, alike (their number then varies)
static int ha_alike() { return ha_alike_now < 0 ? 0 : ha_alike_now > 32 ? 32 : ha_alike_now; }
static float ha_spread() {
    static const float a = getenv("HIATTN_SPREAD") ? (float) atof(getenv("HIATTN_SPREAD")) : 1.0f;
    return a;
}

// HIATTN_KPLANES=b (2..8): the keys of complete chunks are folded into bit planes in their place in the cache, and the scan of
// the opened chunks reads their top b planes (the unread bits at their middle); the chosen rows are read exactly. For RDNA3
// GPUs, whose WMMA scan has a path for it. Default: 3 on integrated ones, where memory is slow, else 0 (off)
static int ha_kplanes() {
#if defined(GGML_USE_HIP)
    static const int b = [] {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        const int v = getenv("HIATTN_KPLANES") ? atoi(getenv("HIATTN_KPLANES")) : prop.integrated ? 3 : 0;
        if (strncmp(prop.gcnArchName, "gfx11", 5) != 0) return 0;
        return v < 2 ? 0 : v > 8 ? 8 : v;
    }();
    return b;
#else
    return 0;
#endif
}

// the rows of the index, for the longest context the cache can hold: nothing is moved or rebuilt while the context grows
// clusters: whether summaries of clusters are kept (most of the index)
static void ha_shape(ha_layer & L, int H, long long cells, bool clusters_too) {
    L.H = H;
    L.capacity = (cells + HA_CHUNK - 1) / HA_CHUNK * HA_CHUNK;
    const long long clusters = clusters_too ? L.capacity / HA_CLUSTER : 0;
    long long row = clusters, nodes = L.capacity / HA_CHUNK, width = 1;
    L.nlevels = 0;
    while (L.nlevels < HA_MAXL) {
        L.row[L.nlevels] = row;
        L.cap[L.nlevels] = nodes / width + 1;
        row += L.cap[L.nlevels];
        L.nlevels++;
        if (nodes / width <= ha_budget() || ha_ranks_sub()) break;
        width *= HA_FANOUT;
    }
    L.total = row + ha_budget();                 // the last ha_budget() rows are scratch for ha_rest
}
// bytes that ha_init takes for a layer
static size_t ha_index_bytes(int H, long long cells, bool clusters_too) {
    ha_layer L;
    ha_shape(L, H, cells, clusters_too);
    size_t n = (size_t) H * L.total * 512 + sizeof(ha_state);
    if (ha_ranks_sub()) n += (size_t) H * L.cap[0] * ha_subs() * 136;
    else for (int l = 0; l < L.nlevels; l++) n += (size_t) H * L.cap[l] * 1024;
    for (int i = 0; ha_pool_mb() > 0 && i < 2; i++) n += (size_t) H * (L.capacity / ha_pool_item(i)) * sizeof(int);
    return n;
}

// once per layer
static bool ha_init(ha_layer & L, int H, long long cells, bool clusters_too) {
    L.release();
    ha_shape(L, H, cells, clusters_too);
    bool ok = cudaMalloc(&L.sk, (size_t) H * L.total * 256) == cudaSuccess
           && cudaMalloc(&L.sv, (size_t) H * L.total * 256) == cudaSuccess;
    if (ha_ranks_sub()) ok = ok && cudaMalloc(&L.sub, (size_t) H * L.cap[0] * ha_subs() * 136) == cudaSuccess;
    for (int l = 0; ok && !L.sub && l < L.nlevels; l++) {
        ok = cudaMalloc(&L.lo[l], (size_t) H * L.cap[l] * 512) == cudaSuccess
          && cudaMalloc(&L.hi[l], (size_t) H * L.cap[l] * 512) == cudaSuccess;
    }
    for (int i = 0; ok && ha_pool_mb() > 0 && i < 2; i++) {
        const size_t bytes = (size_t) H * (L.capacity / ha_pool_item(i)) * sizeof(int);
        ok = cudaMalloc(&L.map[i], bytes) == cudaSuccess && cudaMemset(L.map[i], 0xff, bytes) == cudaSuccess;
    }
    ok = ok && cudaMalloc(&L.state, sizeof(ha_state)) == cudaSuccess && cudaMemset(L.state, 0, sizeof(ha_state)) == cudaSuccess;
    if (!ok) {
        fprintf(stderr, "hiattn: out of memory for the summaries of %lld cells\n", L.capacity);
        L.release();
        cudaGetLastError();   // the caller falls back to full attention
    }
    HA_CHECK(cudaDeviceSynchronize());          // the streams of the backend do not wait for a plain cudaMemset
    return ok;
}

// the largest of each size over the ends a cache view of n_kv cells can have (n_kv is a multiple of 256)
static const ha_lay & ha_bound(long long n_kv, int used, int kread, bool rest, int near, int open) {
    static std::map<std::tuple<long long, int, int, bool, int, int>, ha_lay> known;
    const auto key = std::make_tuple(n_kv, used, kread, rest, near, open);
    auto it = known.find(key);
    if (it != known.end()) return it->second;
    ha_lay b, o;
    memset(&b, 0, sizeof(b));
    for (long long end = n_kv > 256 ? n_kv - 255 : 1; end <= n_kv; end++) {
        ha_layout((int) end, used, kread, rest, near, open, o);
        b.recent = std::max(b.recent, o.recent);
        b.read = std::max(b.read, o.read);
        b.N = std::max(b.N, o.N);
        b.parts = std::max(b.parts, o.parts);
        for (int l = 0; l <= HA_MAXL; l++) b.X[l] = std::max(b.X[l], o.X[l]);
    }
    return known[key] = b;
}

// work space per device, for the largest sizes, shared by all layers
struct ha_space {
    int xmax, kmax, nmax;
    ha_lay * lays;              // [64]: one layout per layer
    int * end;                  // [2]
    int * lists, * rows, * gbins;
    float * logits, * mass, * bias, * w, * part, * listed;
    float * qr;                 // [HA_GMAX][H * HA_QLIM][128]: the queries without the rotation of the keys
    float2 * stats, * meta;
    // the state of the last call: the layouts are made once per graph
    int layer = 1 << 30;
    const void * mask = nullptr;
    long long n_kv = 0;
};

static int ha_space_moves = 0;      // how often a work space got a new address: recorded CUDA graphs are stale then

struct ha_work { void * p = nullptr; size_t size = 0; long long chunks = 0; ha_space S; };
static std::map<int, ha_work> & ha_works() { static std::map<int, ha_work> all; return all; }

// its sizes for caches of up to `chunks` chunks; returns the bytes
static size_t ha_space_shape(ha_space & S, int H, long long chunks) {
    const int per_chunk = HA_CHUNK / HA_CLUSTER;
    S.xmax = ha_budget() * (per_chunk > HA_FANOUT ? per_chunk : HA_FANOUT) + HA_FANOUT;
    if (ha_ranks_sub()) S.xmax = (int) std::max((long long) S.xmax, chunks);
    S.kmax = ha_budget() * per_chunk;
    S.nmax = 3 * HA_CHUNK + HA_NEAR_MAX + S.kmax * HA_CLUSTER + S.xmax + HA_MAXL * S.xmax;
    const long long xs = (long long) H * S.xmax, ns = (long long) H * S.nmax, ps = (long long) H * (S.nmax / 128 + 1);
    return 4 * ((HA_MAXL + 1) * (long long) H * S.kmax + xs * HA_QMAX + xs + 2 * ns + ns * HA_QLIM + ps * HA_QLIM * 128
                + 2 * H * HA_QMAX * HA_PARTS + 2 * ps * HA_QLIM + H * HA_BINS + (long long) H * HA_QMAX * 128)
           + sizeof(ha_lay) * 64 + 1024 + 16;
}
static long long ha_space_chunks(long long cells) { return (cells / HA_CHUNK + 16) / 16 * 16; }     // the rows of S.mass are read 16 bytes at a time

static ha_space & ha_space_for(int device, int H, long long cells) {
    ha_work & W = ha_works()[device];
    ha_space & S = W.S;
    W.chunks = std::max(W.chunks, ha_space_chunks(cells));
    const size_t bytes = ha_space_shape(S, H, W.chunks);
    const long long xs = (long long) H * S.xmax, ns = (long long) H * S.nmax, ps = (long long) H * (S.nmax / 128 + 1);
    if (W.size < bytes) {
        cudaFree(W.p);
        HA_CHECK(cudaMalloc(&W.p, bytes));
        W.size = bytes;
        ha_space_moves++;
        S.layer = 1 << 30;
        S.mask = nullptr;
    }
    S.lays = (ha_lay *) W.p;
    S.end = (int *)(S.lays + 64);
    S.lists = (int *)((char *) W.p + 1024 + sizeof(ha_lay) * 64);
    S.logits = (float *)(S.lists + (HA_MAXL + 1) * (long long) H * S.kmax);
    S.mass = S.logits + xs * HA_QMAX;
    S.rows = (int *)(S.mass + xs);
    S.bias = (float *)(S.rows + ns);
    S.w = S.bias + ns;
    S.part = S.w + ns * HA_QLIM;
    S.stats = (float2 *)(S.part + ps * HA_QLIM * 128);
    S.meta = S.stats + H * HA_QMAX * HA_PARTS;
    S.gbins = (int *)(S.meta + ps * HA_QLIM);
    S.listed = S.part;                          // the clusters' marks for ha_rest: free until the values are summed
    S.qr = (float *)(((uintptr_t)(S.gbins + H * HA_BINS) + 15) & ~(uintptr_t) 15);
    return S;
}

// The queries that choose: the query heads of G tokens, token g at q + g * gstride (G = 1: one generated token, whose own
// kernels keep the queries in registers).
struct ha_queries {
    const float * q;
    long long gstride;
    int G;
};

static ha_tree ha_tree_of(const ha_layer & L) {
    ha_tree T;
    T.sk = L.sk; T.sv = L.sv; T.total = L.total; T.nlevels = L.nlevels; T.spread = ha_spread() >= 0; T.sub = L.sub; T.subs = ha_subs(); T.alike = ha_alike();
    for (int l = 0; l < HA_MAXL; l++) {
        T.lo[l] = L.lo[l]; T.hi[l] = L.hi[l]; T.row[l] = L.row[l]; T.cap[l] = L.cap[l];
    }
    return T;
}

// the levels a context needs: up to the first that fits the budget
static int ha_levels_used(const ha_layer & L, long long older) {
    long long width = 1;
    int used = 1;
    while (used < L.nlevels && older / width > ha_budget()) { used++; width *= HA_FANOUT; }
    return used;
}

