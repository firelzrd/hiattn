// Attention of a few query rows over a long paged int8 KV cache (one scale per token and head), split over the GPU.
// A block takes 8 query rows (a warp: the 16 heads of one row) and one segment of the keys; reduce joins the segments.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#define HEADS 16
#define DIM 128
#define TILE 32
#define ROWS 8

struct gargs {
    const uint16_t * q;          // bf16 [rows][q_heads][128], in elements: q_row, q_head
    uint16_t * out;              // bf16, the same shape
    const int8_t * k, * v;       // [block][slot][head], strides in bytes
    const float * ks, * vs;      // scales, strides in floats
    const int * table;           // block table [seq][...]
    const int * starts, * lens;  // rows of each sequence, its cells (with these rows)
    float * part;                // [rows][kv_heads][segments][16 * 130]
    long long kb, kslot, khead, sb, sslot, shead, tstride;
    int q_row, q_head, o_row, o_head, rows, kv_heads, segs, bs, seqs, window;   // window: cells a row sees, 0: all
    float scale;
    // HIA (hia_gen.py). For each of the first `slots` sequences ctl has 4 numbers: on, rows of its table in `sel`, whole tiles,
    // the first cell read from the cache after them, and the number of its table. Read when the kernels run, so a captured graph
    // follows it. Null: always the whole cache
    const int * ctl;
    const int8_t * sel;          // [slots][room][264]: keys, their scale, values, their scale, as in the cache
    const float * sel_bias;      // [slots][room], added to the logits
    uint16_t * q_save;           // [slots][Q_SAVE]: the queries of the first rows of each sequence, for the next choice
    int slots, room;
};
#define Q_SAVE 16
#define SEL_BYTES 264
#define PART (HEADS * (DIM + 2))

__device__ __forceinline__ float bf(uint16_t x) { return __uint_as_float((uint32_t) x << 16); }
__device__ __forceinline__ uint16_t to_bf(float x) {
    uint32_t u = __float_as_uint(x);
    u += 0x7fff + ((u >> 16) & 1);
    return (uint16_t)(u >> 16);
}
__device__ __forceinline__ uint32_t pack(float a, float b) {
    half2 h = __floats2half2_rn(a, b); return *(uint32_t *) &h;
}
__device__ __forceinline__ void mma(float * c, const uint32_t * a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ int oldest(const gargs & A, int len, int rows) { return A.window ? max(0, len - rows + 1 - A.window) : 0; }
// what a row reads, in tiles: `sel` tiles of the selection, then the tiles of the cache from `first` on
struct span { int sel, first, tiles; long long at; };   // at: the first row of its table
__device__ __forceinline__ span span_of(const gargs & A, int s, int len, int rows) {
    const int * ctl = A.ctl + 4 * s; const bool on = A.ctl && s < A.slots && !A.window && ctl[0];
    span S; S.sel = on ? ctl[1] / TILE : 0; S.first = (on ? ctl[2] : oldest(A, len, rows)) / TILE; S.at = on ? (long long) ctl[3] * A.room : 0;
    S.tiles = S.sel + (len + TILE - 1) / TILE - S.first; return S;
}
// segment s of them; the return value: segments in use
__device__ __forceinline__ int seg_of(const span & S, int segs, int s, int & t0, int & t1) {
    const int per = max((S.tiles + segs - 1) / segs, 8);
    t0 = min(s * per, S.tiles); t1 = min(t0 + per, S.tiles);
    return (S.tiles + per - 1) / per;
}
struct tile_regs { uint4 k, v; float ks, vs, bias; };
__device__ __forceinline__ void fetch(const gargs & A, const span & S, const int * tab, int h, int u, tile_regs & r) {
    const int i = threadIdx.x;
    if (u < S.sel) {
        const long long row = S.at + u * TILE + (i >> 3); const int8_t * p = A.sel + row * SEL_BYTES;
        const uint32_t * k = (const uint32_t *)(p + (i & 7) * 16), * v = (const uint32_t *)(p + DIM + 4 + (i & 7) * 16);
        r.k = make_uint4(k[0], k[1], k[2], k[3]); r.v = make_uint4(v[0], v[1], v[2], v[3]);
        r.ks = *(const float *)(p + DIM); r.vs = *(const float *)(p + 2 * DIM + 4); r.bias = A.sel_bias[row]; return;
    }
    const int cell = (S.first + u - S.sel) * TILE + (i >> 3), b = tab[cell / A.bs], sl = cell % A.bs;
    const long long o = b * A.kb + sl * A.kslot + h * A.khead + (i & 7) * 16, so = b * A.sb + sl * A.sslot + h * A.shead;
    const uint2 * kp = (const uint2 *)(A.k + o), * vp = (const uint2 *)(A.v + o);
    const uint2 k0 = kp[0], k1 = kp[1]; r.k = make_uint4(k0.x, k0.y, k1.x, k1.y);
    // V starts 132 bytes after K: aligned to 4 only
    const uint32_t * w = (const uint32_t *) vp; r.v = make_uint4(w[0], w[1], w[2], w[3]);
    r.ks = A.ks[so]; r.vs = A.vs[so]; r.bias = 0;
}
__device__ __forceinline__ void commit(const tile_regs & r, uint32_t (*sk)[DIM / 2], uint16_t (*sv)[TILE + 2], float * sb) {
    const int i = threadIdx.x, row = i >> 3, d = (i & 7) * 16;
    if (d == 0) sb[row] = r.bias;
    const uint32_t kw[4] = {r.k.x, r.k.y, r.k.z, r.k.w}, vw[4] = {r.v.x, r.v.y, r.v.z, r.v.w};
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        sk[row][d / 2 + 2 * j]     = pack((int8_t) kw[j] * r.ks, (int8_t)(kw[j] >> 8) * r.ks);
        sk[row][d / 2 + 2 * j + 1] = pack((int8_t)(kw[j] >> 16) * r.ks, (int8_t)(kw[j] >> 24) * r.ks);
        const uint32_t a = pack((int8_t) vw[j] * r.vs, (int8_t)(vw[j] >> 8) * r.vs), b = pack((int8_t)(vw[j] >> 16) * r.vs, (int8_t)(vw[j] >> 24) * r.vs);
        sv[d + 4 * j][row] = a; sv[d + 4 * j + 1][row] = a >> 16; sv[d + 4 * j + 2][row] = b; sv[d + 4 * j + 3][row] = b >> 16;
    }
}

__global__ void __launch_bounds__(256, 1) g_partial(const gargs A) {
    __shared__ uint32_t sk[2][TILE][DIM / 2];
    __shared__ __align__(4) uint16_t sv[2][DIM][TILE + 2];
    __shared__ float sb[2][TILE];
    const int seg = blockIdx.x, group = blockIdx.y, h = blockIdx.z, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    // the rows of this block: a sequence's rows in groups of 8 (groups are numbered over all sequences)
    int s = 0, gr = group;
    for (; s < A.seqs; s++) { const int n = (A.starts[s + 1] - A.starts[s] + ROWS - 1) / ROWS; if (gr < n) break; gr -= n; }
    if (s == A.seqs) return;
    const int len = A.lens[s], rows = A.starts[s + 1] - A.starts[s], r = gr * ROWS + warp, row = A.starts[s] + r;
    const bool live = r < rows;
    const int end = len - rows + r + 1;            // cells this row may see
    const int from = A.window ? max(0, end - A.window) : 0;
    const span S = span_of(A, s, len, rows);
    int t0, t1; seg_of(S, A.segs, seg, t0, t1);
    const int * tab = A.table + s * A.tstride;
    float * P = live ? A.part + (((long long) row * A.kv_heads + h) * A.segs + seg) * PART : nullptr;
    if (t0 >= t1) { if (live && lane < HEADS) { P[lane] = -INFINITY; P[HEADS + lane] = 0; } return; }
    uint32_t qa[8][4];
    const uint16_t * q = A.q + (long long)(live ? row : 0) * A.q_row + (long long) h * HEADS * A.q_head;
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        const int d = j * 16 + 2 * t; const uint16_t * a = q + g * A.q_head + d, * b = q + (g + 8) * A.q_head + d;
        qa[j][0] = pack(bf(a[0]), bf(a[1])); qa[j][1] = pack(bf(b[0]), bf(b[1])); qa[j][2] = pack(bf(a[8]), bf(a[9])); qa[j][3] = pack(bf(b[8]), bf(b[9]));
    }
    float acc[16][4] = {}, top[2] = {-INFINITY, -INFINITY}, sum[2] = {};
    tile_regs next; fetch(A, S, tab, h, t0, next); commit(next, sk[0], sv[0], sb[0]);
    if (t0 + 1 < t1) fetch(A, S, tab, h, t0 + 1, next);
    for (int tile = t0; tile < t1; tile++) {
        const int b = (tile - t0) & 1;
        __syncthreads();
        if (tile + 1 < t1) commit(next, sk[b ^ 1], sv[b ^ 1], sb[b ^ 1]);
        if (tile + 2 < t1) fetch(A, S, tab, h, tile + 2, next);
        const bool sel = tile < S.sel;
        const int cell = (S.first + tile - S.sel) * TILE;
        if (!live || (!sel && (cell >= end || cell + TILE <= from))) continue;
        float sc[4][4] = {};
        #pragma unroll
        for (int n = 0; n < 4; n++) {
            const uint32_t * kr = sk[b][n * 8 + g];
            #pragma unroll
            for (int j = 0; j < 8; j++) mma(sc[n], qa[j], kr[j * 8 + t], kr[j * 8 + t + 4]);
        }
        float m0 = top[0], m1 = top[1];
        const bool edge = !sel && (cell + TILE > end || cell < from);
        #pragma unroll
        for (int n = 0; n < 4; n++) {
            const int c = cell + n * 8 + 2 * t;
            #pragma unroll
            for (int j = 0; j < 4; j++) { sc[n][j] *= A.scale; if (sel) sc[n][j] += sb[b][n * 8 + 2 * t + (j & 1)]; if (edge && (c + (j & 1) >= end || c + (j & 1) < from)) sc[n][j] = -INFINITY; }
            m0 = fmaxf(m0, fmaxf(sc[n][0], sc[n][1])); m1 = fmaxf(m1, fmaxf(sc[n][2], sc[n][3]));
        }
        #pragma unroll
        for (int x = 1; x < 4; x <<= 1) { m0 = fmaxf(m0, __shfl_xor_sync(~0u, m0, x)); m1 = fmaxf(m1, __shfl_xor_sync(~0u, m1, x)); }
        // a row that has seen nothing yet: top is the same in all its lanes, sum is not
        const float f0 = top[0] == -INFINITY ? 0 : __expf(top[0] - m0), f1 = top[1] == -INFINITY ? 0 : __expf(top[1] - m1);
        float s0 = 0, s1 = 0; uint32_t pa[2][4];
        #pragma unroll
        for (int n = 0; n < 4; n++) {
            const float a = __expf(sc[n][0] - m0), c = __expf(sc[n][1] - m0), d = __expf(sc[n][2] - m1), e = __expf(sc[n][3] - m1);
            s0 += a + c; s1 += d + e;
            pa[n >> 1][(n & 1) * 2] = pack(a, c); pa[n >> 1][(n & 1) * 2 + 1] = pack(d, e);
        }
        sum[0] = sum[0] * f0 + s0; sum[1] = sum[1] * f1 + s1; top[0] = m0; top[1] = m1;
        #pragma unroll
        for (int n = 0; n < 16; n++) {
            acc[n][0] *= f0; acc[n][1] *= f0; acc[n][2] *= f1; acc[n][3] *= f1;
            const uint32_t * vr = (const uint32_t *) sv[b][n * 8 + g];
            mma(acc[n], pa[0], vr[t], vr[t + 4]); mma(acc[n], pa[1], vr[t + 8], vr[t + 12]);
        }
    }
    if (!live) return;
    #pragma unroll
    for (int x = 1; x < 4; x <<= 1) { sum[0] += __shfl_xor_sync(~0u, sum[0], x); sum[1] += __shfl_xor_sync(~0u, sum[1], x); }
    if (t == 0) { P[g] = top[0]; P[g + 8] = top[1]; P[HEADS + g] = sum[0]; P[HEADS + g + 8] = sum[1]; }
    #pragma unroll
    for (int n = 0; n < 16; n++) {
        float2 * a = (float2 *)(P + 2 * HEADS + g * DIM + n * 8 + 2 * t), * b = (float2 *)(P + 2 * HEADS + (g + 8) * DIM + n * 8 + 2 * t);
        *a = make_float2(acc[n][0], acc[n][1]); *b = make_float2(acc[n][2], acc[n][3]);
    }
}

// a block: one row and key head; a thread: 8 dimensions of a query head
__global__ void __launch_bounds__(256) g_reduce(const gargs A) {
    const int row = blockIdx.x, h = blockIdx.y, a = threadIdx.x >> 4, d = (threadIdx.x & 15) * 8;
    if (row >= A.starts[A.seqs]) return;
    const float * P = A.part + ((long long) row * A.kv_heads + h) * A.segs * PART;
    int q = 0, t0, t1; while (row >= A.starts[q + 1]) q++;
    if (A.q_save && q < A.slots && row - A.starts[q] < Q_SAVE) {
        const uint16_t * from = A.q + (long long) row * A.q_row + (long long)(h * HEADS + a) * A.q_head + d;
        for (int j = 0; j < 8; j++) A.q_save[(((long long) q * Q_SAVE + row - A.starts[q]) * HEADS + a) * DIM + d + j] = from[j];
    }
    const int used = seg_of(span_of(A, q, A.lens[q], A.starts[q + 1] - A.starts[q]), A.segs, 0, t0, t1);
    float top = -INFINITY, sum = 0, x[8] = {};
    for (int s = 0; s < used; s++) top = fmaxf(top, P[(long long) s * PART + a]);
    for (int s = 0; s < used; s++) {
        const float * p = P + (long long) s * PART; const float n = p[HEADS + a];
        if (n == 0) continue;
        const float w = __expf(p[a] - top); sum += w * n;
        const float4 * y = (const float4 *)(p + 2 * HEADS + a * DIM + d); const float4 y0 = y[0], y1 = y[1];
        x[0] += w * y0.x; x[1] += w * y0.y; x[2] += w * y0.z; x[3] += w * y0.w; x[4] += w * y1.x; x[5] += w * y1.y; x[6] += w * y1.z; x[7] += w * y1.w;
    }
    uint16_t * o = A.out + (long long) row * A.o_row + (long long)(h * HEADS + a) * A.o_head + d;
    for (int j = 0; j < 8; j++) o[j] = to_bf(x[j] / sum);
}

// cells [lo, lo + n) of one sequence, keys and values, as bf16 rows [n][kv_heads][128]
__global__ void g_dequant(const gargs A, uint16_t * ko, uint16_t * vo, int lo, int n) {
    for (long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x; i < (long long) n * A.kv_heads * 32; i += (long long) gridDim.x * blockDim.x) {
        const int d = (int)(i & 31) * 4, h = (int)((i >> 5) % A.kv_heads), r = (int)((i >> 5) / A.kv_heads), cell = lo + r, b = A.table[cell / A.bs], sl = cell % A.bs;
        const long long o = b * A.kb + sl * A.kslot + h * A.khead + d, so = b * A.sb + sl * A.sslot + h * A.shead, to = (i >> 5) * DIM + d;
        const uint32_t k = *(const uint32_t *)(A.k + o), v = *(const uint32_t *)(A.v + o);
        const float ks = A.ks[so], vs = A.vs[so];
        #define TWO(w, s, at) ((uint32_t) to_bf((int8_t)((w) >> (at)) * s) | (uint32_t) to_bf((int8_t)((w) >> (at + 8)) * s) << 16)
        *(uint2 *)(ko + to) = make_uint2(TWO(k, ks, 0), TWO(k, ks, 16));
        *(uint2 *)(vo + to) = make_uint2(TWO(v, vs, 0), TWO(v, vs, 16));
    }
}
extern "C" int g_expand(const gargs * A, void * ko, void * vo, int lo, int n, void * stream) {
    g_dequant<<<2048, 256, 0, (cudaStream_t) stream>>>(*A, (uint16_t *) ko, (uint16_t *) vo, lo, n);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) fprintf(stderr, "g_expand: %s\n", cudaGetErrorString(e));
    return (int) e;
}
extern "C" long long g_part_floats(int rows, int kv_heads, int segs) { return (long long) rows * kv_heads * segs * PART; }
extern "C" int g_attention(const gargs * A, void * stream) {
    cudaStream_t st = (cudaStream_t) stream;
    const int groups = (A->rows + ROWS - 1) / ROWS + A->seqs - 1;
    g_partial<<<dim3(A->segs, groups, A->kv_heads), 256, 0, st>>>(*A);
    g_reduce<<<dim3(A->rows, A->kv_heads), 256, 0, st>>>(*A);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) fprintf(stderr, "g_attention: %s\n", cudaGetErrorString(e));
    return (int) e;
}

// HIA (hia.py): log-sum-exp of the logits of 256 queries over groups of `grp` keys, for chunks of `per` keys named by a list.
// A block: the queries of one piece (a warp: 32 of them) and SCAN_KEYS keys. Keys: int8 (the means, the cache) or bf16 (the cells).
#define SCAN_KEYS 256
struct sargs {
    const half * q;              // [pieces][256][128], times the scale
    const uint16_t * keys;       // [chunk][per][128]
    const float * bias;          // [chunk][per], or null
    const int * list;            // [lists][n] chunks; one list for all pieces or one each
    float * out;                 // [pieces][256][n * per / grp]
    int pieces, lists, n, per, grp, is_bf;
    // int8 keys instead of `keys`: the cells of a paged cache (per 64; one KV head) or, without a table, rows one after the other;
    // and how many of them if not all of the list
    const int8_t * k; const float * ks; const int * table; long long kb, kslot, sb, sslot; int bs, only;
};
__global__ void __launch_bounds__(256) g_scan(const sargs A) {
    __shared__ uint32_t sk[64][DIM / 2];
    __shared__ float sb[64];
    const int piece = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const long long total = A.only ? A.only : (long long) A.n * A.per; const int width = (int)(total / A.grp);
    const int * list = A.list + (A.lists > 1 ? (long long) piece * A.n : 0);
    uint32_t qa[2][8][4];
    #pragma unroll
    for (int u = 0; u < 2; u++) {
        const half * q = A.q + ((long long) piece * 256 + warp * 32 + u * 16) * DIM;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            const int d = j * 16 + 2 * t; const uint32_t * a = (const uint32_t *)(q + g * DIM + d), * b = (const uint32_t *)(q + (g + 8) * DIM + d);
            qa[u][j][0] = a[0]; qa[u][j][1] = b[0]; qa[u][j][2] = a[4]; qa[u][j][3] = b[4];
        }
    }
    for (int tile = 0; tile < SCAN_KEYS / 64; tile++) {
        const long long k0 = ((long long) blockIdx.y * (SCAN_KEYS / 64) + tile) * 64;
        if (k0 >= total) break;
        __syncthreads();
        const int r = threadIdx.x >> 2, d = (threadIdx.x & 3) * 32;
        if (k0 + r < total) {
            const int c = list[(k0 + r) / A.per], i = (int)((k0 + r) % A.per);
            if (A.k) {
                const int cell = c * A.per + i, b = A.table ? A.table[cell / A.bs] : 0, sl = A.table ? cell % A.bs : cell; const uint2 * p = (const uint2 *)(A.k + b * A.kb + sl * A.kslot + d);
                const float f = A.ks[b * A.sb + sl * A.sslot];
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    const uint2 x = p[j]; const uint32_t w[2] = {x.x, x.y};
                    #pragma unroll
                    for (int e = 0; e < 4; e++) { const uint32_t y = w[e >> 1] >> (16 * (e & 1)); sk[r][d / 2 + j * 4 + e] = pack((int8_t) y * f, (int8_t)(y >> 8) * f); }
                }
                if ((threadIdx.x & 3) == 0) sb[r] = A.bias ? A.bias[cell] : 0.0f;
            } else {
            const uint4 * p = (const uint4 *)(A.keys + ((long long) c * A.per + i) * DIM + d);
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                const uint4 x = p[j]; const uint32_t w[4] = {x.x, x.y, x.z, x.w};
                #pragma unroll
                for (int e = 0; e < 4; e++) sk[r][d / 2 + j * 4 + e] = A.is_bf ? pack(__uint_as_float(w[e] << 16), __uint_as_float(w[e] & 0xffff0000u)) : w[e];
            }
            if ((threadIdx.x & 3) == 0) sb[r] = A.bias ? A.bias[(long long) c * A.per + i] : 0.0f;
            }
        }
        __syncthreads();
        #pragma unroll                   // u must be a constant: qa in registers
        for (int u = 0; u < 2; u++) {
            float top[2];
            #pragma unroll 1
            for (int n = 0; n < 8; n++) {
                if (k0 + n * 8 >= total) break;
                float c[4] = {};
                const uint32_t * kr = sk[n * 8 + g];
                #pragma unroll
                for (int j = 0; j < 8; j++) mma(c, qa[u][j], kr[j * 8 + t], kr[j * 8 + t + 4]);
                const float b0 = sb[n * 8 + 2 * t], b1 = sb[n * 8 + 2 * t + 1];
                c[0] += b0; c[1] += b1; c[2] += b0; c[3] += b1;
                float m0 = fmaxf(c[0], c[1]), m1 = fmaxf(c[2], c[3]);
                #pragma unroll
                for (int x = 1; x < 4; x <<= 1) { m0 = fmaxf(m0, __shfl_xor_sync(~0u, m0, x)); m1 = fmaxf(m1, __shfl_xor_sync(~0u, m1, x)); }
                float s0 = __expf(c[0] - m0) + __expf(c[1] - m0), s1 = __expf(c[2] - m1) + __expf(c[3] - m1);
                #pragma unroll
                for (int x = 1; x < 4; x <<= 1) { s0 += __shfl_xor_sync(~0u, s0, x); s1 += __shfl_xor_sync(~0u, s1, x); }
                float l0 = m0 == -INFINITY ? m0 : m0 + __logf(s0), l1 = m1 == -INFINITY ? m1 : m1 + __logf(s1);
                if (A.grp == 16) {       // two groups of 8 make one
                    if (!(n & 1)) { top[0] = l0; top[1] = l1; continue; }
                    const float h0 = fmaxf(l0, top[0]), h1 = fmaxf(l1, top[1]);
                    l0 = h0 == -INFINITY ? h0 : h0 + __logf(__expf(l0 - h0) + __expf(top[0] - h0)); l1 = h1 == -INFINITY ? h1 : h1 + __logf(__expf(l1 - h1) + __expf(top[1] - h1));
                }
                if (t == 0) {
                    float * o = A.out + ((long long) piece * 256 + warp * 32 + u * 16 + g) * width + (k0 + n * 8) / A.grp;
                    o[0] = l0; o[8ll * width] = l1;
                }
            }
        }
    }
}
extern "C" int g_scan_run(const sargs * A, void * stream) {
    g_scan<<<dim3(A->pieces, (unsigned)(((A->only ? A->only : (long long) A->n * A->per) + SCAN_KEYS - 1) / SCAN_KEYS)), 256, 0, (cudaStream_t) stream>>>(*A);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) fprintf(stderr, "g_scan: %s\n", cudaGetErrorString(e));
    return (int) e;
}
// The rows that each piece reads, one piece after the other: the means of all chunks, the chosen clusters of 8 cells, the cells
// from lo on. WIDE numbers per row: 128 and the bias, spread over the others.
#define WIDE 160
struct rargs {
    const int8_t * k, * v; const float * ks, * vs; const int * table;       // the cache, as in gargs, one KV head
    long long kb, kslot, sb, sslot;
    const int8_t * mean;         // [chunks][SEL_BYTES]: key, its scale, value, its scale
    const float * bias;          // [pieces][chunks], for one of the added dimensions
    const long long * clusters;  // [pieces][R]
    const int * at;              // [pieces + 1] first row of each piece
    uint16_t * ko, * vo;
    int pieces, chunks, R, lo, total, bs;
};
__global__ void g_rows(const rargs A) {
    for (long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x; i < (long long) A.total * (WIDE / 4); i += (long long) gridDim.x * blockDim.x) {
        const int row = (int)(i / (WIDE / 4)), d = (int)(i % (WIDE / 4)) * 4; int p = 0; while (row >= A.at[p + 1]) p++;
        const int r = row - A.at[p]; uint2 k = {0, 0}, v = {0, 0};
        if (r < A.chunks) {
            if (d < DIM) {
                const int8_t * m = A.mean + (long long) r * SEL_BYTES, * a = m + d, * b = m + DIM + 4 + d;
                const float s = *(const float *)(m + DIM), t = *(const float *)(m + 2 * DIM + 4);
                k = make_uint2(to_bf(a[0] * s) | (uint32_t) to_bf(a[1] * s) << 16, to_bf(a[2] * s) | (uint32_t) to_bf(a[3] * s) << 16);
                v = make_uint2(to_bf(b[0] * t) | (uint32_t) to_bf(b[1] * t) << 16, to_bf(b[2] * t) | (uint32_t) to_bf(b[3] * t) << 16);
            } else { const uint32_t b = to_bf(A.bias[(long long) p * A.chunks + r]); k.x = k.y = b | b << 16; }
        } else if (d < DIM) {
            const int c = r - A.chunks; const long long cell = c < A.R * 8 ? A.clusters[(long long) p * A.R + c / 8] * 8 + c % 8 : A.lo + (c - A.R * 8);
            const int b = A.table[cell / A.bs], sl = (int)(cell % A.bs); const float s = A.ks[b * A.sb + sl * A.sslot], t = A.vs[b * A.sb + sl * A.sslot];
            const uint32_t x = *(const uint32_t *)(A.k + b * A.kb + sl * A.kslot + d), y = *(const uint32_t *)(A.v + b * A.kb + sl * A.kslot + d);
            k = make_uint2(TWO(x, s, 0), TWO(x, s, 16)); v = make_uint2(TWO(y, t, 0), TWO(y, t, 16));
        }
        *(uint2 *)(A.ko + (long long) row * WIDE + d) = k; *(uint2 *)(A.vo + (long long) row * WIDE + d) = v;
    }
}
extern "C" int g_rows_run(const rargs * A, void * stream) {
    g_rows<<<4096, 256, 0, (cudaStream_t) stream>>>(*A);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) fprintf(stderr, "g_rows: %s\n", cudaGetErrorString(e));
    return (int) e;
}

// The selection of a layer (hia_gen.py): the means of all chunks of 64 cells as int8 rows, then the cells of the chosen clusters
// as they are in the cache, then empty rows up to a whole tile. One warp per row
struct selargs {
    const int8_t * k, * v; const float * ks, * vs; const int * table;       // the cache, as in gargs, one KV head
    const int8_t * mean; float * left;                                      // [chunks] rows as in sel; [chunks]: cells that a mean stands for
    const long long * open, * read;                                         // [O] chunks; [R] clusters, counted over the open chunks
    float * mass, * z; const float * w; int * ctl; int O;
    int8_t * sel; float * bias;
    long long kb, kslot, sb, sslot;
    int bs, chunks, R, rows;
};
__global__ void g_sel(const selargs A) {
    const int l = threadIdx.x & 31;
    for (int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); r < A.rows; r += gridDim.x * (blockDim.x >> 5)) {
        int8_t * to = A.sel + (long long) r * SEL_BYTES; const int c = r - A.chunks;
        if (c < 0) {
            const uint32_t * m = (const uint32_t *)(A.mean + (long long) r * SEL_BYTES);
            ((uint32_t *) to)[l] = m[l]; ((uint32_t *) to)[l + 33] = m[l + 33]; if (l == 0) { ((uint32_t *) to)[32] = m[32]; ((uint32_t *) to)[65] = m[65]; }
            if (l == 0) A.bias[r] = A.left[r] > 0 ? logf(A.left[r]) : -1e30f;
        } else if (c < A.R * 8) {
            const long long u = A.read[c / 8], cell = A.open[u / 8] * 64 + u % 8 * 8 + c % 8; const int b = A.table[cell / A.bs], sl = (int)(cell % A.bs);
            ((uint32_t *) to)[l] = ((const uint32_t *)(A.k + b * A.kb + sl * A.kslot))[l];
            ((uint32_t *)(to + DIM + 4))[l] = ((const uint32_t *)(A.v + b * A.kb + sl * A.kslot))[l];
            if (l == 0) { *(float *)(to + DIM) = A.ks[b * A.sb + sl * A.sslot]; *(float *)(to + 2 * DIM + 4) = A.vs[b * A.sb + sl * A.sslot]; A.bias[r] = 0; }
        } else {
            ((uint32_t *) to)[l] = 0; ((uint32_t *)(to + DIM + 4))[l] = 0;
            if (l == 0) { *(float *)(to + DIM) = 0; *(float *)(to + 2 * DIM + 4) = 0; A.bias[r] = -1e30f; }
        }
    }
}
// x [256][n]: log-sum-exp of each row joined to z; then the sum over the rows of w * exp(x - z) for each column
__global__ void g_lse(const float * x, int n, float * z, bool first) {
    __shared__ float part[8]; const float * r = x + (long long) blockIdx.x * n; float top = -INFINITY, sum = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) top = fmaxf(top, r[i]);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, warps = blockDim.x >> 5;
    #pragma unroll
    for (int i = 1; i < 32; i <<= 1) top = fmaxf(top, __shfl_xor_sync(~0u, top, i));
    if (lane == 0) part[warp] = top;
    __syncthreads(); for (int i = 0; i < warps; i++) top = fmaxf(top, part[i]);
    if (!first) top = fmaxf(top, z[blockIdx.x]);
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) sum += __expf(r[i] - top);
    #pragma unroll
    for (int i = 1; i < 32; i <<= 1) sum += __shfl_xor_sync(~0u, sum, i);
    if (lane == 0) part[warp] = sum;
    __syncthreads();
    if (threadIdx.x == 0) { sum = first ? 0 : __expf(z[blockIdx.x] - top); for (int i = 0; i < warps; i++) sum += part[i]; z[blockIdx.x] = top + __logf(sum); }
}
__global__ void g_mass(const float * x, int n, const float * z, const float * w, float * m) {
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < n; c += gridDim.x * blockDim.x) {
        float s = 0; for (int q = 0; q < 256; q++) s += w[q] * __expf(x[(long long) q * n + c] - z[q]);
        m[c] = s;
    }
}
__global__ void g_left(const selargs A) { for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < A.chunks; i += gridDim.x * blockDim.x) A.left[i] = 64.0f; }
__global__ void g_take(const selargs A) { for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < A.R; i += gridDim.x * blockDim.x) atomicAdd(A.left + A.open[A.read[i] / 8], -8.0f); }
__global__ void g_ctl(int * ctl, int rows, int lo) { ctl[1] = rows; ctl[2] = lo; ctl[0] = 1; }
static int done(const char * what) {
    const cudaError_t e = cudaGetLastError(); if (e != cudaSuccess) fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); return (int) e;
}
static void scan(const sargs & S, cudaStream_t st) {
    g_scan<<<dim3(1, (unsigned)(((S.only ? S.only : (long long) S.n * S.per) + SCAN_KEYS - 1) / SCAN_KEYS)), 256, 0, st>>>(S);
}
// step 1: M scans the means, T (or null) the cells after the last whole chunk; the weight of each chunk goes to A.mass
extern "C" int g_choose_open(const sargs * M, const sargs * T, const selargs * A, void * stream) {
    cudaStream_t st = (cudaStream_t) stream; const int n = M->n * M->per / M->grp;
    scan(*M, st); g_lse<<<256, 256, 0, st>>>(M->out, n, A->z, true);
    if (T) { scan(*T, st); g_lse<<<256, 256, 0, st>>>(T->out, T->only / T->grp, A->z, false); }
    g_mass<<<256, 64, 0, st>>>(M->out, n, A->z, A->w, A->mass); return done("g_choose_open");
}
// step 2: the weight of each cluster of the open chunks. step 3: the table of the layer
extern "C" int g_choose_read(const sargs * O, const selargs * A, void * stream) {
    cudaStream_t st = (cudaStream_t) stream; const int n = O->n * O->per / O->grp;
    scan(*O, st); g_lse<<<256, 256, 0, st>>>(O->out, n, A->z, false); g_mass<<<256, 64, 0, st>>>(O->out, n, A->z, A->w, A->mass); return done("g_choose_read");
}
extern "C" int g_choose_put(const selargs * A, int lo, void * stream) {
    cudaStream_t st = (cudaStream_t) stream;
    g_left<<<32, 256, 0, st>>>(*A); g_take<<<32, 256, 0, st>>>(*A); g_sel<<<1024, 256, 0, st>>>(*A); g_ctl<<<1, 1, 0, st>>>(A->ctl, A->rows, lo); return done("g_choose_put");
}

// The pool of chunks in VRAM for blocks in RAM (hia.py, Pool.fetch): which are there, which must go, where the kernels find each
struct fetchargs {
    const long long * chunks; const int * table;              // [O] different chunks of the text; its blocks
    long long * where, * owner, * used;                       // slot of a chunk of the cache or -1; [n]: chunk in a slot or -1, time of its last use
    int * out, * list, * count;                               // place of each chunk for the kernels, by chunk of the text; [2][O] slots to fill and their chunks; how many
    char * mem; long long stride, clock;                      // the cache, bytes from block to block; time of this load
    int O, n, per, first, start, step0, step1;                // chunks in a block; first block in RAM; first chunk of the pool; units from block to block, chunk to chunk
    int blocks, half;                                         // from this number on: blocks in planes (hia_planes.py); bytes of a plane
    const int * place;                                        // where their planes are: upper and lower bits of the values, then of the keys, in planes from the start of the cache; -1: dropped
};
#define AGES 256
// one block. Slots in use for longest are taken first; those of this load, held and lent ones (their time is not in the past) never
__global__ void g_fetch(const fetchargs A) {
    __shared__ int hist[AGES], miss, last, need, part, taken;
    const int me = threadIdx.x, all = blockDim.x; const long long lo = (long long) A.first * A.per;
    for (int i = me; i < AGES; i += all) hist[i] = 0;
    if (me == 0) miss = part = taken = 0;
    __syncthreads();
    for (int i = me; i < A.O; i += all) {
        const long long x = A.chunks[i], c = (long long) A.table[x / A.per] * A.per + x % A.per; if (c < lo) continue;
        const long long s = A.where[c];
        if (s >= 0) { if (A.used[s] < A.clock) A.used[s] = A.clock; } else A.list[A.O + atomicAdd(&miss, 1)] = (int) c;
    }
    __syncthreads();
    #define AGE(s) (A.used[s] >= A.clock ? -1 : (int) min(A.clock - A.used[s], (long long) AGES) - 1)
    for (int s = me; s < A.n; s += all) { const int g = AGE(s); if (g >= 0) atomicAdd(hist + g, 1); }
    __syncthreads();
    if (me == 0) { int g = AGES, left = miss; while (left > 0 && g > 0) left -= hist[--g]; last = g; need = left + (g < AGES ? hist[g] : 0); *A.count = miss; }
    __syncthreads();
    for (int s = me; s < A.n; s += all) {
        const int g = AGE(s); if (g < last || (g == last && atomicAdd(&part, 1) >= need)) continue;
        const int r = atomicAdd(&taken, 1); const long long c = A.list[A.O + r], old = A.owner[s];
        if (old >= 0) A.where[old] = -1;
        A.where[c] = s; A.owner[s] = c; A.used[s] = A.clock; A.list[r] = s;
    }
    #undef AGE
    __syncthreads();
    for (int i = me; i < A.O; i += all) {
        const long long x = A.chunks[i]; long long c = (long long) A.table[x / A.per] * A.per + x % A.per; if (c >= lo) c = A.start + A.where[c];
        A.out[x] = (int)(c / A.per * A.step0 + c % A.per * A.step1);
    }
}
// one block per chunk that was missing
__global__ void g_fill(const fetchargs A) {
    const int i = blockIdx.x; if (i >= *A.count) return;
    const int to = A.start + A.list[i], from = A.list[A.O + i]; constexpr int bytes = 64 * 264;
    float4 * y = (float4 *)(A.mem + to / A.per * A.stride + (long long)(to % A.per) * bytes);
    if (from / A.per >= A.blocks) {                          // in planes: as split() and join() in hia_planes.py, then int8 with one scale per row
        __shared__ uint4 par[2][32]; const int t = threadIdx.x, kv = t & 1; const int * at = A.place + 4 * (from / A.per - A.blocks) + (kv ? 0 : 2);
        const auto plane = [&](int n) { return A.mem + (long long)(n >> 2) * A.stride + (long long)(n & 3) * A.half; };
        const char * hi = plane(at[0]) , * low = at[1] < 0 ? nullptr : plane(at[1]); const int c = from % A.per;
        if (t < 64) par[kv][t >> 1] = ((const uint4 *)(hi + A.per * 4096 + c * 512))[t >> 1];
        __syncthreads();
        if (t >= 128) return;
        const __half * lo = (const __half *) par[kv], * step = lo + 128; uint32_t code[2][16]; float top = 0;
        for (int i = 0; i < 4; i++) {
            const uint4 w = ((const uint4 *)(hi + c * 4096))[(t >> 1) * 4 + i], l = low ? ((const uint4 *)(low + c * 4096))[(t >> 1) * 4 + i] : make_uint4(0, 0, 0, 0);
            code[0][4 * i] = w.x; code[0][4 * i + 1] = w.y; code[0][4 * i + 2] = w.z; code[0][4 * i + 3] = w.w; code[1][4 * i] = l.x; code[1][4 * i + 1] = l.y; code[1][4 * i + 2] = l.z; code[1][4 * i + 3] = l.w;
        }
        #define HALF(u, d) (code[u][(d) >> 3] >> 4 * ((d) & 7) & 15)
        #define VALUE(d) __fadd_rn(__fmul_rn(HALF(0, d) * 16 + (low ? (float) HALF(1, d) : 7.5f), __half2float(step[d])), __half2float(lo[d]))    // two roundings, as there
        for (int d = 0; d < 128; d++) top = fmaxf(top, fabsf(VALUE(d)));
        const float s = fmaxf(top, 1e-20f) * (1.0f / 127);          // as PyTorch divides by a constant
        uint32_t * out = (uint32_t *)((char *) y + (t >> 1) * 264 + kv * 132);
        for (int d = 0; d < 128; d += 4) { uint32_t w = 0; for (int e = 0; e < 4; e++) w |= (uint32_t)((int) rintf(VALUE(d + e) / s) & 255) << 8 * e; out[d >> 2] = w; }
        #undef VALUE
        #undef HALF
        *(float *)(out + 32) = s; return;
    }
    const float4 * x = (const float4 *)(A.mem + from / A.per * A.stride + (long long)(from % A.per) * bytes);
    for (int j = threadIdx.x; j < bytes / 16; j += blockDim.x) y[j] = x[j];
}
extern "C" int g_pool_fetch(const fetchargs * A, void * stream) {
    cudaStream_t st = (cudaStream_t) stream; g_fetch<<<1, 256, 0, st>>>(*A); g_fill<<<A->O, 132, 0, st>>>(*A); return done("g_pool_fetch");
}

// only the copies: `list` and `count` are given
extern "C" int g_pool_fill(const fetchargs * A, void * stream) { g_fill<<<A->O, 132, 0, (cudaStream_t) stream>>>(*A); return done("g_pool_fill"); }
