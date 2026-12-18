// The part of indexed attention that depends on HA_Q, the query heads per key head. The includer defines HA_Q and
// includes this file inside a namespace of its own, once per HA_Q it needs.
#if !defined(HA_Q) || HA_Q < 1 || HA_Q > HA_QLIM
#error "define HA_Q (1..HA_QLIM) before including hiattn/shape.cuh"
#endif


template <bool SPREAD>
static __global__ void ha_bounds(const float * q, const float * lo, const float * hi, const int * lists, const ha_lay * lay, int lv,
                          float * logits, int H, int kmax, long long cap, int xmax, float scale, float spread) {
    const int X = lay->X[lv];
    const ha_ids ids = ha_ids_of(*lay, lists, lv, H, kmax);
    // one warp per node: the lanes hold 4 dimensions each, so the queries stay in registers
    const int lane = threadIdx.x & 31, warps = blockDim.x >> 5;
    float qv[HA_Q][4];
    int head = -1;
    for (int i = blockIdx.x * warps + (threadIdx.x >> 5); i < H * X; i += gridDim.x * warps) {
        const int h = i / X, x = i % X;
        if (h != head) {
            head = h;
            for (int a = 0; a < HA_Q; a++) {
                const float4 v = *(const float4 *)(q + (h * HA_Q + a) * 128 + lane * 4);
                qv[a][0] = v.x; qv[a][1] = v.y; qv[a][2] = v.z; qv[a][3] = v.w;
            }
        }
        const long long at = (h * cap + ids.at(h, x)) * 128 + lane * 4;
        const float4 low = *(const float4 *)(lo + at), top = *(const float4 *)(hi + at);
#pragma unroll
        for (int a = 0; a < HA_Q; a++) {
            float d, s = 0;
            if (SPREAD) {
                d = qv[a][0] * low.x + qv[a][1] * low.y + qv[a][2] * low.z + qv[a][3] * low.w;
                s = qv[a][0] * qv[a][0] * top.x + qv[a][1] * qv[a][1] * top.y + qv[a][2] * qv[a][2] * top.z + qv[a][3] * qv[a][3] * top.w;
            } else d = fmaxf(qv[a][0], 0) * top.x + fminf(qv[a][0], 0) * low.x + fmaxf(qv[a][1], 0) * top.y + fminf(qv[a][1], 0) * low.y
                    + fmaxf(qv[a][2], 0) * top.z + fminf(qv[a][2], 0) * low.z + fmaxf(qv[a][3], 0) * top.w + fminf(qv[a][3], 0) * low.w;
#pragma unroll
            for (int step = 1; step < 32; step <<= 1) d += HA_SWAP(d, step);
            if (SPREAD) {
                for (int step = 1; step < 32; step <<= 1) s += HA_SWAP(s, step);
                d += spread * sqrtf(s);
            }
            if (lane == 0) logits[(h * HA_Q + a) * xmax + x] = d * scale;
        }
    }
}

// Fragments of mma m16n8k16 for 16 keys (rows) and the queries: a dot product does not depend on the order of the
// dimensions, so step `it` takes, for lane g*4+t, the dimensions 32*t + 4*it + 0..3 of key row g, of key row g + 8 and of
// query g. A lane then reads the dimensions 32*t..32*t+31 of a row, which are one block of a q8_0 row.
__device__ __forceinline__ void ha_query_frag(const float * q, int g, int t, uint32_t (* b)[2]) {
#pragma unroll
    for (int it = 0; it < 8; it++) {
        const float4 v = g < HA_Q ? *(const float4 *)(q + g * 128 + 32 * t + 4 * it) : make_float4(0, 0, 0, 0);
        const half2 lo = __floats2half2_rn(v.x, v.y), hi = __floats2half2_rn(v.z, v.w);
        b[it][0] = *(const uint32_t *) &lo;
        b[it][1] = *(const uint32_t *) &hi;
    }
}

// one warp per pair of clusters (16 keys): the scores of 16 keys for the 8 queries (7 and a zero one) are one tensor core
// product per 16 dimensions, mma m16n8k16. A warp takes several pairs of one key head and loads the keys of the next pair
// before it multiplies the current one, so that the wait for memory does not depend on how the compiler orders the code.
#define HA_SCAN_ITEMS 2
// lv: the level of the candidates; HA_C: clusters of K, 0: chunks, with their rows of ha_sub_one as K
// PARTS: a candidate has 8 rows (0) or 16 * PARTS (1 or 2), then a pair is a part of one candidate
template <int PARTS>
static __global__ void ha_scan(const float * q, const ha_rows K, const int * lists, const ha_lay * lay, int lv, float * logits, int H, int kmax,
                        int xmax, float scale) {
    const int X = lay->X[lv];
    const ha_ids ids = ha_ids_of(*lay, lists, lv, H, kmax);
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, pairs = PARTS ? X * PARTS : (X + 1) / 2;
    const int groups = (pairs + HA_SCAN_ITEMS - 1) / HA_SCAN_ITEMS;
    const int w = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (w >= H * groups) return;
    const int h = w / groups, p0 = (w % groups) * HA_SCAN_ITEMS, p1 = min(pairs, p0 + HA_SCAN_ITEMS);
    uint32_t b[8][2];
    ha_query_frag(q + h * HA_Q * 128, g, t, b);
    auto keys = [&](int p, uint32_t (* a)[4]) {
        const int x = PARTS ? p / (PARTS ? PARTS : 1) : 2 * p, other = x + 1 < X ? x + 1 : x;
        const long long first = PARTS ? ((long long) ids.at(h, x) * PARTS + p % (PARTS ? PARTS : 1)) * 16 : (long long) ids.at(h, x) * HA_CLUSTER;
        ha_key_frag(ha_cell(K, h, first + g), ha_cell(K, h, PARTS ? first + 8 + g : (long long) ids.at(h, other) * HA_CLUSTER + g), t, a);
    };
    uint32_t a[8][4], next[8][4];
    keys(p0, a);
    float m0 = -INFINITY, m1 = -INFINITY;            // PARTS: the best of the candidate's parts so far
    for (int p = p0; p < p1; p++) {
        if (p + 1 < p1) keys(p + 1, next);
        float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#pragma unroll
        for (int it = 0; it < 8; it++) HA_MMA(c0, c1, c2, c3, a[it][0], a[it][1], a[it][2], a[it][3], b[it][0], b[it][1]);
        // the best key of each cluster: over the 8 rows g, which are 4 lanes apart
#pragma unroll
        for (int step = 4; step < 32; step <<= 1) {
            c0 = fmaxf(c0, __shfl_xor_sync(0xffffffffu, c0, step));
            c1 = fmaxf(c1, __shfl_xor_sync(0xffffffffu, c1, step));
            c2 = fmaxf(c2, __shfl_xor_sync(0xffffffffu, c2, step));
            c3 = fmaxf(c3, __shfl_xor_sync(0xffffffffu, c3, step));
        }
        const int x = 2 * p;
        const int n = 2 * t;                            // heads n and n + 1
        if (PARTS) {
            m0 = fmaxf(m0, fmaxf(c0, c2));
            m1 = fmaxf(m1, fmaxf(c1, c3));
            if ((p + 1) % (PARTS ? PARTS : 1) == 0) {
                if (g == 0 && n < HA_Q) {
                    logits[(h * HA_Q + n) * xmax + p / (PARTS ? PARTS : 1)] = m0 * scale;
                    if (n + 1 < HA_Q) logits[(h * HA_Q + n + 1) * xmax + p / (PARTS ? PARTS : 1)] = m1 * scale;
                }
                m0 = m1 = -INFINITY;
            }
        } else if (g == 0 && n < HA_Q) {                       // the product has 8 columns: past HA_Q are the next key head's rows
            logits[(h * HA_Q + n) * xmax + x] = c0 * scale;
            if (n + 1 < HA_Q) logits[(h * HA_Q + n + 1) * xmax + x] = c1 * scale;
            if (x + 1 < X) {
                logits[(h * HA_Q + n) * xmax + x + 1] = c2 * scale;
                if (n + 1 < HA_Q) logits[(h * HA_Q + n + 1) * xmax + x + 1] = c3 * scale;
            }
        }
#pragma unroll
        for (int it = 0; it < 8; it++)
#pragma unroll
            for (int e = 0; e < 4; e++) a[it][e] = next[it][e];
    }
}

// sum (or maximum) over the block of one value per query head, with one rendezvous for all of them
template <bool MAXIMUM>
__device__ __forceinline__ void ha_block_reduce(float * v, float (* shared)[HA_Q]) {
#pragma unroll
    for (int a = 0; a < HA_Q; a++)
#pragma unroll
        for (int step = 1; step < 32; step <<= 1) v[a] = MAXIMUM ? fmaxf(v[a], HA_SWAP(v[a], step)) : v[a] + HA_SWAP(v[a], step);
    if ((threadIdx.x & 31) == 0)
        for (int a = 0; a < HA_Q; a++) shared[threadIdx.x >> 5][a] = v[a];
    __syncthreads();
    const int warps = blockDim.x >> 5;
    if (threadIdx.x < HA_Q)                       // one thread per head combines the warps
        for (int i = 1; i < warps; i++)
            shared[0][threadIdx.x] = MAXIMUM ? fmaxf(shared[0][threadIdx.x], shared[i][threadIdx.x])
                                             : shared[0][threadIdx.x] + shared[i][threadIdx.x];
    __syncthreads();
    for (int a = 0; a < HA_Q; a++) v[a] = shared[0][a];
    __syncthreads();
}

static __global__ void ha_row_logits(const float * q, const ha_rows K, const int * rows, const float * bias, float * logits,
                              int H, const ha_lay * lay, int nmax, float scale, const ha_ebias E) {
    const int N = lay->N;
    const int lane = threadIdx.x & 31, warps = blockDim.x >> 5, g = lane >> 2, t = lane & 3, groups = (N + 15) / 16;
    uint32_t b[8][2];                                   // the queries' share of this lane, 16 dimensions each
    int head = -1;
    for (int i = blockIdx.x * warps + (threadIdx.x >> 5); i < H * groups; i += gridDim.x * warps) {
        const int h = i / groups, x0 = (i % groups) * 16;
        if (h != head) {
            head = h;
            ha_query_frag(q + h * HA_Q * 128, g, t, b);
        }
        // entries x0 + g and x0 + g + 8 are the rows g and g + 8 of the product
        float extra[2];
        ha_at at[2];
        for (int e = 0; e < 2; e++) {
            const int x = x0 + g + 8 * e;
            extra[e] = x < N ? bias[h * nmax + x] : HA_OUT;
            if (extra[e] > HA_OUT) {
                const long long row = rows[h * nmax + x];
                if (row < K.capacity) at[e] = ha_cell(K, h, row);
                else at[e].p = (const char *)(K.sum + (h * K.total + row - K.capacity) * 128);
            }
        }
        uint32_t a[8][4];
        ha_key_frag(at[0], at[1], t, a);
        float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#pragma unroll
        for (int it = 0; it < 8; it++) HA_MMA(c0, c1, c2, c3, a[it][0], a[it][1], a[it][2], a[it][3], b[it][0], b[it][1]);
        const int n = 2 * t;                            // heads n and n + 1
        for (int e = 0; e < 2 && n < HA_Q; e++) {
            const int x = x0 + g + 8 * e;
            if (x >= N) continue;
            const float u = e ? c2 : c0, v = e ? c3 : c1;
            float b0 = 0, b1 = 0;
            if (E.table && extra[e] > HA_OUT) {
                const long long row = rows[h * nmax + x];
                const int i = row < K.capacity ? E.idx[row] : E.far;
                b0 = E.table[(h * HA_Q + n) * E.head_stride + i];
                if (n + 1 < HA_Q) b1 = E.table[(h * HA_Q + n + 1) * E.head_stride + i];
            }
            logits[(h * HA_Q + n) * nmax + x] = extra[e] > HA_OUT ? u * scale + extra[e] + b0 : HA_OUT;
            if (n + 1 < HA_Q) logits[(h * HA_Q + n + 1) * nmax + x] = extra[e] > HA_OUT ? v * scale + extra[e] + b1 : HA_OUT;
        }
    }
}


// part[h, p, a, j] = sum over part p of the list of exp(logit - m) * value, with m the largest logit of the part, and
// meta[h, p, a] = (m, sum of exp(logit - m)): ha_join puts the parts together (no separate softmax pass)
static __global__ void ha_weighted(const ha_rows V, const int * rows, const float * logits, float * part, float2 * meta,
                            const ha_lay * lay, int nmax, int per) {
    const int N = lay->N, parts = lay->parts;
    if ((int) blockIdx.y >= parts) return;
    const int h = blockIdx.x, from = blockIdx.y * per;
    const int t = threadIdx.x, j = t % 16, r = t / 16, lane = t & 31, warp = t >> 5;
    float acc[HA_Q][8] = {{0}};
    __shared__ int list[128];
    __shared__ float weights[128 * HA_Q];
    __shared__ float top[HA_Q];
    for (int i = t; i < 128 * HA_Q; i += HA_BLOCK) {
        const int x = from + i / HA_Q;
        weights[i] = x < N ? logits[(long long)(h * HA_Q + i % HA_Q) * nmax + x] : HA_OUT;
    }
    if (t < 128) list[t] = from + t < N ? rows[h * nmax + from + t] : 0;
    __syncthreads();
    // the values are requested first and arrive while the weights are made (rows past N read row 0 with weight 0)
    uint4 raw[128 / 16];
#pragma unroll
    for (int i = 0; i < 128 / 16; i++) {
        raw[i] = ha_get8(V, h, list[r + 16 * i], j * 8);
    }
    if (warp < HA_Q) {                              // warp a: largest logit of query head a in this part
        float m = HA_OUT;
        for (int x = lane; x < 128; x += 32) m = fmaxf(m, weights[x * HA_Q + warp]);
        for (int step = 1; step < 32; step <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, step));
        if (lane == 0) top[warp] = m;
    }
    __syncthreads();
    for (int i = t; i < 128 * HA_Q; i += HA_BLOCK) {
        const float l = weights[i];
        weights[i] = l > HA_OUT ? expf(l - top[i % HA_Q]) : 0.0f;
    }
    __syncthreads();
    if (warp < HA_Q) {
        float sum = 0;
        for (int x = lane; x < 128; x += 32) sum += weights[x * HA_Q + warp];
        for (int step = 1; step < 32; step <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, step);
        if (lane == 0) meta[(h * parts + blockIdx.y) * HA_Q + warp] = make_float2(top[warp], sum);
    }
#pragma unroll
    for (int i = 0; i < 128 / 16; i++) {
        const half * x = (const half *) &raw[i];
#pragma unroll
        for (int a = 0; a < HA_Q; a++) {
            const float wx = weights[(r + 16 * i) * HA_Q + a];
#pragma unroll
            for (int e = 0; e < 8; e++) acc[a][e] += wx * __half2float(x[e]);
        }
    }
    // the two row lanes of a warp, then the 8 warps through shared memory: one barrier
#pragma unroll
    for (int a = 0; a < HA_Q; a++)
#pragma unroll
        for (int e = 0; e < 8; e++) acc[a][e] += __shfl_xor_sync(0xffffffffu, acc[a][e], 16);
    __shared__ float4 red[HA_BLOCK / 32][HA_Q * 2][16];
    if (lane < 16)
#pragma unroll
        for (int a = 0; a < HA_Q; a++)
#pragma unroll
            for (int q = 0; q < 2; q++)
                red[warp][a * 2 + q][lane] = make_float4(acc[a][q * 4], acc[a][q * 4 + 1], acc[a][q * 4 + 2], acc[a][q * 4 + 3]);
    __syncthreads();
    float * out = part + ((long long)(h * parts + blockIdx.y) * HA_Q) * 128;
    for (int i = t; i < HA_Q * 2 * 16; i += HA_BLOCK) {
        const int aq = i / 16, jj = i % 16;
        float4 sum = make_float4(0, 0, 0, 0);
#pragma unroll
        for (int w = 0; w < HA_BLOCK / 32; w++) {
            const float4 v = red[w][aq][jj];
            sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
        }
        *(float4 *)(out + (aq / 2) * 128 + jj * 8 + (aq % 2) * 4) = sum;
    }
}

// one block per (key head, query head), one thread per dimension
// sinks (or nullptr): one more logit per query head, with no value
static __global__ void ha_join(const float * part, const float2 * meta, float * out, const ha_lay * lay, const float * sinks) {
    const int parts = lay->parts;
    __shared__ float factor[1024];
    __shared__ float shared[4];
    const int h = blockIdx.x / HA_Q, a = blockIdx.x % HA_Q, t = threadIdx.x;
    float m = sinks ? sinks[blockIdx.x] : HA_OUT;
    for (int p = t; p < parts; p += 128) m = fmaxf(m, meta[(h * parts + p) * HA_Q + a].x);
    m = ha_block_max(m, shared);
    float den = 0;
    for (int p = t; p < parts; p += 128) {
        const float2 s = meta[(h * parts + p) * HA_Q + a];
        factor[p] = expf(s.x - m);
        den += s.y * factor[p];
    }
    den = ha_block_sum(den, shared);
    if (sinks) den += expf(sinks[blockIdx.x] - m);
    float sum = 0;
    for (int p = 0; p < parts; p++) sum += part[((long long)(h * parts + p) * HA_Q + a) * 128 + t] * factor[p];
    out[blockIdx.x * 128 + t] = sum / den;
}

// ---------------------------------------------------------------- a piece of a prompt
// The tokens of a piece (inside one chunk) choose together: G of them, each with its HA_Q query heads, so query vector
// r = g * HA_Q + a of key head h is q + g * gstride + (h * HA_Q + a) * 128.

// as ha_bounds, for G query tokens: one warp per (node, token)
template <bool SPREAD>
static __global__ void ha_bounds_many(const float * q, long long gstride, int G, const float * lo, const float * hi, const int * lists,
                               const ha_lay * lay, int lv, float * logits, int H, int kmax, long long cap, int xmax, float scale, float spread) {
    const int X = lay->X[lv], qn = HA_Q * G, lane = threadIdx.x & 31, warps = blockDim.x >> 5;
    const ha_ids ids = ha_ids_of(*lay, lists, lv, H, kmax);
    for (int i = blockIdx.x * warps + (threadIdx.x >> 5); i < H * G * X; i += gridDim.x * warps) {
        const int x = i % X, g = (i / X) % G, h = i / (X * G);
        const long long at = (h * cap + ids.at(h, x)) * 128 + lane * 4;
        const float4 low = *(const float4 *)(lo + at), top = *(const float4 *)(hi + at);
#pragma unroll
        for (int a = 0; a < HA_Q; a++) {
            const float4 v = *(const float4 *)(q + g * gstride + (h * HA_Q + a) * 128 + lane * 4);
            float d, s = 0;
            if (SPREAD) {
                d = v.x * low.x + v.y * low.y + v.z * low.z + v.w * low.w;
                s = v.x * v.x * top.x + v.y * v.y * top.y + v.z * v.z * top.z + v.w * v.w * top.w;
            } else d = fmaxf(v.x, 0) * top.x + fminf(v.x, 0) * low.x + fmaxf(v.y, 0) * top.y + fminf(v.y, 0) * low.y
                    + fmaxf(v.z, 0) * top.z + fminf(v.z, 0) * low.z + fmaxf(v.w, 0) * top.w + fminf(v.w, 0) * low.w;
#pragma unroll
            for (int step = 1; step < 32; step <<= 1) d += __shfl_xor_sync(0xffffffffu, d, step);
            if (SPREAD) {
                for (int step = 1; step < 32; step <<= 1) s += __shfl_xor_sync(0xffffffffu, s, step);
                d += spread * sqrtf(s);
            }
            if (lane == 0) logits[(h * qn + g * HA_Q + a) * xmax + x] = d * scale;
        }
    }
}

// as ha_scan, for G query tokens: blocks (pairs of clusters, key head); the query fragments of the head are staged in
// shared memory, the keys of a pair are multiplied with all of them
template <int PARTS>
static __global__ void ha_scan_many(const float * q, long long gstride, int G, const ha_rows K, const int * lists, const ha_lay * lay, int lv,
                             float * logits, int H, int kmax, int xmax, float scale) {
    extern __shared__ uint32_t frag[];                  // [G][8][2][32]
    const int h = blockIdx.y, X = lay->X[lv], qn = HA_Q * G, pairs = PARTS ? X : (X + 1) / 2;      // PARTS: one candidate at a time
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5, g8 = lane >> 2, t = lane & 3;
    for (int g = warp; g < G; g += warps) {
        uint32_t b[8][2];
        ha_query_frag(q + g * gstride + h * HA_Q * 128, g8, t, b);
#pragma unroll
        for (int it = 0; it < 8; it++)
#pragma unroll
            for (int e = 0; e < 2; e++) frag[((g * 8 + it) * 2 + e) * 32 + lane] = b[it][e];
    }
    __syncthreads();
    const ha_ids ids = ha_ids_of(*lay, lists, lv, H, kmax);
    for (int p = blockIdx.x * warps + warp; p < pairs; p += gridDim.x * warps) {
        if (PARTS) {
            uint32_t a[PARTS ? PARTS : 1][8][4];
#pragma unroll
            for (int i = 0; i < PARTS; i++) {
                const long long first = ((long long) ids.at(h, p) * PARTS + i) * 16;
                ha_key_frag(ha_cell(K, h, first + g8), ha_cell(K, h, first + 8 + g8), t, a[i]);
            }
            for (int g = 0; g < G; g++) {
                float m0 = -INFINITY, m1 = -INFINITY;
#pragma unroll
                for (int i = 0; i < PARTS; i++) {
                    float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#pragma unroll
                    for (int it = 0; it < 8; it++)
                        HA_MMA(c0, c1, c2, c3, a[i][it][0], a[i][it][1], a[i][it][2], a[i][it][3],
                               frag[((g * 8 + it) * 2) * 32 + lane], frag[((g * 8 + it) * 2 + 1) * 32 + lane]);
                    m0 = fmaxf(m0, fmaxf(c0, c2));
                    m1 = fmaxf(m1, fmaxf(c1, c3));
                }
#pragma unroll
                for (int step = 4; step < 32; step <<= 1) {
                    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, step));
                    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, step));
                }
                const int n = 2 * t;
                if (g8 == 0 && n < HA_Q) {
                    float * l = logits + (long long)(h * qn + g * HA_Q) * xmax;
                    l[n * xmax + p] = m0 * scale;
                    if (n + 1 < HA_Q) l[(n + 1) * xmax + p] = m1 * scale;
                }
            }
            continue;
        }
        const int x = 2 * p, other = x + 1 < X ? x + 1 : x;
        uint32_t a[8][4];
        ha_key_frag(ha_cell(K, h, (long long) ids.at(h, x) * HA_CLUSTER + g8), ha_cell(K, h, (long long) ids.at(h, other) * HA_CLUSTER + g8), t, a);
        for (int g = 0; g < G; g++) {
            float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#pragma unroll
            for (int it = 0; it < 8; it++)
                HA_MMA(c0, c1, c2, c3, a[it][0], a[it][1], a[it][2], a[it][3],
                       frag[((g * 8 + it) * 2) * 32 + lane], frag[((g * 8 + it) * 2 + 1) * 32 + lane]);
#pragma unroll
            for (int step = 4; step < 32; step <<= 1) {
                c0 = fmaxf(c0, __shfl_xor_sync(0xffffffffu, c0, step));
                c1 = fmaxf(c1, __shfl_xor_sync(0xffffffffu, c1, step));
                c2 = fmaxf(c2, __shfl_xor_sync(0xffffffffu, c2, step));
                c3 = fmaxf(c3, __shfl_xor_sync(0xffffffffu, c3, step));
            }
            const int n = 2 * t;
            if (g8 == 0 && n < HA_Q) {
                float * l = logits + (long long)(h * qn + g * HA_Q) * xmax;
                l[n * xmax + x] = c0 * scale;
                if (n + 1 < HA_Q) l[(n + 1) * xmax + x] = c1 * scale;
                if (x + 1 < X) {
                    l[n * xmax + x + 1] = c2 * scale;
                    if (n + 1 < HA_Q) l[(n + 1) * xmax + x + 1] = c3 * scale;
                }
            }
        }
    }
}

// the result of flash attention [H][n][HA_Q][128] into the op's output [n][H * HA_Q][128]
static __global__ void ha_put(const float * out, float * dst, int H, int n) {
    for (long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x; i < (long long) H * n * HA_Q * 128; i += (long long) gridDim.x * blockDim.x) {
        const int j = (int)(i % 128), a = (int)((i / 128) % HA_Q), t = (int)((i / (128 * HA_Q)) % n), h = (int)(i / (128LL * HA_Q * n));
        dst[((long long) t * H * HA_Q + h * HA_Q + a) * 128 + j] = out[i];
    }
}

// queries in the original dimensions, for the boxes: out[g][H * HA_Q][128], one block per (g, head)
static __global__ void ha_unrotate(const float * q, long long gstride, int G, float * out, int n) {
    __shared__ float x[1][128];
    const int g = blockIdx.y, a = blockIdx.x, t = threadIdx.x;
    if (t < 128) x[0][t] = q[g * gstride + (long long) a * 128 + t];
    ha_fwht(x, 1, n);
    if (t < 128) out[((long long) g * gridDim.x + a) * 128 + t] = x[0][t];
}

// what the list holds and how it is launched: B has the largest sizes over the ends the launches must serve
static void ha_choose_all(cudaStream_t st, const ha_space & S, const ha_layer & L, const ha_rows & K, const ha_rows & V, const ha_pool * P, const ha_lay * lay,
                          const ha_lay & B, int used, const ha_queries & Q, int rest, float scale, int H, ha_prof & prof) {
    const int qn = HA_Q * Q.G;
    // the boxes are in the original dimensions: so are the queries they bound
    const float * qb = Q.q;
    long long qstride = Q.gstride;
    if (K.rot && used > 0 && !L.sub) {
        ha_unrotate<<<dim3(H * HA_Q, Q.G), 128, 0, st>>>(Q.q, Q.gstride, Q.G, S.qr, K.rot);
        qb = S.qr;
        qstride = (long long) H * HA_Q * 128;
    }
    long long width = 1;
    for (int l = 1; l < used; l++) width *= HA_FANOUT;
    for (int l = used - 1; l >= 0; l--, width /= HA_FANOUT) {
        const int Xb = B.X[l];
        if (Xb == 0) continue;
        if (L.sub) {
            const int subs = ha_subs(), pairs = subs > 8 ? Xb * (subs / 16) : (Xb + 1) / 2;
            ha_rows R = {L.sub, 136, (size_t) L.cap[0] * subs * 136, nullptr, 0, L.cap[0] * subs, true, 0};
            const auto one = subs == 32 ? ha_scan<2> : subs == 16 ? ha_scan<1> : ha_scan<0>;
            const auto many = subs == 32 ? ha_scan_many<2> : subs == 16 ? ha_scan_many<1> : ha_scan_many<0>;
            if (Q.G == 1)
                one<<<(H * ((pairs + HA_SCAN_ITEMS - 1) / HA_SCAN_ITEMS) + HA_BLOCK / 32 - 1) / (HA_BLOCK / 32), HA_BLOCK, 0, st>>>(
                    Q.q, R, S.lists, lay, l, S.logits, H, S.kmax, S.xmax, scale);
            else
                many<<<dim3(ha_blocks(subs > 8 ? Xb : pairs, HA_BLOCK / 32), H), HA_BLOCK, Q.G * 2048, st>>>(
                    Q.q, Q.gstride, Q.G, R, S.lists, lay, l, S.logits, H, S.kmax, S.xmax, scale);
        } else if (Q.G == 1) {
            const auto kernel = ha_spread() >= 0 ? ha_bounds<true> : ha_bounds<false>;
            kernel<<<ha_blocks((long long) H * Xb, HA_BLOCK / 32), HA_BLOCK, 0, st>>>(qb, L.lo[l], L.hi[l], S.lists, lay, l, S.logits, H,
                                                                                      S.kmax, L.cap[l], S.xmax, scale, ha_spread());
        } else {
            const auto kernel = ha_spread() >= 0 ? ha_bounds_many<true> : ha_bounds_many<false>;
            kernel<<<ha_blocks((long long) H * Q.G * Xb, HA_BLOCK / 32), HA_BLOCK, 0, st>>>(
                qb, qstride, Q.G, L.lo[l], L.hi[l], S.lists, lay, l, S.logits, H, S.kmax, L.cap[l], S.xmax, scale, ha_spread());
        }
        if (l == used - 1 && !L.sub) {                    // at most ha_budget() nodes: all opened
            ha_take_all<<<ha_blocks((long long) H * Xb, HA_BLOCK), HA_BLOCK, 0, st>>>(S.lists, lay, l, S.rows, S.bias, H, S.kmax,
                                                                                     S.nmax, L.capacity + L.row[l]);
        } else {
            ha_stats<<<dim3(H * qn, std::min(HA_PARTS, (Xb + 511) / 512)), HA_BLOCK, 0, st>>>(S.logits, S.stats, S.gbins, lay, l,
                                                                                              S.xmax, qn);
            const bool chunks = L.sub && l == 0 && L.planes.store && L.planes.store->split[0] > 0;     // fixed, for CUDA graphs
            ha_mass<<<dim3(H, (Xb + HA_BLOCK - 1) / HA_BLOCK), HA_BLOCK, 0, st>>>(S.logits, S.stats, S.mass, S.gbins, lay, l,
                                                                                  S.xmax, qn, chunks ? L.planes.map[0][0] : nullptr, L.planes.chunks);
            ha_select(st, S.mass, S.gbins, S.lists, lay, l, S.rows, S.bias, S.listed, H, Xb, S.xmax, S.kmax, S.nmax,
                      L.capacity + L.row[l], logf((float)(HA_CHUNK * width)));
        }
    }
    prof.lap("levels");
    if (P) {
        ha_pool_admit(st, K, *P, 0, S.lists, lay, H, S.kmax, ha_budget());
        prof.lap("keys in");
    }
    L.planes.admit(st, K, 0, S.lists, lay, H, S.kmax, ha_budget(), Q.G > 1);

    const int Xc = B.X[HA_C];
    if (Q.G == 1)
        ha_scan<0><<<(H * (((Xc + 1) / 2 + HA_SCAN_ITEMS - 1) / HA_SCAN_ITEMS) + HA_BLOCK / 32 - 1) / (HA_BLOCK / 32), HA_BLOCK, 0, st>>>(   // each warp runs once: no limit on the blocks
            Q.q, K, S.lists, lay, HA_C, S.logits, H, S.kmax, S.xmax, scale);
    else
        ha_scan_many<0><<<dim3(ha_blocks((Xc + 1) / 2, HA_BLOCK / 32), H), HA_BLOCK, Q.G * 2048, st>>>(
            Q.q, Q.gstride, Q.G, K, S.lists, lay, HA_C, S.logits, H, S.kmax, S.xmax, scale);
    prof.lap("scan");
    ha_stats<<<dim3(H * qn, std::min(HA_PARTS, (Xc + 511) / 512)), HA_BLOCK, 0, st>>>(S.logits, S.stats, S.gbins, lay, HA_C, S.xmax, qn);
    ha_mass<<<dim3(H, (Xc + HA_BLOCK - 1) / HA_BLOCK), HA_BLOCK, 0, st>>>(S.logits, S.stats, S.mass, S.gbins, lay, HA_C, S.xmax, qn);
    ha_select(st, S.mass, S.gbins, S.lists, lay, HA_C, S.rows, S.bias, S.listed, H, Xc, S.xmax, S.kmax, S.nmax, L.capacity,
              logf((float) HA_CLUSTER));
    L.planes.admit(st, V, 1, S.lists + (long long) HA_C * H * S.kmax, lay, H, S.kmax, B.read, Q.G > 1);
    if (P) ha_pool_admit(st, V, *P, 1, S.lists + (long long) HA_C * H * S.kmax, lay, H, S.kmax, B.read);
    if (rest) {
        // one list entry per opened chunk for its unread clusters
        ha_rest<<<ha_blocks((long long) H * ha_budget() * 16, HA_BLOCK), HA_BLOCK, 0, st>>>(
            L.sk, L.sv, S.lists, lay, S.listed, S.rows, S.bias, L.total, L.total - ha_budget(), L.capacity, L.row[0], H, S.kmax, S.nmax, rest);
    }
    ha_tokens<<<ha_blocks((long long) H * (B.recent + B.read * HA_CLUSTER), HA_BLOCK), HA_BLOCK, 0, st>>>(S.lists, lay, S.rows,
                                                                                                         S.bias, H, S.kmax, S.nmax);
    prof.lap("choose");
}
