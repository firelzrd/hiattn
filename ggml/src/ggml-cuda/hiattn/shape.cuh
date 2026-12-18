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
#ifndef HA_SCAN_ITEMS
#if defined(GGML_USE_HIP)
#define HA_SCAN_ITEMS 8     // the WMMA scan loads all of its queries once per warp: more pairs share that
#else
#define HA_SCAN_ITEMS 2
#endif
#endif
#if defined(GGML_USE_HIP) && defined(RDNA3)
typedef _Float16 ha_h16 __attribute__((ext_vector_type(16)));
typedef float ha_f8 __attribute__((ext_vector_type(8)));
// the query of this lane at x as halves, zero if !on. It is read in any case, 64 numbers at once: a load per number under a
// condition would each be waited for
__device__ __forceinline__ void ha_scan_queries(const float * x, bool on, ha_h16 * bq) {
#pragma unroll
    for (int part = 0; part < 2; part++) {
        float4 v[16];
#pragma unroll
        for (int i = 0; i < 16; i++) v[i] = ((const float4 *) x)[16 * part + i];
#pragma unroll
        for (int i = 0; i < 16; i++) {
            ha_h16 & b = bq[4 * part + i / 4];
            const int e = i % 4 * 4;
            b[e] = on ? (_Float16) v[i].x : (_Float16) 0.0f;
            b[e + 1] = on ? (_Float16) v[i].y : (_Float16) 0.0f;
            b[e + 2] = on ? (_Float16) v[i].z : (_Float16) 0.0f;
            b[e + 3] = on ? (_Float16) v[i].w : (_Float16) 0.0f;
        }
    }
}

// byte e of the result is bit e of b (0 or 1)
__device__ __forceinline__ unsigned long long ha_spread8(unsigned b) {
    const unsigned long long x = ((unsigned long long) b * 0x0101010101010101ull) & 0x8040201008040201ull;
    return ((x + 0x7f7f7f7f7f7f7f7full) >> 7) & 0x0101010101010101ull;
}
// HIATTN_KPLANES: the WMMA product of one key row (cluster row cr of the plane item) read from its top NB planes (the sign
// and NB - 1 bits of the magnitude, the unread bits at their middle), with the queries bq. 8 dimensions at a time: each
// plane byte spread to one bit per byte of a 64-bit word, the magnitudes built bytewise, then made halves as 1024 + n
template <int NB> struct ha_kp_row { uint4 pl[NB]; uint2 sc; };
template <int NB>
__device__ __forceinline__ void ha_kp_load(ha_kp_row<NB> & R, const ha_vpa & a, int cr) {
#pragma unroll
    for (int k = 0; k < NB; k++) R.pl[k] = *(const uint4 *)(a.pl + k * a.ps + cr * 16);
    R.sc = *(const uint2 *)(a.sc + cr * 8);             // the 4 scales of the row
}
template <int NB>
__device__ __forceinline__ ha_f8 ha_kp_mul(const ha_kp_row<NB> & R, const ha_h16 * bq) {
    const unsigned char (* pb)[16] = (const unsigned char (*)[16]) R.pl;
    const half * scale = (const half *) &R.sc;
    constexpr int mid2 = (1 << (8 - NB)) - 1;           // twice the middle, so that it stays an integer
    // the two halves of the wave hold the same row (WMMA wants both): each decodes every other product's 16 dimensions
    // and the halves swap them (permlanex16)
    const int side = (threadIdx.x >> 4) & 1;
    ha_f8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int i2 = 0; i2 < 4; i2++) {
        const int it = 2 * i2 + side;
        const half2 d = __half2half2(scale[it / 2]);
        uint32_t kw[8];
#pragma unroll
        for (int hb = 0; hb < 2; hb++) {
            const int j = 2 * it + hb;
            unsigned long long mag = 0;
#pragma unroll
            for (int k = 1; k < NB; k++) mag |= ha_spread8(pb[k][j]) << (7 - k);
            const unsigned long long sg = ha_spread8(pb[0][j]);
            // byte e as 2 * mag + mid2 (at most 255): halves 1024 + that, then (x - 1024) / 2 * d, then the sign
            const unsigned long long a = 2 * mag + mid2 * 0x0101010101010101ull;
#pragma unroll
            for (int q2 = 0; q2 < 4; q2++) {
                const uint32_t w = (uint32_t)(a >> (16 * q2)) & 0xffffu;
                const uint32_t r = (w & 0xffu) | ((w & 0xff00u) << 8) | 0x64006400u;
                const half2 v = __hmul2(__hmul2(__hsub2(*(const half2 *) &r, __float2half2_rn(1024.0f)), __float2half2_rn(0.5f)), d);
                const uint32_t s2 = (uint32_t)(sg >> (16 * q2)) & 0x0101u;
                kw[hb * 4 + q2] = *(const uint32_t *) &v ^ (((s2 & 1u) << 15) | ((s2 >> 8) << 31));
            }
        }
        ha_h16 mine, theirs;
        uint32_t * m = (uint32_t *) &mine, * o = (uint32_t *) &theirs;
#pragma unroll
        for (int e = 0; e < 8; e++) {
            m[e] = kw[e];
            o[e] = __builtin_amdgcn_permlanex16(kw[e], kw[e], 0x76543210u, 0xfedcba98u, false, false);
        }
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(side ? theirs : mine, bq[2 * i2], acc);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(side ? mine : theirs, bq[2 * i2 + 1], acc);
    }
    return acc;
}
// ha_kp_mul for 3 planes, all in registers (an index known only at run time would put the row in scratch memory): the 4
// magnitudes times the scale are the 8 bytes a byte permute picks from
__device__ __forceinline__ void ha_kp_keys3(const ha_kp_row<3> & R, ha_h16 * ka) {
    const int side = (threadIdx.x >> 4) & 1;
    const uint32_t w[3][4] = {{R.pl[0].x, R.pl[0].y, R.pl[0].z, R.pl[0].w}, {R.pl[1].x, R.pl[1].y, R.pl[1].z, R.pl[1].w},
                              {R.pl[2].x, R.pl[2].y, R.pl[2].z, R.pl[2].w}};
#pragma unroll
    for (int b = 0; b < 4; b++) {
        const uint32_t sc = b < 2 ? R.sc.x : R.sc.y;
        const _Float16 d = __builtin_bit_cast(_Float16, (unsigned short)(b & 1 ? sc >> 16 : sc & 0xffffu));
        const uint32_t v0 = __builtin_bit_cast(unsigned short, (_Float16)(d * (_Float16) 15.5f)), v1 = __builtin_bit_cast(unsigned short, (_Float16)(d * (_Float16) 47.5f)),
                       v2 = __builtin_bit_cast(unsigned short, (_Float16)(d * (_Float16) 79.5f)), v3 = __builtin_bit_cast(unsigned short, (_Float16)(d * (_Float16) 111.5f));
        const uint32_t lut0 = v0 | (v1 << 16), lut1 = v2 | (v3 << 16);
        const uint32_t u0 = (w[0][b] >> (16 * side)) & 0xffffu, u1 = (w[1][b] >> (16 * side)) & 0xffffu,
                       u2 = (w[2][b] >> (16 * side)) & 0xffffu;
        ha_h16 mine, theirs;
        uint32_t * m = (uint32_t *) &mine, * o = (uint32_t *) &theirs;
#pragma unroll
        for (int e = 0; e < 8; e++) {
            const uint32_t x0 = u0 >> (2 * e), x1 = u1 >> (2 * e), x2 = u2 >> (2 * e);
            // the bits of two dimensions, 16 apart
            const uint32_t t0 = (x0 | (x0 << 15)) & 0x00010001u, t1 = (x1 | (x1 << 15)) & 0x00010001u, t2 = (x2 | (x2 << 15)) & 0x00010001u;
            const uint32_t y = (t1 << 2) | (t2 << 1);
            const uint32_t v = __builtin_amdgcn_perm(lut1, lut0, y | (y << 8) | 0x01000100u) ^ (t0 << 15);
            m[e] = v;
            o[e] = __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
        }
        ka[2 * b] = side ? theirs : mine;
        ka[2 * b + 1] = side ? mine : theirs;
    }
}
__device__ __forceinline__ ha_f8 ha_kp_mul3(const ha_kp_row<3> & R, const ha_h16 * bq) {
    ha_h16 ka[8];
    ha_kp_keys3(R, ka);
    ha_f8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int it = 0; it < 8; it++) acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ka[it], bq[it], acc);
    return acc;
}

// the top planes of a row that is still in q8_0, so that the choice does not depend on which chunks are folded yet
template <int NB>
__device__ __forceinline__ void ha_kp_from_q8(ha_kp_row<NB> & R, const char * p) {
    typedef uint32_t __attribute__((aligned(2))) word;
    typedef unsigned short half_bits;
    const half_bits d[4] = {*(const half_bits *) p, *(const half_bits *)(p + 34), *(const half_bits *)(p + 68), *(const half_bits *)(p + 102)};
    R.sc = make_uint2(d[0] | ((uint32_t) d[1] << 16), d[2] | ((uint32_t) d[3] << 16));
    uint32_t w[NB][4] = {{0}};
#pragma unroll
    for (int b = 0; b < 4; b++)
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const uint32_t x = *(const word *)(p + 34 * b + 2 + 4 * i), neg = (x >> 7) & 0x01010101u, mag = (x ^ (neg * 0xffu)) + neg;
            // the 4 bits at the bottom of the bytes, side by side
            w[0][b] |= ((neg * 0x01020408u) >> 24 & 0xfu) << (4 * i);
#pragma unroll
            for (int k = 1; k < NB; k++) w[k][b] |= (((mag >> (7 - k)) & 0x01010101u) * 0x01020408u >> 24 & 0xfu) << (4 * i);
        }
#pragma unroll
    for (int k = 0; k < NB; k++) R.pl[k] = make_uint4(w[k][0], w[k][1], w[k][2], w[k][3]);
}
// row `row` of head h, folded or not
template <int NB>
__device__ __forceinline__ void ha_kp_get(ha_kp_row<NB> & R, const ha_rows & K, int h, long long row) {
    if (row < K.folded) ha_kp_load<NB>(R, ha_folded_item(K, h, row), (int)(row % HA_CLUSTER));
    else ha_kp_from_q8<NB>(R, K.kv + row * K.cell_stride + h * K.head_stride);
}

// the cluster scan (PARTS 0) with HIATTN_KPLANES: as the WMMA scan below, with the planes of the next pair loaded while
// the current one is multiplied
template <int NB>
__device__ __forceinline__ void ha_scan_kp(const ha_rows & K, const ha_ids & ids, int h, int X, int p0, int p1,
                                           const ha_h16 * bq, float * logits, int xmax, float scale) {
    const int lane = threadIdx.x & 31, r = lane & 15;
    auto row_of = [&](int p) {
        const int x = 2 * p, other = x + 1 < X ? x + 1 : x;
        return (long long) ids.at(h, r < 8 ? x : other) * HA_CLUSTER + (r & 7);
    };
    ha_kp_row<NB> cur, nxt;
    ha_kp_get<NB>(cur, K, h, row_of(p0));
    for (int p = p0; p < p1; p++) {
        if (p + 1 < p1) ha_kp_get<NB>(nxt, K, h, row_of(p + 1));
        ha_f8 acc;
        if constexpr (NB == 3) acc = ha_kp_mul3(cur, bq);
        else acc = ha_kp_mul<NB>(cur, bq);
        float lo = fmaxf(fmaxf(acc[0], acc[1]), fmaxf(acc[2], acc[3])), hi = fmaxf(fmaxf(acc[4], acc[5]), fmaxf(acc[6], acc[7]));
        lo = fmaxf(lo, __shfl_xor_sync(HA_FULL, lo, 16));
        hi = fmaxf(hi, __shfl_xor_sync(HA_FULL, hi, 16));
        const int x = 2 * p;
        if (lane < HA_Q) {
            logits[(h * HA_Q + lane) * xmax + x] = lo * scale;
            if (x + 1 < X) logits[(h * HA_Q + lane) * xmax + x + 1] = hi * scale;
        }
        if (p + 1 < p1) cur = nxt;
    }
}
#endif

// lv: the level of the candidates; HA_C: clusters of K, 0: chunks, with their rows of ha_sub_one as K
// PARTS: a candidate has 8 rows (0) or 16 * PARTS (1 or 2), then a pair is a part of one candidate
// PLANES: K may have folded chunks (HIATTN_KPLANES). A kernel of its own: that path takes more registers than the others
template <int PARTS, bool PLANES = false>
static __global__ void ha_scan(const float * q, const ha_rows K_, const int * lists, const ha_lay * lay, int lv, float * logits, int H, int kmax,
                        int xmax, float scale) {
    ha_rows K = K_;
    if (!PLANES) K.folded = 0;
    const int X = lay->X[lv];
    const ha_ids ids = ha_ids_of(*lay, lists, lv, H, kmax);
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, pairs = PARTS ? X * PARTS : (X + 1) / 2;
    const int groups = (pairs + HA_SCAN_ITEMS - 1) / HA_SCAN_ITEMS;
    const int w = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (w >= H * groups) return;
    const int h = w / groups, p0 = (w % groups) * HA_SCAN_ITEMS, p1 = min(pairs, p0 + HA_SCAN_ITEMS);
#if defined(GGML_USE_HIP) && defined(RDNA3)
    // RDNA3 WMMA 16x16x16: lane l holds key row l % 16 of the pair (A) and query l % 16 (B, zero past HA_Q); the product's
    // element i of lane l is row 2 i + l / 16, column l % 16. Lanes 16..31 repeat the operands of lanes 0..15
    (void) g; (void) t;
    const int r = lane & 15;
    ha_h16 bq[8];
    ha_scan_queries(q + (h * HA_Q + min(r, HA_Q - 1)) * 128, r < HA_Q, bq);
    float m = -INFINITY;                            // PARTS: the best of the candidate's parts so far
    if constexpr (PLANES) {
        switch (K.kbits) {
            case 2:  ha_scan_kp<2>(K, ids, h, X, p0, p1, bq, logits, xmax, scale); return;
            case 3:  ha_scan_kp<3>(K, ids, h, X, p0, p1, bq, logits, xmax, scale); return;
            case 4:  ha_scan_kp<4>(K, ids, h, X, p0, p1, bq, logits, xmax, scale); return;
            default: break;                         // more planes: below
        }
    }
    for (int p = p0; p < p1; p++) {
        const int x = PARTS ? p / (PARTS ? PARTS : 1) : 2 * p, other = x + 1 < X ? x + 1 : x;
        long long row;
        if (PARTS) row = ((long long) ids.at(h, x) * PARTS + p % (PARTS ? PARTS : 1)) * 16 + r;
        else row = (long long) ids.at(h, r < 8 ? x : other) * HA_CLUSTER + (r & 7);
        const ha_at c = ha_cell(K, h, row);
        ha_f8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
        bool done = false;
        if constexpr (PLANES) if (row < K.folded) {
            done = true;
            const ha_vpa item = ha_folded_item(K, h, row);
            switch (K.kbits) {                      // the same for the whole warp
                case 5:  { ha_kp_row<5> R; ha_kp_load<5>(R, item, (int)(row & 7)); acc = ha_kp_mul<5>(R, bq); break; }
                case 6:  { ha_kp_row<6> R; ha_kp_load<6>(R, item, (int)(row & 7)); acc = ha_kp_mul<6>(R, bq); break; }
                case 7:  { ha_kp_row<7> R; ha_kp_load<7>(R, item, (int)(row & 7)); acc = ha_kp_mul<7>(R, bq); break; }
                default: { ha_kp_row<8> R; ha_kp_load<8>(R, item, (int)(row & 7)); acc = ha_kp_mul<8>(R, bq); break; }
            }
        }
        if (done) {                                 // from the planes, above
        } else if (c.p && c.fmt == HA_FMT_Q8 && ((size_t) c.p & 7) == 0) {
            // a q8_0 block (32 dimensions) with 8-byte loads: two products
#pragma unroll
            for (int tb = 0; tb < 4; tb++) {
                uint32_t wq[8][2];
                ha_q8_block(c.p, tb, wq);
                ha_h16 k0, k1;
                uint32_t * u0 = (uint32_t *) &k0, * u1 = (uint32_t *) &k1;
#pragma unroll
                for (int i = 0; i < 4; i++) { u0[2 * i] = wq[i][0]; u0[2 * i + 1] = wq[i][1]; u1[2 * i] = wq[4 + i][0]; u1[2 * i + 1] = wq[4 + i][1]; }
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(k0, bq[2 * tb], acc);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(k1, bq[2 * tb + 1], acc);
            }
        } else {
#pragma unroll
            for (int it = 0; it < 8; it++) {
                ha_h16 ka;
                uint4 * kw = (uint4 *) &ka;
                kw[0] = c.p ? ha_row8(c, 16 * it) : make_uint4(0, 0, 0, 0);
                kw[1] = c.p ? ha_row8(c, 16 * it + 8) : make_uint4(0, 0, 0, 0);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ka, bq[it], acc);
            }
        }
        // rows 0..7 (elements 0..3 of both halves) and rows 8..15 (elements 4..7)
        float lo = fmaxf(fmaxf(acc[0], acc[1]), fmaxf(acc[2], acc[3])), hi = fmaxf(fmaxf(acc[4], acc[5]), fmaxf(acc[6], acc[7]));
        lo = fmaxf(lo, __shfl_xor_sync(HA_FULL, lo, 16));
        hi = fmaxf(hi, __shfl_xor_sync(HA_FULL, hi, 16));
        if (PARTS) {
            m = fmaxf(m, fmaxf(lo, hi));
            if ((p + 1) % (PARTS ? PARTS : 1) == 0) {
                if (lane < HA_Q) logits[(h * HA_Q + lane) * xmax + p / (PARTS ? PARTS : 1)] = m * scale;
                m = -INFINITY;
            }
        } else if (lane < HA_Q) {
            logits[(h * HA_Q + lane) * xmax + x] = lo * scale;
            if (x + 1 < X) logits[(h * HA_Q + lane) * xmax + x + 1] = hi * scale;
        }
    }
#else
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
            c0 = fmaxf(c0, __shfl_xor_sync(HA_FULL, c0, step));
            c1 = fmaxf(c1, __shfl_xor_sync(HA_FULL, c1, step));
            c2 = fmaxf(c2, __shfl_xor_sync(HA_FULL, c2, step));
            c3 = fmaxf(c3, __shfl_xor_sync(HA_FULL, c3, step));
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
#endif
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
#if defined(GGML_USE_HIP)
    // without matrix instructions: 16 lanes per entry, 8 dimensions each, two entries per warp (the products are small)
    const int N = lay->N, lane = threadIdx.x & 31, side = lane >> 4, j = (lane & 15) * 8, warps = blockDim.x >> 5;
    const int pairs = (N + 1) / 2;
    float qv[HA_Q][8];
    int head = -1;
    for (int i = blockIdx.x * warps + (threadIdx.x >> 5); i < H * pairs; i += gridDim.x * warps) {
        const int h = i / pairs, x = (i % pairs) * 2 + side;
        if (h != head) {
            head = h;
#pragma unroll
            for (int a = 0; a < HA_Q; a++)
#pragma unroll
                for (int e = 0; e < 8; e++) qv[a][e] = __half2float(__float2half(q[(h * HA_Q + a) * 128 + j + e]));  // f16, as the mma path and full attention
        }
        const float extra = x < N ? bias[h * nmax + x] : HA_OUT;
        float s[HA_Q];
#pragma unroll
        for (int a = 0; a < HA_Q; a++) s[a] = 0;
        long long row = extra > HA_OUT ? rows[h * nmax + x] : 0;
        uint4 r = make_uint4(0, 0, 0, 0);
        if (K.folded > 0) {                         // the lanes swap bytes: all of them, whatever their rows are
            ha_early_pl e = {0, 0, __float2half(0.0f)};
            if (extra > HA_OUT && row < K.folded) e = ha_plane8_early(ha_folded_item(K, h, row), (int)(row % HA_CLUSTER), lane & 15);
            r = ha_plane8_late(e, lane & 15);
        }
        if (extra > HA_OUT) {
            if (row >= K.folded) {
                ha_at at;
                if (row < K.capacity) at = ha_cell(K, h, row);
                else at.p = (const char *)(K.sum + (h * K.total + row - K.capacity) * 128);
                r = at.p ? ha_row8(at, j) : make_uint4(0, 0, 0, 0);
            }
            const half * kx = (const half *) &r;
#pragma unroll
            for (int e = 0; e < 8; e++) {
                const float k = __half2float(kx[e]);
#pragma unroll
                for (int a = 0; a < HA_Q; a++) s[a] += qv[a][e] * k;
            }
        }
        // the sums over the 16 lanes, folded together: at each step a lane keeps half of the queries and gives the others to
        // its partner, 8 exchanges instead of 4 for each query. Lane l ends with query l % 8
        float f[8];
#pragma unroll
        for (int a = 0; a < 8; a++) f[a] = a < HA_Q ? s[a] : 0.0f;
#pragma unroll
        for (int step = 1; step < 8; step <<= 1) {
            const bool odd = lane & step;
#pragma unroll
            for (int a = 0; a < 4 / step; a++)
                f[a] = (odd ? f[2 * a + 1] : f[2 * a]) + __shfl_xor_sync(HA_FULL, odd ? f[2 * a] : f[2 * a + 1], step);
        }
        const float sum = f[0] + __shfl_xor_sync(HA_FULL, f[0], 8);
        const int a = lane & 7;
        if ((lane & 15) < HA_Q && x < N) {
            float b = 0;
            if (E.table && extra > HA_OUT) b = E.table[(h * HA_Q + a) * E.head_stride + (row < K.capacity ? E.idx[row] : E.far)];
            const float l = extra > HA_OUT ? sum * scale + extra + b : HA_OUT;
            logits[(h * HA_Q + a) * nmax + x] = l;
        }
    }
#else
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
#pragma unroll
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
#pragma unroll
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
            const float l0 = extra[e] > HA_OUT ? u * scale + extra[e] + b0 : HA_OUT, l1 = extra[e] > HA_OUT ? v * scale + extra[e] + b1 : HA_OUT;
            logits[(h * HA_Q + n) * nmax + x] = l0;
            if (n + 1 < HA_Q) logits[(h * HA_Q + n + 1) * nmax + x] = l1;
        }
    }
#endif
}

// part[h, p, a, j] = sum over part p of the list of exp(logit - m) * value, with m the largest logit of the part, and
// meta[h, p, a] = (m, sum of exp(logit - m)): ha_join puts the parts together (no separate softmax pass)
// PLAIN: ha_plain(V)
template <bool PLAIN>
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
    ha_early asked[128 / 16];
#pragma unroll
    for (int i = 0; i < 128 / 16; i++) {
        if constexpr (PLAIN) asked[i] = ha_get8_early(V, h, list[r + 16 * i], j * 8);
        else raw[i] = ha_get8(V, h, list[r + 16 * i], j * 8);
    }
    if (warp < HA_Q) {                              // warp a: largest logit of query head a in this part
        float m = HA_OUT;
        for (int x = lane; x < 128; x += 32) m = fmaxf(m, weights[x * HA_Q + warp]);
        for (int step = 1; step < 32; step <<= 1) m = fmaxf(m, __shfl_xor_sync(HA_FULL, m, step));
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
        for (int step = 1; step < 32; step <<= 1) sum += __shfl_xor_sync(HA_FULL, sum, step);
        if (lane == 0) meta[(h * parts + blockIdx.y) * HA_Q + warp] = make_float2(top[warp], sum);
    }
    if constexpr (PLAIN)
#pragma unroll
        for (int i = 0; i < 128 / 16; i++) raw[i] = ha_get8_late(asked[i]);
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
        for (int e = 0; e < 8; e++) acc[a][e] += __shfl_xor_sync(HA_FULL, acc[a][e], 16);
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
            for (int step = 1; step < 32; step <<= 1) d += __shfl_xor_sync(HA_FULL, d, step);
            if (SPREAD) {
                for (int step = 1; step < 32; step <<= 1) s += __shfl_xor_sync(HA_FULL, s, step);
                d += spread * sqrtf(s);
            }
            if (lane == 0) logits[(h * qn + g * HA_Q + a) * xmax + x] = d * scale;
        }
    }
}

#if defined(GGML_USE_HIP) && defined(RDNA3)
// the row at c as halves, 16 dimensions each
__device__ __forceinline__ void ha_wmma_keys(const ha_at & c, ha_h16 * ka) {
    if (c.p && c.fmt == HA_FMT_Q8 && ((size_t) c.p & 7) == 0) {
#pragma unroll
        for (int tb = 0; tb < 4; tb++) {
            uint32_t w[8][2];
            ha_q8_block(c.p, tb, w);
#pragma unroll
            for (int i = 0; i < 8; i++) {
                ((uint32_t *) &ka[2 * tb + i / 4])[i % 4 * 2] = w[i][0];
                ((uint32_t *) &ka[2 * tb + i / 4])[i % 4 * 2 + 1] = w[i][1];
            }
        }
        return;
    }
#pragma unroll
    for (int it = 0; it < 8; it++) {
        uint4 * kw = (uint4 *) &ka[it];
        kw[0] = c.p ? ha_row8(c, 16 * it) : make_uint4(0, 0, 0, 0);
        kw[1] = c.p ? ha_row8(c, 16 * it + 8) : make_uint4(0, 0, 0, 0);
    }
}
#endif

// the size of the launch of ha_scan_many. The queries are staged once per block: on AMD GPUs more pairs share that
#if defined(GGML_USE_HIP)
#define HA_MANY_PAIRS (HA_BLOCK / 32 * 8)
#else
#define HA_MANY_PAIRS (HA_BLOCK / 32)
#endif
#define HA_MANY_SHARED(G) (((G) + 1) / 2 * 4096)

// as ha_scan, for G query tokens: blocks (pairs of clusters, key head); the query fragments of the head are staged in
// shared memory, the keys of a pair are multiplied with all of them
template <int PARTS>
static __global__ void ha_scan_many(const float * q, long long gstride, int G, const ha_rows K, const int * lists, const ha_lay * lay, int lv,
                             float * logits, int H, int kmax, int xmax, float scale) {
    extern __shared__ uint32_t frag[];                  // [G][8][2][32]
    const int h = blockIdx.y, X = lay->X[lv], qn = HA_Q * G, pairs = PARTS ? X : (X + 1) / 2;      // PARTS: one candidate at a time
#if defined(GGML_USE_HIP) && defined(RDNA3)
    // WMMA as in ha_scan, 16 of the qn queries at a time: shared memory has them as halves, [batches * 16][128]
    const int r = threadIdx.x & 15, warp = threadIdx.x >> 5, warps = blockDim.x >> 5, batches = (qn + 15) / 16;
    uint4 * staged = (uint4 *) frag;
    for (int i = threadIdx.x; i < batches * 256; i += blockDim.x) {
        const int n = i / 16, from = min(n, qn - 1);
        const float4 * x = (const float4 *)(q + from / HA_Q * gstride + (h * HA_Q + from % HA_Q) * 128 + i % 16 * 8);
        const float4 a = x[0], b = x[1];
        const half2 v[4] = {__floats2half2_rn(a.x, a.y), __floats2half2_rn(a.z, a.w), __floats2half2_rn(b.x, b.y), __floats2half2_rn(b.z, b.w)};
        staged[i] = n < qn ? *(const uint4 *) v : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();
    const ha_ids ids = ha_ids_of(*lay, lists, lv, H, kmax);
    constexpr int parts = PARTS ? PARTS : 1;
    for (int p = blockIdx.x * warps + warp; p < pairs; p += gridDim.x * warps) {
        const int x = PARTS ? p : 2 * p, other = x + 1 < X ? x + 1 : x;
        ha_h16 ka[parts][8];
        const bool planes = !PARTS && K.kbits == 3;     // as ha_scan_kp
        if (planes) {
            ha_kp_row<3> R;
            ha_kp_get<3>(R, K, h, (long long) ids.at(h, r < 8 ? x : other) * HA_CLUSTER + (r & 7));
            ha_kp_keys3(R, ka[0]);
        } else
#pragma unroll
        for (int i = 0; i < parts; i++)
            ha_wmma_keys(ha_cell(K, h, PARTS ? ((long long) ids.at(h, x) * PARTS + i) * 16 + r
                                             : (long long) ids.at(h, r < 8 ? x : other) * HA_CLUSTER + (r & 7)), ka[i]);
        for (int b = 0; b < batches; b++) {
            const uint4 * mine = staged + (b * 16 + r) * 16;
            ha_f8 acc[parts];
#pragma unroll
            for (int i = 0; i < parts; i++) acc[i] = (ha_f8){0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int it = 0; it < 8; it++) {
                ha_h16 bq;
                ((uint4 *) &bq)[0] = mine[2 * it];
                ((uint4 *) &bq)[1] = mine[2 * it + 1];
#pragma unroll
                for (int i = 0; i < parts; i++) acc[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ka[i][it], bq, acc[i]);
            }
            // rows 0..7 (elements 0..3 of both halves of the wave) and rows 8..15 (elements 4..7)
            float lo = -INFINITY, hi = -INFINITY;
#pragma unroll
            for (int i = 0; i < parts; i++) {
                lo = fmaxf(lo, fmaxf(fmaxf(acc[i][0], acc[i][1]), fmaxf(acc[i][2], acc[i][3])));
                hi = fmaxf(hi, fmaxf(fmaxf(acc[i][4], acc[i][5]), fmaxf(acc[i][6], acc[i][7])));
            }
            if (PARTS) lo = hi = fmaxf(lo, hi);
            lo = fmaxf(lo, __shfl_xor_sync(HA_FULL, lo, 16));
            if (!PARTS) hi = fmaxf(hi, __shfl_xor_sync(HA_FULL, hi, 16));
            const int n = b * 16 + r;
            if ((threadIdx.x & 31) < 16 && n < qn) {
                float * l = logits + (long long)(h * qn + n) * xmax + x;
                l[0] = lo * scale;
                if (!PARTS && x + 1 < X) l[1] = hi * scale;
            }
        }
    }
#else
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
                    m0 = fmaxf(m0, __shfl_xor_sync(HA_FULL, m0, step));
                    m1 = fmaxf(m1, __shfl_xor_sync(HA_FULL, m1, step));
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
                c0 = fmaxf(c0, __shfl_xor_sync(HA_FULL, c0, step));
                c1 = fmaxf(c1, __shfl_xor_sync(HA_FULL, c1, step));
                c2 = fmaxf(c2, __shfl_xor_sync(HA_FULL, c2, step));
                c3 = fmaxf(c3, __shfl_xor_sync(HA_FULL, c3, step));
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
#endif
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
                many<<<dim3(ha_blocks(subs > 8 ? Xb : pairs, HA_MANY_PAIRS), H), HA_BLOCK, HA_MANY_SHARED(Q.G), st>>>(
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
    if (Q.G == 1) {
#if defined(GGML_USE_HIP)
        const auto scan = K.kbits > 0 ? ha_scan<0, true> : ha_scan<0>;
#else
        const auto scan = ha_scan<0>;
#endif
        scan<<<(H * (((Xc + 1) / 2 + HA_SCAN_ITEMS - 1) / HA_SCAN_ITEMS) + HA_BLOCK / 32 - 1) / (HA_BLOCK / 32), HA_BLOCK, 0, st>>>(   // each warp runs once: no limit on the blocks
            Q.q, K, S.lists, lay, HA_C, S.logits, H, S.kmax, S.xmax, scale);
    } else
        ha_scan_many<0><<<dim3(ha_blocks((Xc + 1) / 2, HA_MANY_PAIRS), H), HA_BLOCK, HA_MANY_SHARED(Q.G), st>>>(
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
