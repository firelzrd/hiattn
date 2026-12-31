// Indexed attention of the full layers (INK_HIA=0: off): attention over the rows that ha3::ha_choose_all listed (recent cells,
// summaries, cells of the chosen clusters), for the G rows of a step at once. The rows of a step choose together, so the
// list and the keys and values are read once. Included from engine.cu after kernels/attention_tb3.cuh.
// The drafter's global layer runs through the same kernels, without bias, sink, gate and masks (R, S, P null).
// Differences from attention over all keys: the summaries only; the last REL cells, the only ones with a relative bias,
// are always read exactly.

struct HiaSizes { int read[4], open[4]; };

// the layouts for the step whose first row is at posp[0]: one per quarter of the full applications
__global__ void k_hia_plan(const int* posp, int G, ha_lay* lays, HiaSizes z, int near) {
    const int t = threadIdx.x;
    if (t >= 4) return;
    ha_lay o;
    ha_layout(posp[0] + G, 1, z.read[t], true, near, z.open[t], o);
    lays[t] = o;
}

struct A_hia {
    const float *Q, *R, *projT, *S, *P;   // as in A_attn_tb, at row 0
    bf16* AO;
    const int* posp;                      // position of each row
    ha_rows K, V;                         // head 0 = KV head kv0
    const ha_lay* lay;
    const int* rows;                      // the list [KV head][nmax]
    const float* bias;
    float* w;                             // logits [KV head][G * GQ][wmax]
    float* part;                          // [KV head][parts][G * GQ][HD]
    float2* meta;                         // [KV head][parts][G * GQ]
    int G, kv0, ldp, nmax, wmax;
};

// logits of the listed rows: grid (blocks, KV head), 256 threads, a warp per 16 entries
__global__ void __launch_bounds__(256) k_hia_logits(const __grid_constant__ A_hia A) {
    __shared__ uint32_t frag[VR * 8 * 2][32];
    __shared__ float rel[VR * GQ][DREL];
    const ha_lay& L = *A.lay;
    const int h = blockIdx.y, kvh = A.kv0 + h, N = L.N, G = A.G;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5, g8 = lane >> 2, t = lane & 3;
    for (int g = warp; g < G; g += warps) {
        uint32_t b[8][2];
        ha3::ha_query_frag(A.Q + (size_t)g * QD + (size_t)kvh * GQ * HD, g8, t, b);
#pragma unroll
        for (int it = 0; it < 8; it++)
#pragma unroll
            for (int e = 0; e < 2; e++) frag[(g * 8 + it) * 2 + e][lane] = b[it][e];
    }
    for (int i = threadIdx.x; A.R && i < G * GQ * DREL; i += blockDim.x) {
        const int qv = i / DREL;
        rel[qv][i % DREL] = A.R[((size_t)(qv / GQ) * NQ + kvh * GQ + qv % GQ) * DREL + i % DREL];
    }
    __syncthreads();
    const float scale = 1.f / sqrtf((float)HD);
    for (int p = blockIdx.x * warps + warp; p < (N + 15) / 16; p += gridDim.x * warps) {
        float extra[2];
        ha_at at[2];
#pragma unroll
        for (int e = 0; e < 2; e++) {
            const int x = p * 16 + g8 + 8 * e;
            extra[e] = x < N ? A.bias[h * A.nmax + x] : HA_OUT;
            if (extra[e] > HA_OUT) {
                const long long row = A.rows[h * A.nmax + x];
                if (row < A.K.capacity) at[e] = ha_cell(A.K, h, row);
                else at[e].p = (const char*)(A.K.sum + (h * A.K.total + row - A.K.capacity) * HD);
            }
        }
        uint32_t a[8][4];
        ha_key_frag(at[0], at[1], t, a);
        const int n = 2 * t;   // query heads n and n + 1
        for (int g = 0; g < G; g++) {
            float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#pragma unroll
            for (int it = 0; it < 8; it++)
                HA_MMA(c0, c1, c2, c3, a[it][0], a[it][1], a[it][2], a[it][3], frag[(g * 8 + it) * 2][lane], frag[(g * 8 + it) * 2 + 1][lane]);
            if (n >= GQ) continue;
#pragma unroll
            for (int e = 0; e < 2; e++) {
                const int x = p * 16 + g8 + 8 * e;
                if (x >= N) continue;
                float v[2] = {e ? c2 : c0, e ? c3 : c1};
                const int dist = A.R && x < L.recent ? A.posp[g] - (L.lo_cell + x) : REL;
                const bool ok = extra[e] > HA_OUT && dist >= 0;
#pragma unroll
                for (int m = 0; m < 2; m++) {
                    if (n + m >= GQ) continue;
                    float b = 0.f;
                    if (ok && dist < REL) {
                        const float4* pt = (const float4*)(A.projT + (size_t)dist * DREL);
                        const float* r = rel[g * GQ + n + m];
#pragma unroll
                        for (int i = 0; i < DREL / 4; i++) {
                            const float4 q = pt[i];
                            b += r[4 * i] * q.x + r[4 * i + 1] * q.y + r[4 * i + 2] * q.z + r[4 * i + 3] * q.w;
                        }
                    }
                    A.w[((size_t)h * G * GQ + g * GQ + n + m) * A.wmax + x] = ok ? v[m] * scale + extra[e] + b : HA_OUT;
                }
            }
        }
    }
}

// as ha_weighted, for the rows of the step: grid (KV head, part), 256 threads; the 128 values are read once
__global__ void __launch_bounds__(256) k_hia_weighted(const __grid_constant__ A_hia A) {
    __shared__ int list[128];
    __shared__ float weights[VR * GQ][128];
    __shared__ float4 red[8][GQ * 2][16];
    const ha_lay& L = *A.lay;
    const int N = L.N, parts = L.parts, h = blockIdx.x, from = blockIdx.y * 128, nq = A.G * GQ;
    if ((int)blockIdx.y >= parts) return;
    const int t = threadIdx.x, j = t % 16, r = t / 16, lane = t & 31, warp = t >> 5;
    for (int i = t; i < nq * 128; i += 256) {
        const int x = from + i % 128;
        weights[i / 128][i % 128] = x < N ? A.w[((size_t)h * nq + i / 128) * A.wmax + x] : HA_OUT;
    }
    if (t < 128) list[t] = from + t < N ? A.rows[h * A.nmax + from + t] : 0;
    __syncthreads();
    uint4 raw[8];
#pragma unroll
    for (int i = 0; i < 8; i++) raw[i] = ha_get8(A.V, h, list[r + 16 * i], j * 8);
    for (int q = warp; q < nq; q += 8) {
        float m = HA_OUT;
        for (int x = lane; x < 128; x += 32) m = fmaxf(m, weights[q][x]);
        for (int step = 1; step < 32; step <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, step));
        float sum = 0.f;
        for (int x = lane; x < 128; x += 32) {
            const float l = weights[q][x], e = l > HA_OUT ? expf(l - m) : 0.f;
            weights[q][x] = e;
            sum += e;
        }
        for (int step = 1; step < 32; step <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, step);
        if (lane == 0) A.meta[((size_t)h * parts + blockIdx.y) * nq + q] = make_float2(m, sum);
    }
    __syncthreads();
    for (int g = 0; g < A.G; g++) {
        float acc[GQ][8] = {{0.f}};
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const half* x = (const half*)&raw[i];
#pragma unroll
            for (int a = 0; a < GQ; a++) {
                const float wx = weights[g * GQ + a][r + 16 * i];
#pragma unroll
                for (int e = 0; e < 8; e++) acc[a][e] += wx * __half2float(x[e]);
            }
        }
#pragma unroll
        for (int a = 0; a < GQ; a++)
#pragma unroll
            for (int e = 0; e < 8; e++) acc[a][e] += __shfl_xor_sync(0xffffffffu, acc[a][e], 16);
        if (lane < 16)
#pragma unroll
            for (int a = 0; a < GQ; a++)
#pragma unroll
                for (int u = 0; u < 2; u++) red[warp][a * 2 + u][lane] = make_float4(acc[a][u * 4], acc[a][u * 4 + 1], acc[a][u * 4 + 2], acc[a][u * 4 + 3]);
        __syncthreads();
        float* out = A.part + (((size_t)h * parts + blockIdx.y) * nq + g * GQ) * HD;
        for (int i = t; i < GQ * 2 * 16; i += 256) {
            const int aq = i / 16, jj = i % 16;
            float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (int w = 0; w < 8; w++) {
                const float4 v = red[w][aq][jj];
                s.x += v.x, s.y += v.y, s.z += v.z, s.w += v.w;
            }
            *(float4*)(out + (aq / 2) * HD + jj * 8 + (aq % 2) * 4) = s;
        }
        __syncthreads();   // red is used by the next row
    }
}

// the parts of one query head of one row, the sink, the output gate: grid (KV heads * GQ, G), 128 threads
#define HIA_PARTS 1024
__global__ void __launch_bounds__(128) k_hia_join(const __grid_constant__ A_hia A) {
    __shared__ float factor[HIA_PARTS];
    __shared__ float red[4];
    const int parts = A.lay->parts, h = blockIdx.x / GQ, a = blockIdx.x % GQ, g = blockIdx.y, nq = A.G * GQ, t = threadIdx.x;
    const int qh = (A.kv0 + h) * GQ + a, qv = g * GQ + a;
    const float sink = A.S ? A.S[(size_t)g * NQ + qh] : HA_OUT;
    float m = sink;
    for (int p = t; p < parts; p += 128) m = fmaxf(m, A.meta[((size_t)h * parts + p) * nq + qv].x);
    m = ha_block_max(m, red);
    float den = 0.f;
    for (int p = t; p < parts; p += 128) {
        const float2 s = A.meta[((size_t)h * parts + p) * nq + qv];
        factor[p] = expf(s.x - m);
        den += s.y * factor[p];
    }
    den = ha_block_sum(den, red) + (A.S ? expf(sink - m) : 0.f);
    float sum = 0.f;
    for (int p = 0; p < parts; p++) sum += A.part[(((size_t)h * parts + p) * nq + qv) * HD + t] * factor[p];
    const float gate = A.P ? 1.f / (1.f + expf(-A.P[(size_t)g * A.ldp + OFF_G + qh * HD + t])) : 1.f;
    A.AO[(size_t)g * QD + qh * HD + t] = __float2bfloat16(sum / den * gate);
}

// entries [from, to) of every head of a pool's map: -2, the cells are in VRAM; -1, they are in RAM and not in the pool
static __global__ void k_hia_home(int* map, int items, int H, int from, int to, int v) {
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < (long long)H * (to - from); i += gridDim.x * blockDim.x)
        map[(i / (to - from)) * items + from + i % (to - from)] = v;
}

// ---- prompts. The rows of a sub-chunk choose in pieces of HIA_PIECE rows (up to 16 of them, evenly spaced, with the last);
// then one launch reads every piece's list. k_hia_pattn is pf::k_pattn<false> over the entries of a list: its order is
// the recent cells (causal mask, relative bias), then rows that every query sees, with the log of the cells they stand for.
constexpr int HIA_PIECE = 128;
struct A_hia_pf {
    const float *Q, *R, *S, *P;   // as in pf::A_pattn
    int ldp;
    const __half* projT;
    int kv0, H;                   // the rank's KV heads
    int pos, T;
    __nv_bfloat16* AO;
    ha_rows K, V;
    const ha_lay* lays;           // [piece]
    const int* rows;              // [piece][H][nmax]
    const float* bias;
    int nmax, dg;
};
namespace pf {
template <bool BAR>   // BAR: see pf::k_pattn
__global__ void __launch_bounds__(384, 1) k_hia_pattn(const __grid_constant__ A_hia_pf a) {
    extern __shared__ __align__(16) uint8_t pasm[];
    __half* kvs = (__half*)pasm;   // [buf][K|V][PA_KT][PA_LD]
    float* Gs = (float*)(pasm + PA_NB * 2 * PA_KT * PA_LD * 2);
    const int qb = gridDim.x - 1 - blockIdx.x, kvh = a.kv0 + blockIdx.y;   // longest (last) query blocks first
    const int tid = threadIdx.x;
    __builtin_assume(tid < 384);
    const int w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int hq = kvh * GQ_ + (w >> 2);
    const int rq = qb * 64 + (w & 3) * 16;   // warp's first row (chunk-relative)
    const int tA = rq + g, tB = tA + 8;
    const bool vA = tA < a.T, vB = tB < a.T;
    const int pA = a.pos + tA, pB = a.pos + tB;
    float* G = Gs + w * 16 * PA_GW;
    uint32_t qa[8][4];
    uint32_t ra[4];
    {
        {
            const float* qA = a.Q + ((size_t)(vA ? tA : 0) * NQ + hq) * HD;
            const float* qB = a.Q + ((size_t)(vB ? tB : 0) * NQ + hq) * HD;
#pragma unroll
            for (int s = 0; s < 8; s++) {
                const int c = 16 * s + 2 * t;
                qa[s][0] = vA ? h2pack(qA[c] * QSC, qA[c + 1] * QSC) : 0u;
                qa[s][1] = vB ? h2pack(qB[c] * QSC, qB[c + 1] * QSC) : 0u;
                qa[s][2] = vA ? h2pack(qA[c + 8] * QSC, qA[c + 9] * QSC) : 0u;
                qa[s][3] = vB ? h2pack(qB[c + 8] * QSC, qB[c + 9] * QSC) : 0u;
            }
        }
        const float* rA_ = a.R + ((size_t)(vA ? tA : 0) * NQ + hq) * DREL;
        const float* rB_ = a.R + ((size_t)(vB ? tB : 0) * NQ + hq) * DREL;
        ra[0] = vA ? h2pack(rA_[2 * t] * L2E, rA_[2 * t + 1] * L2E) : 0u;
        ra[1] = vB ? h2pack(rB_[2 * t] * L2E, rB_[2 * t + 1] * L2E) : 0u;
        ra[2] = vA ? h2pack(rA_[8 + 2 * t] * L2E, rA_[9 + 2 * t] * L2E) : 0u;
        ra[3] = vB ? h2pack(rB_[8 + 2 * t] * L2E, rB_[9 + 2 * t] * L2E) : 0u;
    }
    const int piece = qb / (HIA_PIECE / 64), hl = blockIdx.y;
    const ha_lay& L = a.lays[piece];
    const int N = L.N, recent = L.recent, lo = L.lo_cell;
    const int* const rows = a.rows + ((size_t)piece * a.H + hl) * a.nmax;
    const float* const lbias = a.bias + ((size_t)piece * a.H + hl) * a.nmax;
    const int ntile = (N + PA_KT - 1) / PA_KT;
    const int wq0 = a.pos + rq;   // the warp's first query position
    // staging: 1,024 16 B chunks per tile (K then V, 32 entries x 16 chunks), 3 per thread; the entries' rows one tile earlier
    uint4 stg[3];
    int idx[3];
    float kbv = HA_OUT, kbs = HA_OUT;
    auto gidx = [&](int it) {
        const int K0 = it * PA_KT;
#pragma unroll
        for (int j = 0; j < 3; j++) {
            const int x = K0 + ((min(tid + 384 * j, 1023) & 511) >> 4);
            idx[j] = x < N ? rows[x] : 0;
        }
        kbv = tid < PA_KT && K0 + tid < N ? lbias[K0 + tid] : HA_OUT;
    };
    auto gload = [&]() {
        kbs = kbv;
#pragma unroll
        for (int j = 0; j < 3; j++) {
            const int i = min(tid + 384 * j, 1023);
            stg[j] = ha_get8(i < 512 ? a.K : a.V, hl, idx[j], (i & 15) * 8);
        }
    };
    __shared__ float kb[3][PA_KT];   // log2 of the cells an entry stands for, -inf: not in the list
    auto sstore = [&](int buf) {
#pragma unroll
        for (int j = 0; j < 3; j++) {
            const int i = tid + 384 * j;
            if (i < 1024) {
                const int kv = i >> 9, key = (i & 511) >> 4, ch = i & 15;
                *(uint4*)(kvs + ((buf * 2 + kv) * PA_KT + key) * PA_LD + ch * 8) = stg[j];
            }
        }
        if (tid < PA_KT) kb[buf][tid] = kbs > HA_OUT ? kbs * L2E : -INFINITY;
    };
    // [ink-pf-attn-mbar] 3 tile buffers with per-buffer full / empty mbarriers (one arrival per warp) instead of one
    // __syncthreads per tile: a warp may run up to one tile ahead of the slowest one, so the 3 warps of a scheduler
    // stop entering the softmax (no tensor work) in lockstep
    __shared__ uint64_t fullb[3], emptyb[3];
    if (tid == 0)
        for (int b = 0; b < 3; b++) mb_init(&fullb[b], 12), mb_init(&emptyb[b], 12);
    __syncthreads();
    gidx(0);
    gload();
    sstore(0);
    if (ntile > 1) {
        gidx(1);
        gload();
        sstore(1);
        if (ntile > 2) gidx(2);
    }
    __syncthreads();
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    float o[16][4];
#pragma unroll
    for (int j = 0; j < 16; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    int buf = 0, nb = 2, fph = 0, eph = 0;   // tile it in buffer buf; per-buffer phase bits of full[] / empty[]
    for (int it = 0; it < ntile; it++) {
        const int X0 = it * PA_KT, K0 = lo + X0;   // entries below `recent` are the cells lo + entry
        if (it + 2 < ntile) gload();
        if (it + 3 < ntile) gidx(it + 3);
        if (!BAR && it >= 2) {   // tiles >= 2 arrive on full[]
            mb_wait(&fullb[buf], (fph >> buf) & 1);
            fph ^= 1 << buf;
        }
        const bool live = rq < a.T;
        // [ink-pf-attn-spec] the tile body compiled for 3 cases (warp-uniform choice): M 2 = no mask, no bias (interior
        // tiles of global layers), 1 = no mask (bias computed), 0 = general
        auto tile = [&](auto MC) {
            constexpr int M = decltype(MC)::v;
            const __half* ks = kvs + (buf * 2 + 0) * PA_KT * PA_LD;
            const __half* vs = kvs + (buf * 2 + 1) * PA_KT * PA_LD;
            float sc[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; nt++) sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f;
#pragma unroll
            for (int s = 0; s < 8; s++)
#pragma unroll
                for (int pp = 0; pp < 2; pp++) {
                    const int mm = lane >> 3;
                    const int key = (2 * pp + (mm >> 1)) * 8 + (lane & 7), cc = 2 * s + (mm & 1);
                    uint32_t b0, b1, b2, b3;
                    ldm4(b0, b1, b2, b3, ks + key * PA_LD + cc * 8);
                    mma16(sc[2 * pp], qa[s], b0, b1);
                    mma16(sc[2 * pp + 1], qa[s], b2, b3);
                }
            // relative bias: distances d = q - k, warp range [wq0 - K0 - 31, wq0 + 15 - K0]
            const int dlo = wq0 - K0 - (PA_KT - 1);
            const bool bias = M != 2 && dlo < REL;
            if (bias) {
#pragma unroll
                for (int jt = 0; jt < PA_GW / 8; jt++) {
                    const int d = dlo + jt * 8 + g;
                    uint32_t b0 = 0u, b1 = 0u;
                    if (d >= 0 && d < REL) {
                        b0 = *(const uint32_t*)(a.projT + d * DREL + 2 * t);
                        b1 = *(const uint32_t*)(a.projT + d * DREL + 8 + 2 * t);
                    }
                    float gc[4] = {0.f, 0.f, 0.f, 0.f};
                    mma16(gc, ra, b0, b1);
                    G[g * PA_GW + jt * 8 + 2 * t] = gc[0];
                    G[g * PA_GW + jt * 8 + 2 * t + 1] = gc[1];
                    G[(g + 8) * PA_GW + jt * 8 + 2 * t] = gc[2];
                    G[(g + 8) * PA_GW + jt * 8 + 2 * t + 1] = gc[3];
                }
                __syncwarp();
            }
            {
            float mx[2] = {-INFINITY, -INFINITY};
            // no mask: every row valid, every key <= the first row, inside the last row's window
            const bool nomask = M != 0;
#pragma unroll
            for (int nt = 0; nt < 4; nt++)
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const int r = (e >> 1) ? g + 8 : g, c = nt * 8 + 2 * t + (e & 1);
                    float v = sc[nt][e] + kb[buf][c];
                    if (bias) v += G[r * PA_GW + r - c + (PA_KT - 1)];
                    if (!nomask) {
                        const int qp = (e >> 1) ? pB : pA, key = K0 + c;
                        const bool ok = ((e >> 1) ? vB : vA) && (X0 + c >= recent || key <= qp);
                        v = ok ? v : -INFINITY;
                    }
                    sc[nt][e] = v;
                    mx[e >> 1] = fmaxf(mx[e >> 1], v);
                }
            if (bias) __syncwarp();
#pragma unroll
            for (int h = 0; h < 2; h++) {
                mx[h] = fmaxf(mx[h], __shfl_xor_sync(0xffffffffu, mx[h], 1));
                mx[h] = fmaxf(mx[h], __shfl_xor_sync(0xffffffffu, mx[h], 2));
            }
            float cf[2];
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const float mn = fmaxf(m[h], mx[h]);
                cf[h] = ex2a(m[h] - mn);   // m = -inf: 0 (mn finite) / NaN guarded below
                if (mn == -INFINITY) cf[h] = 1.f;
                m[h] = mn;
            }
            float ps[2] = {0.f, 0.f};
#pragma unroll
            for (int nt = 0; nt < 4; nt++)
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const float mr = m[e >> 1] == -INFINITY ? 0.f : m[e >> 1];
                    const float pv = ex2a(sc[nt][e] - mr);
                    sc[nt][e] = pv;
                    ps[e >> 1] += pv;
                }
            l[0] = l[0] * cf[0] + ps[0];
            l[1] = l[1] * cf[1] + ps[1];
            // [ink-pf-attn-rskip] unmasked tiles: skip the O rescale when no row max of the warp moved (cf == 1 exactly:
            // multiplying by 1 is the identity, bit-exact)
            if (M == 0 || __any_sync(0xffffffffu, cf[0] != 1.f || cf[1] != 1.f))
#pragma unroll
            for (int j = 0; j < 16; j++) {
                o[j][0] *= cf[0];
                o[j][1] *= cf[0];
                o[j][2] *= cf[1];
                o[j][3] *= cf[1];
            }
            }
#pragma unroll
            for (int kk = 0; kk < 2; kk++) {
                uint32_t pa[4];
                pa[0] = h2pack(sc[2 * kk][0], sc[2 * kk][1]);
                pa[1] = h2pack(sc[2 * kk][2], sc[2 * kk][3]);
                pa[2] = h2pack(sc[2 * kk + 1][0], sc[2 * kk + 1][1]);
                pa[3] = h2pack(sc[2 * kk + 1][2], sc[2 * kk + 1][3]);
#pragma unroll
                for (int nd = 0; nd < 16; nd += 2) {
                    const int mm = lane >> 3;
                    const int key = 16 * kk + (mm & 1) * 8 + (lane & 7), dim = (nd + (mm >> 1)) * 8;
                    uint32_t b0, b1, b2, b3;
                    ldm4t(b0, b1, b2, b3, vs + key * PA_LD + dim);
                    mma16(o[nd], pa, b0, b1);
                    mma16(o[nd + 1], pa, b2, b3);
                }
            }
                };
        if (live) {
            const bool nm = rq + 15 < a.T && (X0 >= recent || (X0 + PA_KT <= recent && K0 + PA_KT - 1 <= wq0));
            if (nm && (X0 >= recent || wq0 - K0 - (PA_KT - 1) >= REL)) tile(PaM<2>{});
            else if (nm) tile(PaM<1>{});
            else tile(PaM<0>{});
        }
        __syncwarp();   // review2 L7: lane 0 arrives for the whole warp (barrier count 12 = warps): the warp's reads / stores first
        if (!BAR && lane == 0) mb_arrive(&emptyb[buf]);
        if (it + 2 < ntile) {   // buffer nb last held tile it - 1 (it >= 1)
            if (!BAR && it >= 1) {
                mb_wait(&emptyb[nb], (eph >> nb) & 1);
                eph ^= 1 << nb;
            }
            sstore(nb);
            __syncwarp();
            if (!BAR && lane == 0) mb_arrive(&fullb[nb]);
        }
        if (BAR) __syncthreads();   // every warp is done with tile `it` and tile it + 2 is stored
        buf = buf == 2 ? 0 : buf + 1;
        nb = nb == 2 ? 0 : nb + 1;
    }
    // finish: quad sums of l, sink, gate
#pragma unroll
    for (int h = 0; h < 2; h++) {
        l[h] += __shfl_xor_sync(0xffffffffu, l[h], 1);
        l[h] += __shfl_xor_sync(0xffffffffu, l[h], 2);
    }
#pragma unroll
    for (int h = 0; h < 2; h++) {
        const bool v = h ? vB : vA;
        if (!v) continue;
        const int tt = h ? tB : tA;
        const float sink = a.S[(size_t)tt * NQ + hq] * L2E;   // log2 units like the scores
        const float M = fmaxf(m[h], sink);
        const float sc_ = m[h] == -INFINITY ? 0.f : ex2a(m[h] - M);
        const float L = l[h] * sc_ + ex2a(sink - M);
        const float f = sc_ / L;
        const float* gp = a.P + (size_t)tt * a.ldp + OFF_G - a.dg + hq * HD;
        __nv_bfloat16* ao = a.AO + (size_t)tt * QD + hq * HD;
#pragma unroll
        for (int nd = 0; nd < 16; nd++) {
            const int d = nd * 8 + 2 * t;
            const float o0 = o[nd][2 * h] * f, o1 = o[nd][2 * h + 1] * f;
            const float g0 = gp[d], g1 = gp[d + 1];
            const float y0 = o0 * (1.f / (1.f + expf(-g0))), y1 = o1 * (1.f / (1.f + expf(-g1)));
            *(__nv_bfloat162*)(ao + d) = __floats2bfloat162_rn(y0, y1);
        }
    }
}
}  // namespace pf
