// VRAM copies of the older parts of a KV cache that lives in host memory (included by core.cuh).
// An item is a chunk of keys or a cluster of values of one key head. Right after a call has chosen its items, the missing
// ones are copied into the pool, in place of items not used for long. The host takes no part, so CUDA graphs can replay it.
#pragma once

#define HA_POOL_TRY 8           // slots a new item looks at: the one unused for longest is taken
#define HA_POOL_HMAX 64
#define HA_POOL_PAGE 8192

struct ha_pool_state {
    unsigned now;                                       // calls so far
    unsigned hand[2];
    int missing[2];                                     // entries of todo
    unsigned long long asked[2], missed[2], refused[2]; // totals, for the report
};

// [0]: keys, [1]: values
struct ha_pool {
    ha_pool_state * state = nullptr;
    char * data[2] = {nullptr, nullptr};
    unsigned * stamp[2] = {nullptr, nullptr};           // call of the last use
    int ** owner[2] = {nullptr, nullptr};               // the map entry that points to the slot
    int * todo[2] = {nullptr, nullptr};                 // map entries of the missing items
    unsigned * reads[2] = {nullptr, nullptr};           // the engine's: items chosen per HA_POOL_PAGE rows of the cache
    int slots[2] = {0, 0}, row_bytes[2] = {0, 0}, fmt[2] = {0, 0};
};

static int ha_pool_item(int kind) { return kind == 0 ? HA_CHUNK : HA_CLUSTER; }

// marks the chosen items that are in the pool, and lists the others
static __global__ void ha_pool_touch(const ha_rows R, const ha_pool P, int kind, const int * chosen, const ha_lay * lay, int H, int kmax) {
    const int n = kind == 0 ? lay->par[HA_C] : lay->read;
    const unsigned now = P.state->now;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < H * n; i += gridDim.x * blockDim.x) {
        const int it = chosen[(i / n) * kmax + i % n], at = (i / n) * R.items + it, slot = R.map[at];
        if (P.reads[kind]) atomicAdd(&P.reads[kind][(R.first + it * R.item) / HA_POOL_PAGE], 1u);
        if (slot >= 0) P.stamp[kind][slot] = now;
        else if (slot == -1) P.todo[kind][atomicAdd(&P.state->missing[kind], 1)] = at;     // -2: the cache itself is in VRAM
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) P.state->asked[kind] += H * n;
}

// another choice without a new ha_build
static __global__ void ha_pool_next(ha_pool_state * P) { P->now++; P->missing[0] = P->missing[1] = 0; }

// one block per missing item
static __global__ void ha_pool_fill(const ha_rows R, const ha_pool P, int kind) {
    __shared__ __align__(16) unsigned long long raw[16 * 32];       // 16 rows of up to 256 bytes
    __shared__ float errs[64 * 8];
    __shared__ int slot;
    const int t = threadIdx.x, missing = P.state->missing[kind], batch = R.item < 16 ? R.item : 16;
    const int words = (R.q8 ? 136 : 256) / 8, units = batch * 4, lanes = HA_BLOCK / units;
    const unsigned now = P.state->now;
    if (blockIdx.x == 0 && t == 0) P.state->missed[kind] += missing;
    for (int i = blockIdx.x; i < missing; i += gridDim.x) {
        const int at = P.todo[kind][i], h = at / R.items;
        const long long row0 = (long long)(at % R.items) * R.item;
        int * entry = (int *) R.map + at;
        if (t == 0) {
            const unsigned from = atomicAdd(&P.state->hand[kind], HA_POOL_TRY);
            unsigned oldest = now;
            slot = -1;
            for (unsigned e = 0; e < HA_POOL_TRY; e++) {
                const int s = (int)((from + e) % (unsigned) P.slots[kind]);
                const unsigned used = P.stamp[kind][s];
                if (used < oldest) { oldest = used; slot = s; }
            }
            if (slot >= 0 && atomicCAS(&P.stamp[kind][slot], oldest, now) != oldest) slot = -1;
            if (slot < 0) {
                atomicAdd(&P.state->refused[kind], 1ull);           // it is read where it is
            } else {
                int * old = P.owner[kind][slot];
                if (old) atomicCAS(old, slot, -1);
                P.owner[kind][slot] = entry;
            }
        }
        __syncthreads();
        const int s = slot;
        if (s >= 0) {
            char * to = P.data[kind] + (size_t) s * R.item_bytes;
            for (int r0 = 0; r0 < R.item; r0 += batch) {
                for (int w = t; w < batch * words; w += HA_BLOCK) {
                    const int r = w / words;
                    raw[r * 32 + w % words] = ((const unsigned long long *)(R.kv + (row0 + r0 + r) * R.cell_stride + h * R.head_stride))[w % words];
                }
                __syncthreads();
                const bool q8 = R.pool_fmt == HA_FMT_Q8 && !R.q8;
                if (R.pool_fmt != 2 && !q8) {
                    for (int w = t; w < batch * words; w += HA_BLOCK)
                        ((unsigned long long *)(to + (size_t)(r0 + w / words) * R.row_bytes))[w % words] = raw[w / words * 32 + w % words];
                } else {
                    // 32 dimensions of a row: levels +-s/2, +-3s/2, ..., with the s of least squared error of 8
                    float x[32], most = 0;
                    auto load = [&](int u) {
                        most = 0;
                        for (int j = 0; j < 32; j += 8) {
                            ha_at c;
                            c.p = (const char *)(raw + (u / 4) * 32);
                            c.fmt = R.bf16 ? HA_FMT_BF16 : R.q8;
                            const uint4 v = ha_row8(c, (u % 4) * 32 + j);
                            for (int e = 0; e < 8; e++) { x[j + e] = __half2float(((const half *) &v)[e]); most = fmaxf(most, fabsf(x[j + e])); }
                        }
                    };
                    auto step = [&](int c) { return most * (1.0f - 0.07f * c) / 7.5f; };
                    auto level = [&](float v, float d) { return fminf(fmaxf(floorf(v / d), -8.0f), 7.0f); };
                    if (q8 && t < units) {                          // 32 dimensions: a scale and 32 signed bytes
                        load(t);
                        char * o = to + (size_t)(r0 + t / 4) * R.row_bytes + (t % 4) * 34;
                        const half d = __float2half(most / 127);
                        const float f = __half2float(d);
                        *(half *) o = d;
                        for (int j = 0; j < 32; j++) o[2 + j] = (signed char)(f > 0 ? fminf(fmaxf(rintf(x[j] / f), -127.0f), 127.0f) : 0.0f);
                    }
                    if (!q8) load(t / lanes);
                    for (int c = t % lanes; !q8 && c < 8; c += lanes) {
                        const float d = step(c);
                        float err = 0;
                        if (most > 0) for (int j = 0; j < 32; j++) { const float y = (level(x[j], d) + 0.5f) * d - x[j]; err += y * y; }
                        errs[t / lanes * 8 + c] = err;
                    }
                    __syncthreads();
                    if (!q8 && t < units) {
                        load(t);
                        int c = 0;
                        for (int e = 1; e < 8; e++) if (errs[t * 8 + e] < errs[t * 8 + c]) c = e;
                        const float d = step(c);
                        unsigned short * o = (unsigned short *)(to + (size_t)(r0 + t / 4) * R.row_bytes + (t % 4) * 18);
                        *(half *) o = __float2half(d / 2);
                        for (int w = 0; w < 8; w++) {
                            unsigned v = 0;
                            for (int e = 0; e < 4; e++) v |= (most > 0 ? (unsigned)((int) level(x[4 * w + e], d) + 8) : 8u) << (4 * e);
                            o[1 + w] = (unsigned short) v;
                        }
                    }
                }
                __syncthreads();
            }
            __threadfence();
            if (t == 0) *entry = s;
        }
        __syncthreads();
    }
}

// HIATTN_POOL: MiB of VRAM for the copies (0: no pool); HIATTN_POOL_KEYS: percent of it for keys; HIATTN_POOL_BITS: 4, 8, or 16
// for copies in the format of the cache
static int ha_pool_env(const char * name, int otherwise) { return getenv(name) ? atoi(getenv(name)) : otherwise; }
static int & ha_pool_mb() { static int n = ha_pool_env("HIATTN_POOL", 0); return n; }     // the engine may set it

static int & ha_pool_bits() { static int n = ha_pool_env("HIATTN_POOL_BITS", 4); return n; }     // the same

static std::map<int, ha_pool> & ha_pools() { static std::map<int, ha_pool> all; return all; }

// nothing is in the pool any more; the maps are the caller's
static void ha_pool_reset(ha_pool & P) {
    for (int i = 0; i < 2; i++) {
        HA_CHECK(cudaMemset(P.stamp[i], 0, (size_t) P.slots[i] * sizeof(unsigned)));
        HA_CHECK(cudaMemset(P.owner[i], 0, (size_t) P.slots[i] * sizeof(int *)));
    }
    HA_CHECK(cudaDeviceSynchronize());          // the streams of the backend do not wait for a plain cudaMemset
}

static void ha_pool_free(ha_pool & P) {
    for (int i = 0; i < 2; i++) { cudaFree(P.data[i]); cudaFree(P.stamp[i]); cudaFree(P.owner[i]); cudaFree(P.todo[i]); }
    cudaFree(P.state);
    P = ha_pool();
}

// the pool of the device, made at its first use; nullptr: none
static ha_pool * ha_pool_for(int device, bool kq8, bool vq8) {
    if (ha_pool_mb() <= 0) return nullptr;
    auto & all = ha_pools();
    const auto it = all.find(device);
    if (it != all.end()) return it->second.state ? &it->second : nullptr;
    ha_pool & P = all[device];
    const int share = std::min(95, std::max(5, ha_pool_env("HIATTN_POOL_KEYS", 60))), bits = ha_pool_bits();
    const bool q8[2] = {kq8, vq8};
    bool ok = true;
    for (int i = 0; i < 2; i++) {
        P.fmt[i] = bits == 4 ? 2 : bits == 8 || q8[i];
        P.row_bytes[i] = P.fmt[i] == 2 ? 72 : P.fmt[i] == 1 ? 136 : 256;
        const size_t item = (size_t) P.row_bytes[i] * ha_pool_item(i), bytes = (size_t) ha_pool_mb() * 1048576 / 100 * (i == 0 ? share : 100 - share);
        P.slots[i] = (int)(bytes / (item + sizeof(unsigned) + sizeof(int *)));
        ok = ok && P.slots[i] > 0 && cudaMalloc(&P.data[i], P.slots[i] * item) == cudaSuccess
                && cudaMalloc(&P.stamp[i], P.slots[i] * sizeof(unsigned)) == cudaSuccess
                && cudaMalloc(&P.owner[i], P.slots[i] * sizeof(int *)) == cudaSuccess
                && cudaMalloc(&P.todo[i], (size_t) HA_POOL_HMAX * ha_budget() * (HA_CHUNK / HA_CLUSTER) * sizeof(int)) == cudaSuccess;
    }
    ok = ok && cudaMalloc(&P.state, sizeof(ha_pool_state)) == cudaSuccess && cudaMemset(P.state, 0, sizeof(ha_pool_state)) == cudaSuccess;
    if (!ok) {
        ha_pool_free(P);
        cudaGetLastError();
        fprintf(stderr, "hiattn: out of memory for the pool\n");
        return nullptr;
    }
    ha_pool_reset(P);
    fprintf(stderr, "hiattn: pool of %d MiB: %d chunks of keys, %d clusters of values, %d bits\n", ha_pool_mb(), P.slots[0], P.slots[1], bits);
    return &P;
}

// rows are looked up in the pool first
static void ha_pool_attach(ha_rows & R, const ha_pool & P, int kind, const int * map, long long capacity) {
    R.pool = P.data[kind];
    R.map = map;
    R.item = ha_pool_item(kind);
    R.items = (int)(capacity / R.item);
    R.row_bytes = P.row_bytes[kind];
    R.item_bytes = R.row_bytes * R.item;
    R.pool_fmt = P.fmt[kind] == 0 && R.bf16 ? HA_FMT_BF16 : P.fmt[kind];
}

// after the choice of items (lists of level 0 for keys, of the clusters for values), before they are read
static void ha_pool_admit(cudaStream_t st, const ha_rows & R, const ha_pool & P, int kind, const int * chosen, const ha_lay * lay, int H,
                          int kmax, int most) {
    const int blocks = (H * most + HA_BLOCK - 1) / HA_BLOCK;
    ha_pool_touch<<<blocks < 1 ? 1 : blocks, HA_BLOCK, 0, st>>>(R, P, kind, chosen, lay, H, kmax);
    ha_pool_fill<<<std::max(1, std::min(H * most, 512)), HA_BLOCK, 0, st>>>(R, P, kind);
}

// what was asked of the pool since the last report
static void ha_pool_report(int device) {
    static std::map<int, ha_pool_state> last;
    const auto it = ha_pools().find(device);
    if (it == ha_pools().end() || !it->second.state) return;
    ha_pool_state s, & o = last[device];
    HA_CHECK(cudaDeviceSynchronize());
    HA_CHECK(cudaMemcpy(&s, it->second.state, sizeof(s), cudaMemcpyDeviceToHost));
    fprintf(stderr, "hiattn: pool:");
    for (int i = 0; i < 2; i++) {
        const double asked = (double)(s.asked[i] - o.asked[i]), missed = (double)(s.missed[i] - o.missed[i]);
        fprintf(stderr, " %s asked %.0f missed %.0f (%.2f%%) refused %llu%s", i ? "values" : "keys", asked, missed,
                asked > 0 ? 100 * missed / asked : 0.0, s.refused[i] - o.refused[i], i ? "\n" : ";");
    }
    o = s;
}
