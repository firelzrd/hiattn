// Closed chunks in a store of our own (included by core.cuh), in two planes: the upper 4 bits of every number with the
// scales, which are enough for a coarser read, and the lower 4 bits. An item is a chunk of keys or a cluster of values of one
// key head. The maps say where the planes of an item are, so that they can be moved on their own.
// The host closes chunks between graphs, as it knows which cells were written; until then they are read from the cache.
#pragma once

#if !defined(GGML_CUDA_NO_VMM) && !defined(GGML_USE_HIP)
#include <cuda.h>
#endif
#include <climits>
#include <vector>

// HIATTN_PLANES=1: use the store
static bool ha_planes_on() {
    static const bool on = getenv("HIATTN_PLANES") && atoi(getenv("HIATTN_PLANES")) != 0;
    return on;
}
// HIATTN_LOWER=0: the lower plane is not read, to see what is lost without it; 1: it is even read from RAM, which is slow.
// Default: only if it is in VRAM
static bool ha_planes_lower(bool in_ram) {
    static const int v = getenv("HIATTN_LOWER") ? atoi(getenv("HIATTN_LOWER")) != 0 : -1;
    return v < 0 ? !in_ram : v != 0;
}
// HIATTN_KEY_ROWS=1: keys with a scale per row and 32 dimensions, as values. Default: a range per dimension of the chunk,
// which keys with a few large dimensions need to survive on their upper bits
static bool ha_planes_key_rows() {
    static const bool on = getenv("HIATTN_KEY_ROWS") && atoi(getenv("HIATTN_KEY_ROWS")) != 0;
    return on;
}

static int ha_plane_cells(int kind) { return kind == 0 ? HA_CHUNK : HA_CLUSTER; }
static int ha_plane_fmt(int kind) { return kind == 0 && !ha_planes_key_rows() ? HA_FMT_DIMS : HA_FMT_ROWS; }
static size_t ha_plane_bytes(int kind, bool lower) {
    const size_t cells = ha_plane_cells(kind);
    return lower ? cells * 64 : ha_plane_fmt(kind) == HA_FMT_DIMS ? 512 + cells * 64 : cells * 72;
}

// chunks [from, from + n) of all heads into the slots of their items: slots [2][n][H][items per chunk], first those of the
// upper plane; lower slot -1: that plane is dropped. in_order: the lower planes are written one after the other, not to
// their slots. One block per (chunk, head)
static __global__ void ha_close(const ha_rows R, char * up, char * low, int * up_map, int * low_map, const int * slots, int from, int n,
                                int H, int fmt, int cells, int up_bytes, int low_bytes, bool in_order) {
    __shared__ union { half x[HA_CHUNK][128]; uint4 w[HA_CHUNK][16]; } S;
    __shared__ float least[128], step[128];
    const int t = threadIdx.x, per = HA_CHUNK / cells;
    for (int p = blockIdx.x; p < n * H; p += gridDim.x) {
        const int c = p / H, h = p % H;
        const long long row0 = (long long)(from + c) * HA_CHUNK;
        const int * su = slots + (size_t) p * per, * sl = su + (size_t) n * H * per;
        if (fmt == HA_FMT_DIMS) {
            for (int i = t; i < HA_CHUNK * 16; i += HA_BLOCK) S.w[i / 16][i % 16] = ha_get8(R, h, row0 + i / 16, i % 16 * 8);
            __syncthreads();
            char * u = up + (size_t) su[0] * up_bytes, * l = low + (size_t)(in_order ? p : sl[0]) * low_bytes;
            if (t < 128) {
                float a = 1e30f, b = -1e30f;
                for (int i = 0; i < HA_CHUNK; i++) { const float v = __half2float(S.x[i][t]); a = fminf(a, v); b = fmaxf(b, v); }
                const half ha = __float2half(a), hs = __float2half((b - a) / 255);
                ((half *) u)[t] = ha;
                ((half *) u)[128 + t] = hs;
                least[t] = __half2float(ha);
                step[t] = __half2float(hs);
            }
            __syncthreads();
            const bool keep = sl[0] >= 0;
            for (int i = t; i < HA_CHUNK * 32; i += HA_BLOCK) {
                const int r = i / 32, j = i % 32 * 4;
                unsigned hi = 0, lo = 0;
                for (int e = 0; e < 4; e++) {
                    const float s = step[j + e];
                    const unsigned v = s > 0 ? (unsigned) fminf(255, fmaxf(0, rintf((__half2float(S.x[r][j + e]) - least[j + e]) / s))) : 0;
                    hi |= (v >> 4) << (4 * e);
                    lo |= (v & 15) << (4 * e);
                }
                ((unsigned short *)(u + 512))[i] = (unsigned short) hi;
                if (keep) ((unsigned short *) l)[i] = (unsigned short) lo;
            }
        } else {
            for (int i = t; i < HA_CHUNK * 4; i += HA_BLOCK) {     // 32 dimensions of a row
                const int r = i / 4, b = i % 4;
                const char * row = R.kv + (row0 + r) * R.cell_stride + h * R.head_stride;
                char * u = up + (size_t) su[r / cells] * up_bytes + r % cells * 72 + b * 18;
                const bool keep = sl[r / cells] >= 0;
                char * l = low + (size_t)(in_order ? p * per + r / cells : sl[r / cells]) * low_bytes + r % cells * 64 + b * 16;
                float s = 0;
                if (!R.q8) {
                    for (int j = 0; j < 32; j++) s = fmaxf(s, fabsf(__half2float(((const half *) row)[32 * b + j])));
                    s = __half2float(__float2half(s / 127));
                }
                *(half *) u = R.q8 ? *(const half *)(row + b * 34) : __float2half(s);
                for (int w = 0; w < 8; w++) {
                    unsigned hi = 0, lo = 0;
                    for (int e = 0; e < 4; e++) {
                        const int j = 4 * w + e;
                        const int x = R.q8 ? ((const signed char *)(row + b * 34 + 2))[j]
                                           : s > 0 ? (int) fminf(127, fmaxf(-127, rintf(__half2float(((const half *) row)[32 * b + j]) / s))) : 0;
                        const unsigned v = (unsigned)(x + 128);
                        hi |= (v >> 4) << (4 * e);
                        lo |= (v & 15) << (4 * e);
                    }
                    ((unsigned short *)(u + 2))[w] = (unsigned short) hi;
                    if (keep) ((unsigned short *) l)[w] = (unsigned short) lo;
                }
            }
        }
        for (int i = t; i < per; i += HA_BLOCK) {
            const size_t at = (size_t) h * R.items + (size_t)(from + c) * per + i;
            up_map[at] = su[i];
            low_map[at] = sl[i];
        }
        __syncthreads();
    }
}

// the way back: chunks [from, from + n) into the cache, as well as their planes tell. One block per (chunk, head)
// a pruned item gets the mean of its chunk, at row mean + chunk of the summaries
static __global__ void ha_reopen(const ha_rows R, int from, int n, int H, long long mean) {
    const int t = threadIdx.x;
    for (int p = blockIdx.x; p < n * H; p += gridDim.x) {
        const int h = p % H;
        const long long row0 = (long long)(from + p / H) * HA_CHUNK;
        for (int i = t; i < HA_CHUNK * 4; i += HA_BLOCK) {         // 32 dimensions of a row
            const int b = i % 4;
            const long long row = row0 + i / 4;
            const ha_at c = ha_cell(R, h, row);
            char * to = (char *) R.kv + row * R.cell_stride + h * R.head_stride;
            const bool pruned = R.up && R.up[h * R.items + (int)(row / R.item)] == HA_PRUNED;
            if (c.fmt < HA_FMT_ROWS && !pruned) continue;           // it has never left
            float x[32], most = 0;
            for (int j = 0; j < 32; j += 8) {
                const uint4 w = pruned ? *(const uint4 *)(R.sum + (h * R.total + mean + row / HA_CHUNK) * 128 + 32 * b + j) : ha_row8(c, 32 * b + j);
                for (int e = 0; e < 8; e++) { x[j + e] = __half2float(((const half *) &w)[e]); most = fmaxf(most, fabsf(x[j + e])); }
            }
            if (!R.q8) {
                for (int j = 0; j < 32; j++) ((half *) to)[32 * b + j] = __float2half(x[j]);
                continue;
            }
            // the scale of the rows is kept, so that they come back as they were
            const half d = c.fmt == HA_FMT_ROWS && !pruned ? *(const half *)(c.p + b * 18) : __float2half(most / 127);
            const float s = __half2float(d);
            *(half *)(to + b * 34) = d;
            for (int j = 0; j < 32; j++)
                ((signed char *)(to + b * 34 + 2))[j] = s != 0 ? (signed char) fminf(127, fmaxf(-128, rintf(x[j] / s))) : 0;
        }
    }
}

// the planes of the items from chunk `from` on are forgotten
static __global__ void ha_unmap(int * const map, int from, int H, int chunks, int per, int value) {
    for (long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x; i < (long long)(chunks - from) * per * H; i += (long long) gridDim.x * blockDim.x)
        map[(i % H) * chunks * per + from * per + i / H] = value;
}

// a plain cudaMemcpy may return before its end has reached the device, and the streams of the backend do not wait for it
static void ha_to_device(cudaStream_t st, void * to, const void * from, size_t bytes) {
    HA_CHECK(cudaMemcpyAsync(to, from, bytes, cudaMemcpyHostToDevice, st));
    HA_CHECK(cudaStreamSynchronize(st));
}

#include "tiers.cuh"

// slots of one size at addresses that never change; memory is added as more of them are in use
struct ha_plane {
    char * data = nullptr;
    size_t bytes = 0, backed = 0, reserved = 0;
    static constexpr size_t page = 16u << 20;       // a multiple of what the driver gives out
    int end = 0;                        // slots handed out so far, with those that came back
    bool host = false;                  // in RAM, at addresses that the device can use
    std::vector<int> back;

    bool reserve(size_t item, size_t room) {
        bytes = item;
#if !defined(GGML_CUDA_NO_VMM) && !defined(GGML_USE_HIP)
        reserved = (room + (1ull << 30) - 1) >> 30 << 30;
        CUdeviceptr at = 0;
        if (cuMemAddressReserve(&at, reserved, 0, 0, 0) != CUDA_SUCCESS) return false;
        data = (char *) at;
        return true;
#else
        return false;
#endif
    }
    bool grow(size_t to) {
#if !defined(GGML_CUDA_NO_VMM) && !defined(GGML_USE_HIP)
        CUdevice d = 0;
        if (cuCtxGetDevice(&d) != CUDA_SUCCESS) return false;
        CUmemAllocationProp p = {};
        p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        p.location.type = host ? CU_MEM_LOCATION_TYPE_HOST : CU_MEM_LOCATION_TYPE_DEVICE;
        p.location.id = host ? 0 : d;
        while (backed < to) {
            if (backed + page > reserved) return false;
            CUmemGenericAllocationHandle m = 0;
            if (cuMemCreate(&m, page, &p, 0) != CUDA_SUCCESS) return false;
            CUmemAccessDesc access = {};
            access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            access.location.id = d;
            access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            const CUdeviceptr at = (CUdeviceptr)(data + backed);
            bool ok = cuMemMap(at, page, 0, m, 0) == CUDA_SUCCESS;
            if (ok && cuMemSetAccess(at, page, &access, 1) != CUDA_SUCCESS) { cuMemUnmap(at, page); ok = false; }
            cuMemRelease(m);                // the mapping keeps it
            if (!ok) return false;
            backed += page;
        }
        return true;
#else
        (void) to;
        return false;
#endif
    }
    // memory behind the last slot goes back; no kernel may use it
    void shrink() {
#if !defined(GGML_CUDA_NO_VMM) && !defined(GGML_USE_HIP)
        while (backed >= page && backed - page >= (size_t) end * bytes) {
            backed -= page;
            if (cuMemUnmap((CUdeviceptr)(data + backed), page) != CUDA_SUCCESS) { backed += page; return; }
        }
#endif
    }
    size_t lacks(int n) const { return (size_t) std::max(0, n - (int) back.size()) * bytes; }
    // n slots more at the end of out; false: no memory for them, nothing is taken
    bool take(int n, std::vector<int> & out) {
        const int fresh = std::max(0, n - (int) back.size());
        if (fresh > 0 && !grow((size_t)(end + fresh) * bytes)) return false;
        for (int i = 0; i < n - fresh; i++) { out.push_back(back.back()); back.pop_back(); }
        for (int i = 0; i < fresh; i++) out.push_back(end++);
        return true;
    }
};

struct ha_planes;

// per device: [keys or values][upper, lower]
struct ha_store {
    ha_plane plane[2][2];
    bool ok = false;
    char * pass = nullptr;              // planes on their way to RAM: single writes over the bus are very slow
    size_t pass_size = 0;
    double most_ram = 1e30;             // for all planes in RAM
    bool told = false;
    bool no_lower[2] = {false, false};  // given up for RAM
    long long pruned = 0;               // chunks of one key head that are gone

    // upper planes in RAM, see tiers.cuh. Used from the first chunk on that is closed as VRAM ran short
    bool active = false;
    int split[2] = {0, 0};
    ha_plane ram[2];                                    // slot s is slot split + s of the upper planes
    std::vector<ha_planes *> layers;
    std::vector<ha_moved> owner[2];                     // of the slots in VRAM: layer (-1: none) and index in its books
    std::vector<int> spares[2];
    ha_moves * moves = nullptr;
    int * spare[2] = {nullptr, nullptr};
    ha_moved * log[2] = {nullptr, nullptr};
    unsigned now = 0;
    long long came[2] = {0, 0}, refused[2] = {0, 0}, went[2] = {0, 0}, copied[2] = {0, 0};
    ha_lists lists, entries;

    size_t held(bool in_host) const {
        size_t bytes = in_host ? ram[0].backed + ram[1].backed : 0;
        for (int k = 0; k < 2; k++) for (int l = 0; l < 2; l++) if (plane[k][l].host == in_host) bytes += plane[k][l].backed;
        return bytes;
    }
    char * room_to_pass(size_t bytes) {
        if (pass_size < bytes) {
            cudaFree(pass);
            pass_size = bytes;
            HA_CHECK(cudaMalloc(&pass, pass_size));
        }
        return pass;
    }
    void own(int k, int slot, int layer, int at) {
        if ((int) owner[k].size() <= slot) owner[k].resize(slot + 1 + slot / 4, {-1, 0});
        owner[k][slot] = {layer, at};
    }
    void put(cudaStream_t st, const std::vector<ha_entry> & e) {
        if (!e.empty()) ha_put_entries<<<ha_grid(e.size(), HA_BLOCK), HA_BLOCK, 0, st>>>(entries.put(st, e), (int) e.size());
    }
    bool start();
    void settle(cudaStream_t st);
    void refill(cudaStream_t st, const int want[2]);
    void publish(cudaStream_t st);
    bool evict(cudaStream_t st, double bytes, bool shrink);
    void compact(cudaStream_t st, int k);
    bool drop_lower(cudaStream_t st, int k);
    bool prune(cudaStream_t st, double bytes);
    void forget(ha_planes & L, int k, int b, std::vector<ha_entry> & e);
    void free_copies(int k, int n, const std::vector<ha_moved> & but);
    void verify(cudaStream_t st, const char * when) const;
};

// elastic: lower planes in RAM, and room for upper planes there. Used only for the first call
static ha_store * ha_store_for(int device, bool elastic) {
    static std::map<int, ha_store> all;
    const auto it = all.find(device);
    if (it != all.end()) return it->second.ok ? &it->second : nullptr;
    ha_store & S = all[device];
    size_t free = 0, total = 0;
    HA_CHECK(cudaMemGetInfo(&free, &total));
    S.ok = true;
    for (int k = 0; k < 2; k++)
        for (int l = 0; l < 2; l++) {
            ha_plane & P = S.plane[k][l];
            const size_t item = ha_plane_bytes(k, l), in_ram = 4 * total;
            P.host = l == 1 && elastic;
            if (l == 0 && elastic) {
                const size_t both = item / 16 * ha_plane::page, most = (total + both - 1) / both * both;    // whole items and whole pages
                S.ok = S.ok && P.reserve(item, most + in_ram);
                S.split[k] = (int)(most / item);
                P.reserved = most;
                S.ram[k].data = P.data + most;
                S.ram[k].bytes = item;
                S.ram[k].reserved = in_ram / ha_plane::page * ha_plane::page;
                S.ram[k].host = true;
            } else S.ok = S.ok && P.reserve(item, P.host ? in_ram : total);
        }
    if (!S.ok) fprintf(stderr, "hiattn: no store for closed chunks on this device\n");
    return S.ok ? &S : nullptr;
}

// of one layer
struct ha_planes {
    int * map[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};     // [H][items]: slot, or -1
    std::vector<int> slot[2][2];                                    // the same on the host: [closed chunks][H][items per chunk]
    std::vector<int> ram[2];                                        // slots of the copies of the upper planes in RAM, or -1
    unsigned * use[2] = {nullptr, nullptr};                         // reads of the items, as map
    int closed = 0, H = 0, chunks = 0, id = -1;
    long long mean = 0;                                             // the row of the mean of chunk 0 in the summaries
    std::vector<int> pruned;                                        // per key head
    ha_store * store = nullptr;

    bool init(ha_store * s, int heads, long long capacity, long long mean_row) {
        store = s; H = heads; chunks = (int)(capacity / HA_CHUNK); closed = 0; mean = mean_row;
        pruned.assign(H, 0);
        for (int k = 0; k < 2; k++)
            for (int l = 0; l < 2; l++) {
                const size_t bytes = (size_t) H * (capacity / ha_plane_cells(k)) * sizeof(int);
                if (cudaMalloc(&map[k][l], bytes) != cudaSuccess || cudaMemset(map[k][l], 0xff, bytes) != cudaSuccess) { release(); return false; }
            }
        for (int k = 0; k < 2 && s->split[0]; k++) {
            const size_t bytes = (size_t) H * (capacity / ha_plane_cells(k)) * sizeof(unsigned);
            if (cudaMalloc(&use[k], bytes) != cudaSuccess || cudaMemset(use[k], 0, bytes) != cudaSuccess) { release(); return false; }
        }
        HA_CHECK(cudaDeviceSynchronize());              // the maps are set before a stream reads them
        id = (int) s->layers.size();
        s->layers.push_back(this);
        return true;
    }
    // items of kind k: from the place in the books to that in the maps, and back
    int at_of(int k, int i) const {
        const int per = HA_CHUNK / ha_plane_cells(k), c = i / (per * H), h = i / per % H;
        return (h * chunks + c) * per + i % per;
    }
    int book_of(int k, int at) const {
        const int per = HA_CHUNK / ha_plane_cells(k), c = at / per % chunks, h = at / per / chunks;
        return (c * H + h) * per + at % per;
    }
    void give_back(int from) {
        if (from < closed && store->pruned) {                       // what is pruned before `from` stays
            std::fill(pruned.begin(), pruned.end(), 0);
            for (int c = 0; c < from; c++)
                for (int h = 0; h < H; h++) pruned[h] += slot[0][0][(size_t) c * H + h] < 0 && ram[0][(size_t) c * H + h] < 0;
        }
        for (int k = 0; k < 2; k++) {
            const size_t first = (size_t) from * H * (HA_CHUNK / ha_plane_cells(k));
            for (size_t i = first; i < ram[k].size(); i++) if (ram[k][i] >= 0) store->ram[k].back.push_back(ram[k][i]);
            if (ram[k].size() > first) ram[k].resize(first);
            for (size_t i = first; i < slot[k][0].size(); i++) if (slot[k][0][i] >= 0) store->own(k, slot[k][0][i], -1, 0);
        }
        for (int k = 0; k < 2; k++)
            for (int l = 0; l < 2; l++) {
                auto & s = slot[k][l];
                const size_t keep = (size_t) from * H * (HA_CHUNK / ha_plane_cells(k));
                if (s.size() <= keep) continue;
                for (size_t i = keep; i < s.size(); i++) if (s[i] >= 0) store->plane[k][l].back.push_back(s[i]);
                s.resize(keep);
            }
        closed = std::min(closed, from);
    }
    void release() {
        if (store) give_back(0);
        if (store && id >= 0) store->layers[id] = nullptr;
        id = -1;
        for (int k = 0; k < 2; k++) { cudaFree(use[k]); use[k] = nullptr; }
        for (int k = 0; k < 2; k++) for (int l = 0; l < 2; l++) { cudaFree(map[k][l]); map[k][l] = nullptr; }
        store = nullptr;
    }
    // the cells from chunk `from` on are written again
    void drop(cudaStream_t st, int from) {
        if (from >= closed) return;
        for (int k = 0; k < 2; k++)
            for (int l = 0; l < 2; l++) {
                const int per = HA_CHUNK / ha_plane_cells(k);
                const long long n = (long long)(chunks - from) * per * H;
                ha_unmap<<<(int) std::min<long long>(4096, (n + HA_BLOCK - 1) / HA_BLOCK), HA_BLOCK, 0, st>>>(map[k][l], from, H, chunks, per, -1);
                if (l == 0 && use[k])
                    ha_unmap<<<(int) std::min<long long>(4096, (n + HA_BLOCK - 1) / HA_BLOCK), HA_BLOCK, 0, st>>>((int *) use[k], from, H, chunks, per, 0);
            }
        give_back(from);
    }
    void attach(ha_rows & R, int kind, bool lower = false) const {
        if (!store) return;
        R.item = ha_plane_cells(kind);
        R.items = chunks * (HA_CHUNK / R.item);
        R.up = map[kind][0];
        R.low = lower || ha_planes_lower(store->plane[kind][1].host) ? map[kind][1] : nullptr;
        R.up_data = store->plane[kind][0].data;
        R.low_data = store->plane[kind][1].data;
        R.up_bytes = (int) store->plane[kind][0].bytes;
        R.low_bytes = (int) store->plane[kind][1].bytes;
        R.plane_fmt = ha_plane_fmt(kind);
    }
    // closes the chunks below `to`, whose cells are all in the cache; false: no memory for all of them
    bool close(cudaStream_t st, const ha_rows & K, const ha_rows & V, int to) {
        static std::map<ha_store *, std::pair<int *, size_t>> lists;
        auto & list = lists[store];
        while (closed < to) {
            const int n = std::min(to - closed, 64);
            for (int k = 0; k < 2; k++) {
                const int per = HA_CHUNK / ha_plane_cells(k), many = n * H * per;
                std::vector<int> s[2];
                ha_plane & low = store->plane[k][1];
                const bool full = low.host && (store->no_lower[k] || (double) store->held(true) + (double) std::max(0, many - (int) low.back.size()) * low.bytes > store->most_ram);
                bool ok = store->plane[k][0].take(many, s[0]);
                if (ok && (full || !low.take(many, s[1]))) {
                    if (low.host) {
                        s[1].assign(many, -1);
                        if (!store->told) fprintf(stderr, "hiattn: no more RAM for the lower planes, they are dropped\n");
                        store->told = true;
                    } else ok = false;
                }
                if (!ok) {
                    for (int i : s[0]) store->plane[k][0].back.push_back(i);
                    if (k == 1) drop_from(st, closed);
                    return false;
                }
                std::sort(s[1].begin(), s[1].end());        // long runs of slots
                std::vector<int> both(s[0]);
                both.insert(both.end(), s[1].begin(), s[1].end());
                HA_CHECK(cudaStreamSynchronize(st));        // the list of the last launch is no longer read
                if (list.second < both.size()) {
                    cudaFree(list.first);
                    list.second = std::max<size_t>(both.size(), 2u * 64 * 8 * 16);
                    HA_CHECK(cudaMalloc(&list.first, list.second * sizeof(int)));
                }
                ha_to_device(st, list.first, both.data(), both.size() * sizeof(int));
                const bool by_pass = low.host && s[1][0] >= 0;
                if (by_pass) store->room_to_pass((size_t) many * low.bytes);
                ha_rows R = k ? V : K;
                R.map = R.up = R.low = nullptr;
                R.items = chunks * per;
                ha_close<<<std::min(n * H, 512), HA_BLOCK, 0, st>>>(R, store->plane[k][0].data, by_pass ? store->pass : low.data, map[k][0], map[k][1],
                    list.first, closed, n, H, ha_plane_fmt(k), ha_plane_cells(k), (int) store->plane[k][0].bytes, (int) low.bytes, by_pass);
                for (int i = 0, e; by_pass && i < many; i = e) {
                    for (e = i + 1; e < many && s[1][e] == s[1][e - 1] + 1; e++) {}
                    HA_CHECK(cudaMemcpyAsync(low.data + (size_t) s[1][i] * low.bytes, store->pass + (size_t) i * low.bytes, (size_t)(e - i) * low.bytes,
                                             cudaMemcpyDefault, st));
                }
                for (int i = 0; i < many; i++) store->own(k, s[0][i], id, (int) slot[k][0].size() + i);
                ram[k].resize(slot[k][0].size() + many, -1);
                for (int l = 0; l < 2; l++) slot[k][l].insert(slot[k][l].end(), s[l].begin(), s[l].end());
            }
            closed += n;
        }
        HA_CHECK(cudaGetLastError());
        return true;
    }
    // chunks [from, to) into the cache again, which has memory there; the planes stay
    void reopen(cudaStream_t st, ha_rows K, ha_rows V, int from, int to) const {
        const int n = to - from;
        if (n <= 0) return;
        attach(K, 0, true);
        attach(V, 1, true);
        ha_reopen<<<std::min(n * H, 512), HA_BLOCK, 0, st>>>(K, from, n, H, mean);
        ha_reopen<<<std::min(n * H, 512), HA_BLOCK, 0, st>>>(V, from, n, H, mean);
        HA_CHECK(cudaGetLastError());
    }
    // after the choice of items, before they are read
    void admit(cudaStream_t st, const ha_rows & R, int kind, const int * chosen, const ha_lay * lay, int heads, int kmax, int most, bool prompt) const {
        if (!store || !store->active) return;
        ha_admit<<<ha_grid((long long) heads * most, HA_BLOCK), HA_BLOCK, 0, st>>>(R, use[kind], store->moves, store->spare[kind], store->log[kind],
            store->split[kind], id, chosen, lay, heads, kmax, kind, prompt);
    }
private:
    void drop_from(cudaStream_t st, int from) { closed = from + 1; drop(st, from); }
};

// HIATTN_PLANES_CHECK=1: the maps on the device against the books, and the slots against the memory there is
void ha_store::verify(cudaStream_t st, const char * when) const {
    static const bool on = getenv("HIATTN_PLANES_CHECK") != nullptr;
    if (!on) return;
    HA_CHECK(cudaStreamSynchronize(st));
    int bad = 0;
    const auto tell = [&](const char * what, int k, int layer, long long at, long long a, long long b) {
        if (bad++ < 5) fprintf(stderr, "hiattn: check %s: %s: kind %d layer %d item %lld: %lld %lld\n", when, what, k, layer, at, a, b);
    };
    for (int k = 0; k < 2; k++) {
        const ha_plane & P = plane[k][0];
        std::vector<char> seen(P.end, 0);
        const auto take = [&](int s, int layer, long long at) {
            if (s < 0 || s >= P.end || (size_t)(s + 1) * P.bytes > P.backed) { tell("slot out of range", k, layer, at, s, P.end); return; }
            if (seen[s]) tell("slot used twice", k, layer, at, s, 0);
            seen[s] = 1;
        };
        for (const ha_planes * L : layers) {
            if (!L) continue;
            std::vector<int> map((size_t) L->H * L->chunks * (HA_CHUNK / ha_plane_cells(k)));
            HA_CHECK(cudaMemcpy(map.data(), L->map[k][0], map.size() * sizeof(int), cudaMemcpyDeviceToHost));
            for (size_t at = 0; at < map.size(); at++) {
                const int b = L->book_of(k, (int) at);
                const bool closed = b < (int) L->slot[k][0].size();
                const int s = closed ? L->slot[k][0][b] : -1, r = closed ? L->ram[k][b] : -1;
                const int want = s >= 0 ? s : r >= 0 ? split[k] + r : closed ? HA_PRUNED : -1;
                if (map[at] != want) tell("map and books differ", k, L->id, at, map[at], want);
                if (s >= 0) take(s, L->id, at);
                if (r >= 0 && (size_t)(r + 1) * ram[k].bytes > ram[k].backed) tell("RAM slot out of range", k, L->id, at, r, ram[k].end);
            }
        }
        for (int s : P.back) take(s, -1, -1);
        for (int s : spares[k]) take(s, -2, -2);
        for (int s = 0; s < P.end; s++) if (!seen[s]) tell("slot lost", k, -1, s, 0, 0);
    }
    if (bad) { fprintf(stderr, "hiattn: check %s: %d faults\n", when, bad); abort(); }
}

// false: no memory for it
bool ha_store::start() {
    if (active) return true;
    if (!split[0]) return false;
    bool good = moves || cudaMalloc(&moves, sizeof(ha_moves)) == cudaSuccess;
    for (int k = 0; k < 2; k++) {
        good = good && (spare[k] || cudaMalloc(&spare[k], HA_SPARE_MAX * sizeof(int)) == cudaSuccess);
        good = good && (log[k] || cudaMalloc(&log[k], HA_SPARE_MAX * sizeof(ha_moved)) == cudaSuccess);
    }
    if (!good) { cudaGetLastError(); return false; }
    HA_CHECK(cudaMemset(moves, 0, sizeof(ha_moves)));
    HA_CHECK(cudaDeviceSynchronize());
    return active = true;
}

// the device has finished its graph: what it has moved goes into the books. To be called before they are used
void ha_store::settle(cudaStream_t st) {
    if (!active) return;
    ha_moves m;
    HA_CHECK(cudaStreamSynchronize(st));
    HA_CHECK(cudaMemcpy(&m, moves, sizeof(m), cudaMemcpyDeviceToHost));
    for (int k = 0; k < 2; k++) {
        const int n = std::min(m.next[k], m.have[k]);
        refused[k] += m.next[k] - n;
        came[k] += n;
        if (n == 0) continue;
        std::vector<ha_moved> l(n);
        HA_CHECK(cudaMemcpy(l.data(), log[k], n * sizeof(ha_moved), cudaMemcpyDeviceToHost));
        for (int i = 0; i < n; i++) {
            ha_planes & P = *layers[l[i].layer];
            const int b = P.book_of(k, l[i].at);
            P.slot[k][0][b] = spares[k][i];
            own(k, spares[k][i], l[i].layer, b);
        }
        spares[k].erase(spares[k].begin(), spares[k].begin() + n);
    }
    publish(st);
}

// the spare slots and the time of the next graph
void ha_store::publish(cudaStream_t st) {
    HA_CHECK(cudaStreamSynchronize(st));
    ha_moves m = {{0, 0}, {(int) spares[0].size(), (int) spares[1].size()}, now};
    for (int k = 0; k < 2; k++) if (m.have[k]) ha_to_device(st, spare[k], spares[k].data(), m.have[k] * sizeof(int));
    ha_to_device(st, moves, &m, sizeof(m));
}

void ha_store::refill(cudaStream_t st, const int want[2]) {
    for (int k = 0; k < 2; k++) {
        const int n = std::min(want[k], HA_SPARE_MAX) - (int) spares[k].size();
        const size_t had = spares[k].size();
        if (n > 0) plane[k][0].take(n, spares[k]);
        for (size_t i = had; i < spares[k].size(); i++) own(k, spares[k][i], -1, 0);
    }
    publish(st);
}

// the coldest items leave VRAM, about so many bytes; shrink: their memory goes back, else the slots are used again. false: there are none, or there is no RAM for them
bool ha_store::evict(cudaStream_t st, double bytes, bool shrink) {
    if (!active) return false;
    const int cells = HA_RUNGS * HA_BINS_AGE;
    std::vector<int> hist(2 * cells, 0);
    int * d = (int *) lists.room(st, hist.size() * sizeof(int));
    HA_CHECK(cudaMemsetAsync(d, 0, hist.size() * sizeof(int), st));
    const auto look = [&](int k, int * h, const int * cut, ha_moved * list, int * listed, int most) {
        for (ha_planes * P : layers) {
            if (!P || P->closed == 0) continue;
            const int items = P->chunks * (HA_CHUNK / ha_plane_cells(k));
            ha_coldest<<<ha_grid((long long) P->H * items, HA_BLOCK), HA_BLOCK, 0, st>>>(P->map[k][0], P->use[k], split[k], P->H, items, now, P->id,
                                                                                        h, cut, list, listed, most);
        }
    };
    for (int k = 0; k < 2; k++) look(k, d + k * cells, nullptr, nullptr, nullptr, 0);
    HA_CHECK(cudaStreamSynchronize(st));
    HA_CHECK(cudaMemcpy(hist.data(), d, hist.size() * sizeof(int), cudaMemcpyDeviceToHost));

    int step[HA_RUNGS], steps = 0;                      // rungs that hold anything
    for (int r = 0; r < HA_RUNGS; r++) {
        long long n = 0;
        for (int k = 0; k < 2; k++) for (int a = 0; a < HA_BINS_AGE; a++) n += hist[(k * HA_RUNGS + r) * HA_BINS_AGE + a];
        step[r] = n ? steps++ : -1;
    }
    std::vector<int> cut(2 * HA_RUNGS, HA_BINS_AGE);
    double sum = 0;
    long long many[2] = {0, 0};
    for (int s = 0; s < steps + HA_KEY_LAG && sum < bytes; s++)
        for (int a = HA_BINS_AGE - 1; a >= 0 && sum < bytes; a--)
            for (int k = 1; k >= 0; k--)
                for (int r = 0; r < HA_RUNGS; r++) {
                    if (step[r] < 0 || step[r] + (k == 0 ? HA_KEY_LAG : 0) != s) continue;
                    const int n = hist[(k * HA_RUNGS + r) * HA_BINS_AGE + a];
                    cut[k * HA_RUNGS + r] = a;
                    many[k] += n;
                    sum += (double) n * plane[k][0].bytes;
                }
    bool any = false;
    for (int k = 0; k < 2; k++) {
        if (many[k] == 0) continue;
        const size_t head = (HA_RUNGS + 1) * sizeof(int);
        std::vector<int> h(cut.begin() + k * HA_RUNGS, cut.begin() + (k + 1) * HA_RUNGS);
        h.push_back(0);
        int * c = (int *) lists.room(st, head + many[k] * sizeof(ha_moved), nullptr);
        ha_to_device(st, c, h.data(), head);
        look(k, nullptr, c, (ha_moved *)(c + HA_RUNGS + 1), c + HA_RUNGS, (int) many[k]);
        std::vector<ha_moved> out(many[k]);
        HA_CHECK(cudaStreamSynchronize(st));
        HA_CHECK(cudaMemcpy(out.data(), c + HA_RUNGS + 1, out.size() * sizeof(ha_moved), cudaMemcpyDeviceToHost));
        // those without a copy in RAM first, in the order of the text
        const auto mid = std::partition(out.begin(), out.end(), [&](const ha_moved & x) { return layers[x.layer]->ram[k][layers[x.layer]->book_of(k, x.at)] < 0; });
        std::sort(out.begin(), mid, [](const ha_moved & a, const ha_moved & b) { return a.layer != b.layer ? a.layer < b.layer : a.at < b.at; });
        const int fresh = (int)(mid - out.begin());
        std::vector<int> to;
        const auto fits = [&] { return held(true) + ram[k].lacks(fresh) <= most_ram && ram[k].take(fresh, to); };
        bool room = fits();
        for (int i = 1; i >= 0 && !room; i--) room = drop_lower(st, i) && fits();
        if (!room) {
            free_copies(k, fresh, out);
            room = fits();
        }
        if (!room) {
            // only what has a copy there can leave
            out.erase(out.begin(), mid);
            to.clear();
        }
        std::sort(to.begin(), to.end());
        std::vector<ha_pair> pairs;
        std::vector<ha_entry> e;
        size_t next = 0;
        for (auto & x : out) {
            ha_planes & P = *layers[x.layer];
            const int b = P.book_of(k, x.at), was = P.slot[k][0][b];
            if (P.ram[k][b] < 0) {
                P.ram[k][b] = to[next++];
                pairs.push_back({was, P.ram[k][b]});
            }
            e.push_back({P.map[k][0] + x.at, split[k] + P.ram[k][b], 0});
            P.slot[k][0][b] = -1;
            own(k, was, -1, 0);
            plane[k][0].back.push_back(was);
        }
        // through a buffer in VRAM, as one copy per run of slots
        const int bytes_of = (int) plane[k][0].bytes, batch = (int)((16u << 20) / bytes_of);
        char * by = pairs.empty() ? nullptr : room_to_pass((size_t) batch * bytes_of);
        for (size_t i = 0; i < pairs.size(); i += batch) {
            const int n = (int) std::min<size_t>(batch, pairs.size() - i);
            std::vector<ha_pair> in(n);
            for (int j = 0; j < n; j++) in[j] = {pairs[i + j].from, j};
            ha_copy_items<<<ha_grid(n, HA_BLOCK / 32), HA_BLOCK, 0, st>>>(plane[k][0].data, by, lists.put(st, in), n, bytes_of);
            for (int j = 0, f; j < n; j = f) {
                for (f = j + 1; f < n && pairs[i + f].to == pairs[i + f - 1].to + 1; f++) {}
                HA_CHECK(cudaMemcpyAsync(ram[k].data + (size_t) pairs[i + j].to * bytes_of, by + (size_t) j * bytes_of, (size_t)(f - j) * bytes_of,
                                         cudaMemcpyDefault, st));
            }
        }
        went[k] += out.size();
        copied[k] += pairs.size();
        put(st, e);
        any = any || !out.empty();
        verify(st, "evicted");
        if (!shrink) continue;
        compact(st, k);
        verify(st, "compacted");
    }
    publish(st);
    return any;
}

// the lower planes of all keys or values, if they are in RAM: attention does not read them there, they only make it exact to
// bring chunks back into the cache. No more are kept from then on. false: there are none
bool ha_store::drop_lower(cudaStream_t st, int k) {
    ha_plane & P = plane[k][1];
    if (!P.host || no_lower[k]) return false;
    no_lower[k] = true;
    if (P.backed == 0) return false;
    for (ha_planes * L : layers) {
        if (!L) continue;
        HA_CHECK(cudaMemsetAsync(L->map[k][1], 0xff, (size_t) L->H * L->chunks * (HA_CHUNK / ha_plane_cells(k)) * sizeof(int), st));
        std::fill(L->slot[k][1].begin(), L->slot[k][1].end(), -1);
    }
    HA_CHECK(cudaStreamSynchronize(st));
    fprintf(stderr, "hiattn: RAM runs short, the lower planes of the %s are dropped, %.0f MiB\n", k ? "values" : "keys", P.backed / 1048576.0);
    P.end = 0;
    P.back.clear();
    P.shrink();
    return true;
}

// copies in RAM of items that are in VRAM as well, until n slots are free; not those of the items in `but`
void ha_store::free_copies(int k, int n, const std::vector<ha_moved> & but) {
    std::vector<char> keep(plane[k][0].end, 0);
    for (auto & x : but) keep[layers[x.layer]->slot[k][0][layers[x.layer]->book_of(k, x.at)]] = 1;
    for (int s = 0; s < plane[k][0].end && s < (int) owner[k].size() && (int) ram[k].back.size() < n; s++) {
        const ha_moved o = owner[k][s];
        if (o.layer < 0 || keep[s]) continue;
        int & copy = layers[o.layer]->ram[k][o.at];
        if (copy < 0) continue;
        ram[k].back.push_back(copy);
        copy = -1;
    }
}

// item b (in the books) of kind k of a layer is gone: its slots come free
void ha_store::forget(ha_planes & L, int k, int b, std::vector<ha_entry> & e) {
    int & s = L.slot[k][0][b], & r = L.ram[k][b], & low = L.slot[k][1][b];
    if (s >= 0) { plane[k][0].back.push_back(s); own(k, s, -1, 0); s = -1; }
    if (r >= 0) { ram[k].back.push_back(r); r = -1; }
    if (low >= 0) { plane[k][1].back.push_back(low); low = -1; }
    const int at = L.at_of(k, b);
    e.push_back({L.map[k][0] + at, HA_PRUNED, 0});
    e.push_back({L.map[k][1] + at, -1, 0});
}

// the last step, when nothing can move any more: chunks of a key head that are read least go, keys and values, until about
// so many bytes are free in VRAM and RAM. Their summary stays, and ranking never chooses them again. Each key head keeps a
// quarter more chunks than it opens, so that a chunk that is gone is never opened, and the first chunk stays. false: nothing could go
bool ha_store::prune(cudaStream_t st, double bytes) {
    if (!active) return false;
    const int cells = HA_RUNGS * HA_BINS_AGE;
    std::vector<int> hist(cells, 0);
    int * d = (int *) lists.room(st, cells * sizeof(int));
    HA_CHECK(cudaMemsetAsync(d, 0, cells * sizeof(int), st));
    const auto look = [&](int * h, const int * cut, ha_moved * list, int * listed, int most) {
        for (ha_planes * P : layers) {
            if (!P || P->closed == 0) continue;
            ha_coldest<<<ha_grid((long long) P->H * P->chunks, HA_BLOCK), HA_BLOCK, 0, st>>>(P->map[0][0], P->use[0], INT_MAX, P->H, P->chunks, now,
                                                                                            P->id, h, cut, list, listed, most);
        }
    };
    look(d, nullptr, nullptr, nullptr, 0);
    HA_CHECK(cudaStreamSynchronize(st));
    HA_CHECK(cudaMemcpy(hist.data(), d, cells * sizeof(int), cudaMemcpyDeviceToHost));
    // a chunk of a key head: its keys and 16 clusters of values, wherever they are
    const double each = (double) plane[0][0].bytes + (double) (HA_CHUNK / HA_CLUSTER) * plane[1][0].bytes;
    std::vector<int> cut(HA_RUNGS + 1, HA_BINS_AGE);
    double sum = 0;
    long long many = 0;
    for (int r = 0; r < HA_RUNGS && sum < bytes; r++)
        for (int a = HA_BINS_AGE - 1; a >= 0 && sum < bytes; a--) {
            cut[r] = a;
            many += hist[r * HA_BINS_AGE + a];
            sum += hist[r * HA_BINS_AGE + a] * each;
        }
    if (many == 0) return false;
    cut[HA_RUNGS] = 0;
    const size_t head = (HA_RUNGS + 1) * sizeof(int);
    int * c = (int *) lists.room(st, head + many * sizeof(ha_moved));
    ha_to_device(st, c, cut.data(), head);
    look(nullptr, c, (ha_moved *)(c + HA_RUNGS + 1), c + HA_RUNGS, (int) many);
    std::vector<ha_moved> out(many);
    HA_CHECK(cudaStreamSynchronize(st));
    HA_CHECK(cudaMemcpy(out.data(), c + HA_RUNGS + 1, out.size() * sizeof(ha_moved), cudaMemcpyDeviceToHost));
    // the oldest first among equals, so that the order does not depend on the device
    std::sort(out.begin(), out.end(), [](const ha_moved & a, const ha_moved & b) { return a.layer != b.layer ? a.layer < b.layer : a.at < b.at; });
    std::vector<ha_entry> e;
    long long gone = 0;
    for (auto & x : out) {
        ha_planes & L = *layers[x.layer];
        const int h = x.at / L.chunks, ch = x.at % L.chunks, per = HA_CHUNK / HA_CLUSTER;
        // the first chunk stays: it holds the first tokens, which attention leans on, and lists are padded with its first cell
        if (ch == 0 || L.closed - L.pruned[h] <= ha_budget() * 5 / 4) continue;
        forget(L, 0, L.book_of(0, x.at), e);
        for (int j = 0; j < per; j++) forget(L, 1, L.book_of(1, (h * L.chunks + ch) * per + j), e);
        L.pruned[h]++;
        gone++;
    }
    if (gone == 0) return false;
    if (pruned == 0) fprintf(stderr, "hiattn: VRAM and RAM run short, older chunks are pruned to their summaries\n");
    pruned += gone;
    put(st, e);
    verify(st, "pruned");
    for (int k = 0; k < 2; k++) compact(st, k);
    verify(st, "compacted");
    publish(st);
    return true;
}

// the last slots in use move into the holes, so that the memory behind them can go back
void ha_store::compact(cudaStream_t st, int k) {
    ha_plane & P = plane[k][0];
    const int used = P.end - (int) P.back.size();
    std::vector<char> hole(P.end, 0);
    for (int s : P.back) hole[s] = 1;
    std::vector<ha_pair> pairs;
    std::vector<ha_entry> e;
    std::map<int, int> moved;                           // spare slots
    for (int to = 0, from = used; from < P.end; from++) {
        if (hole[from]) continue;
        while (!hole[to]) to++;
        pairs.push_back({from, to});
        const ha_moved o = from < (int) owner[k].size() ? owner[k][from] : ha_moved{-1, 0};
        own(k, to, o.layer, o.at);
        if (o.layer >= 0) {
            ha_planes & L = *layers[o.layer];
            L.slot[k][0][o.at] = to;
            e.push_back({L.map[k][0] + L.at_of(k, o.at), to, 0});
        } else moved[from] = to;
        to++;
    }
    for (int & s : spares[k]) { const auto it = moved.find(s); if (it != moved.end()) s = it->second; }
    if (!pairs.empty())
        ha_copy_items<<<ha_grid(pairs.size(), HA_BLOCK / 32), HA_BLOCK, 0, st>>>(P.data, P.data, lists.put(st, pairs), (int) pairs.size(), (int) P.bytes);
    put(st, e);
    HA_CHECK(cudaStreamSynchronize(st));
    P.end = used;
    P.back.clear();
    if ((int) owner[k].size() > used) owner[k].resize(used);
    P.shrink();
}
