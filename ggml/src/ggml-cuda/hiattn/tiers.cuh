// The upper planes of closed chunks between VRAM and RAM (included by planes.cuh, before ha_planes and its store).
// Both are one range of addresses: slots below `split` are in VRAM, the others in RAM, so that a kernel can read an item
// wherever it is. An item that is read while it is in RAM is copied into a spare slot of VRAM on the way: that is done by
// the device, so CUDA graphs can replay it, and the host learns about it before the next graph. Its copy in RAM stays, as
// a closed chunk never changes: to evict it again costs no transfer.
// Evicted first: the lowest rung (0 = never read, else 1 + floor(log2(reads)), empty rungs skipped), keys one rung later than
// values, and on a rung what was not read for longest.
#pragma once

#define HA_SPARE_MAX 65536
#define HA_RUNGS 9              // reads are counted to 255
#define HA_BINS_AGE 256
#define HA_KEY_LAG 1

struct ha_moves {
    int next[2], have[2];       // spare slots asked for since the last look of the host; spare slots there were
    unsigned now;               // graphs so far, the time of a read
};
struct ha_moved { int layer, at; };
struct ha_entry { int * to; int value, pad; };
struct ha_pair { int from, to; };

// a read of the chosen items: it is counted (reads in the upper 8 bits, time in the others; those of a prompt count as one
// at most), and the items that are in RAM get a slot in VRAM as long as there are any
static __global__ void ha_admit(const ha_rows R, unsigned * use, ha_moves * M, const int * spare, ha_moved * log, int split, int layer,
                                const int * chosen, const ha_lay * lay, int H, int kmax, int kind, bool prompt) {
    __shared__ int miss[HA_BLOCK], count;
    const int n = kind == 0 ? lay->par[HA_C] : lay->read, total = H * n, t = threadIdx.x, lane = t & 31;
    const int words = R.up_bytes / 16;
    const unsigned now = M->now & 0xffffffu;
    for (int base = blockIdx.x * HA_BLOCK; base < total; base += gridDim.x * HA_BLOCK) {
        if (t == 0) count = 0;
        __syncthreads();
        const int i = base + t;
        if (i < total) {
            const int at = (i / n) * R.items + chosen[(i / n) * kmax + i % n];
            const unsigned reads = use[at] >> 24;
            use[at] = (prompt ? max(reads, 1u) : min(reads + 1, 255u)) << 24 | now;
            if (R.up[at] >= split) miss[atomicAdd(&count, 1)] = at;
        }
        __syncthreads();
        for (int m = t >> 5; m < count; m += HA_BLOCK / 32) {
            const int at = miss[m];
            int slot = -1, k = 0;
            if (lane == 0) {
                k = atomicAdd(&M->next[kind], 1);
                if (k < M->have[kind]) slot = spare[k];
            }
            slot = __shfl_sync(0xffffffffu, slot, 0);
            if (slot < 0) continue;                                 // it is read where it is
            const uint4 * from = (const uint4 *)(R.up_data + (size_t) R.up[at] * R.up_bytes);
            uint4 * to = (uint4 *)(R.up_data + (size_t) slot * R.up_bytes);
            for (int w = lane; w < words; w += 32) to[w] = from[w];
            __syncwarp();
            if (lane == 0) {
                log[k] = {layer, at};
                ((int *) R.up)[at] = slot;
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ int ha_rung(unsigned use) { const unsigned n = use >> 24; return n == 0 ? 0 : 32 - __clz(n); }

// 255: the oldest. Never read: by its place in the text
__device__ __forceinline__ int ha_age(unsigned use, int item, int items, unsigned now) {
    if (use >> 24 == 0) return HA_BINS_AGE - 1 - (int)((long long) item * HA_BINS_AGE / items);
    const unsigned age = (now - use) & 0xffffffu;
    return (int) min((unsigned long long) HA_BINS_AGE - 1, (unsigned long long) age * HA_BINS_AGE / ((now & 0xffffffu) + 1));
}

// how many items of a layer are in VRAM, by rung and age; with cut: those at or above cut[rung] are listed instead
static __global__ void ha_coldest(const int * up, const unsigned * use, int split, int H, int items, unsigned now, int layer, int * hist,
                                  const int * cut, ha_moved * list, int * listed, int most) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < H * items; i += gridDim.x * blockDim.x) {
        if (up[i] < 0 || up[i] >= split) continue;
        const int rung = ha_rung(use[i]), age = ha_age(use[i], i % items, items, now);
        if (!cut) atomicAdd(hist + rung * HA_BINS_AGE + age, 1);
        else if (age >= cut[rung]) {
            const int k = atomicAdd(listed, 1);
            if (k < most) list[k] = {layer, i};
        }
    }
}

static __global__ void ha_copy_items(const char * from, char * to, const ha_pair * pairs, int n, int bytes) {
    const int words = bytes / 16, warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    for (int i = warp; i < n; i += gridDim.x * (blockDim.x >> 5)) {
        const uint4 * a = (const uint4 *)(from + (size_t) pairs[i].from * bytes);
        uint4 * b = (uint4 *)(to + (size_t) pairs[i].to * bytes);
        for (int w = lane; w < words; w += 32) b[w] = a[w];
    }
}

static __global__ void ha_put_entries(const ha_entry * e, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) *e[i].to = e[i].value;
}

static int ha_grid(long long n, int per) { return (int) std::max<long long>(1, std::min<long long>(2048, (n + per - 1) / per)); }

// memory on the device for lists made by the host
struct ha_lists {
    void * p = nullptr;
    size_t size = 0;
    template <typename T> const T * put(cudaStream_t st, const std::vector<T> & v) {
        return (const T *) room(st, v.size() * sizeof(T), v.data());
    }
    void * room(cudaStream_t st, size_t bytes, const void * data = nullptr) {
        HA_CHECK(cudaStreamSynchronize(st));            // the last list is no longer read
        if (size < bytes) {
            cudaFree(p);
            size = bytes + bytes / 4 + 4096;
            HA_CHECK(cudaMalloc(&p, size));
        }
        if (data && bytes) ha_to_device(st, p, data, bytes);
        return p;
    }
};
