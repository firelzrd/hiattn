#include "hiattn-rows.h"
#include "hiattn-pages.h"

#include <algorithm>
#include <climits>
#include <map>

#define HR_ITEM  4              // cells of a block of the pool
#define HR_TRY   8              // slots a new block looks at: the one unused for longest is taken
#define HR_BLOCK 256

struct hr_state {
    unsigned now;                                       // calls so far
    unsigned hand;
    int cells, missing;                                 // entries of cell_list, todo
    unsigned long long asked, missed, refused;          // totals, for the report
    int most;                                           // cells of the largest call since the last report
};

// per device
struct hr_pool {
    hr_state * state = nullptr;
    char * data = nullptr;
    unsigned * stamp = nullptr;                         // per slot: call of the last use
    int ** owner = nullptr;                             // per slot: the map entry that points to it
    int slots = 0, row_bytes = 0;                       // of K and V each
    unsigned * seen_cell = nullptr, * seen_block = nullptr;   // per cell and block: the last call that listed it
    int * pos = nullptr;                                // per cell: where the gathered copy is
    int * cell_list = nullptr, * todo = nullptr;        // distinct cells, blocks that are not in the pool
    int * todo_slot = nullptr;
    long long cells = 0;                                // size of the arrays per cell
    void * scratch[2] = {nullptr, nullptr};             // the gathered rows of K and V
    size_t scratch_size = 0;                            // of each
};

// per cache
struct hr_layer {
    int * map = nullptr;                                // per block: its slot, or -1
    long long cells = 0;
};

struct hr_written {
    int64_t end = 0, drop = INT64_MAX;
};

static std::map<int, hr_pool> & hr_pools() { static std::map<int, hr_pool> all; return all; }
static std::map<const void *, hr_layer> & hr_layers() { static std::map<const void *, hr_layer> all; return all; }
static std::map<const void *, hr_written> & hr_writes() { static std::map<const void *, hr_written> all; return all; }

static int hr_env(const char * name, int otherwise) { return getenv(name) ? atoi(getenv(name)) : otherwise; }

// each cell is gathered once, so the length of the cache bounds the room for them
// HIATTN_ROOM: at most so many cells of it in VRAM, a prompt that lists more reads the others from host memory, the same but far slower
static int64_t hr_room(int64_t cells) {
    static const int most = hr_env("HIATTN_ROOM", 0);
    return most > 0 ? std::min<int64_t>(most, cells) : cells;
}

static __global__ void hr_begin(hr_state * s) {
    if (threadIdx.x == 0) { s->most = max(s->most, s->cells); s->now++; s->cells = 0; s->missing = 0; }
}

// lists each cell once, and each block of the pool's range that is not in the pool. The padding of the lists reads cell 0
static __global__ void hr_mark(const hr_pool P, const int * map, const int * rows, int n, int pooled) {
    const unsigned now = P.state->now;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const int r = max(rows[i], 0), b = r / HR_ITEM;
        if (P.seen_cell[r] == now || atomicExch(&P.seen_cell[r], now) == now) continue;
        const int at = atomicAdd(&P.state->cells, 1);
        P.cell_list[at] = r;
        P.pos[r] = at;
        if (r >= pooled || atomicExch(&P.seen_block[b], now) == now) continue;
        const int slot = map[b];
        if (slot >= 0) P.stamp[slot] = now;
        else P.todo[atomicAdd(&P.state->missing, 1)] = b;
        atomicAdd(&P.state->asked, 1ull);
    }
}

static __global__ void hr_claim(const hr_pool P, int * map) {
    const unsigned now = P.state->now;
    const int missing = P.state->missing;
    if (blockIdx.x == 0 && threadIdx.x == 0) P.state->missed += missing;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < missing; i += gridDim.x * blockDim.x) {
        const unsigned from = atomicAdd(&P.state->hand, HR_TRY);
        unsigned oldest = now;
        int slot = -1;
        for (unsigned e = 0; e < HR_TRY; e++) {
            const int s = (int)((from + e) % (unsigned) P.slots);
            const unsigned used = P.stamp[s];
            if (used < oldest) { oldest = used; slot = s; }
        }
        if (slot >= 0 && atomicCAS(&P.stamp[slot], oldest, now) != oldest) slot = -1;
        if (slot >= 0) {
            int * entry = map + P.todo[i], * old = P.owner[slot];
            if (old) atomicCAS(old, slot, -1);
            P.owner[slot] = entry;
            *entry = slot;
        } else {
            atomicAdd(&P.state->refused, 1ull);         // it is read where it is
        }
        P.todo_slot[i] = slot;
    }
}

// a block in the pool: its rows of K, then its rows of V
static __global__ void hr_fill(const hr_pool P, const char * K, const char * V) {
    const int words = P.row_bytes / 8, item = 2 * HR_ITEM * words;
    const long long n = (long long) P.state->missing * item;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long) gridDim.x * blockDim.x) {
        const int m = (int)(i / item), w = (int)(i % item), slot = P.todo_slot[m];
        if (slot < 0) continue;
        const int part = w / (HR_ITEM * words), in = w % (HR_ITEM * words);
        const char * from = (part ? V : K) + (long long) P.todo[m] * HR_ITEM * P.row_bytes;
        ((unsigned long long *)(P.data + (long long) slot * item * 8))[w] = ((const unsigned long long *) from)[in];
    }
}

static __global__ void hr_copy(const hr_pool P, const int * map, const char * K, const char * V, char * Ko, char * Vo, int pooled) {
    const int words = P.row_bytes / 8, item = 2 * HR_ITEM * words;
    const long long n = (long long) P.state->cells * 2 * words;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long) gridDim.x * blockDim.x) {
        const int at = (int)(i / (2 * words)), part = (int)(i % (2 * words)) / words, w = (int)(i % words);
        const int r = P.cell_list[at], slot = r < pooled ? map[r / HR_ITEM] : -1;
        const char * from = slot >= 0 ? P.data + (long long) slot * item * 8 + (long long)(part * HR_ITEM + r % HR_ITEM) * P.row_bytes
                                      : (part ? V : K) + (long long) r * P.row_bytes;
        ((unsigned long long *)((part ? Vo : Ko) + (long long) at * P.row_bytes))[w] = ((const unsigned long long *) from)[w];
    }
}

// the same for the kernels that read f16: q8_0 rows are converted on the way
static __global__ void hr_copy_f16(const hr_pool P, const int * map, const char * K, const char * V, half * Ko, half * Vo, int pooled) {
    const int quads = P.row_bytes / (int) sizeof(block_q8_0) * QK8_0 / 4, item = 2 * HR_ITEM * P.row_bytes;
    const long long n = (long long) P.state->cells * 2 * quads;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long) gridDim.x * blockDim.x) {
        const int at = (int)(i / (2 * quads)), part = (int)(i % (2 * quads)) / quads, e = (int)(i % quads) * 4;
        const int r = P.cell_list[at], slot = r < pooled ? map[r / HR_ITEM] : -1;
        const char * from = slot >= 0 ? P.data + (long long) slot * item + (long long)(part * HR_ITEM + r % HR_ITEM) * P.row_bytes
                                      : (part ? V : K) + (long long) r * P.row_bytes;
        const block_q8_0 * b = (const block_q8_0 *) from + e / QK8_0;
        const float d = __half2float(*(const half *) &b->d);
        half * to = (part ? Vo : Ko) + (long long) at * quads * 4 + e;
        for (int j = 0; j < 4; j++) to[j] = __float2half(d * b->qs[e % QK8_0 + j]);
    }
}

static __global__ void hr_remap(const int * pos, const int * rows, int * out, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) out[i] = pos[max(rows[i], 0)];
}

static __global__ void hr_drop(const hr_pool P, int * map, int first, int n) {
    for (int b = first + blockIdx.x * blockDim.x + threadIdx.x; b < n; b += gridDim.x * blockDim.x) {
        const int slot = map[b];
        if (slot < 0) continue;
        P.stamp[slot] = 0;
        P.owner[slot] = nullptr;
        map[b] = -1;
    }
}

static int hr_blocks(long long n) { return (int) std::max(1ll, std::min(1024ll, (n + HR_BLOCK - 1) / HR_BLOCK)); }

static const ggml_tensor * hr_base(const ggml_tensor * t) {
    while (t->view_src) t = t->view_src;
    return t;
}

// K and V are whole rows of one size from the start of a cache: both heads of a cell are read together
static bool hr_shapes(const ggml_tensor * dst) {
    const ggml_tensor * K = dst->src[1], * V = dst->src[2], * rows = dst->src[5];
    if (dst->op != GGML_OP_FLASH_ATTN_EXT || !rows || rows->type != GGML_TYPE_I32 || !ggml_is_contiguous(rows) || K->ne[3] != 1 || V->ne[3] != 1) return false;
    for (const ggml_tensor * t : {K, V}) {
        if (t->nb[1] != ggml_row_size(t->type, t->ne[0]) * t->ne[2] || t->nb[2] != ggml_row_size(t->type, t->ne[0]) || t->nb[1] % 8 != 0) return false;
    }
    return K->nb[1] == V->nb[1] && K->ne[1] == V->ne[1] && ggml_nelements(rows) == rows->ne[0] * dst->src[0]->ne[3];
}

bool ggml_cuda_rows_takes(const ggml_tensor * dst) {
    static const bool on = hr_env("HIATTN_ROWS", 1) != 0;
    return on && hr_shapes(dst) && ggml_cuda_pages_has(dst->src[1]->data) && ggml_cuda_pages_has(dst->src[2]->data);
}

// several queries per list: these kernels read f16
static bool hr_to_f16(const ggml_tensor * dst) {
    return dst->src[0]->ne[1] > 1 && dst->src[1]->type == GGML_TYPE_Q8_0 && dst->src[2]->type == GGML_TYPE_Q8_0;
}

void ggml_cuda_rows_shape(const ggml_tensor * dst, ggml_tensor * K, ggml_tensor * V) {
    const int64_t n = std::min<int64_t>(dst->src[1]->ne[1], ggml_nelements(dst->src[5]));
    *K = *dst->src[1];
    *V = *dst->src[2];
    for (ggml_tensor * t : {K, V}) {
        t->ne[1] = n;
        if (hr_to_f16(dst)) {
            t->type  = GGML_TYPE_F16;
            t->nb[0] = sizeof(half);
            t->nb[2] = t->ne[0] * sizeof(half);
            t->nb[1] = t->ne[2] * t->nb[2];
        }
        t->nb[3] = t->nb[1] * n;
        t->view_src = nullptr;
        t->data = nullptr;
    }
}

// the cells below this one can be in the pool: complete blocks, not in VRAM as the newest cells are
static int hr_pooled(const hr_pool & P, const ggml_tensor * K) {
    const long long n = P.slots > 0 && (long long) K->nb[1] == P.row_bytes ? K->ne[1] - ggml_cuda_pages_hot(K->ne[1]) : 0;
    return (int)(std::max(0ll, n) / HR_ITEM * HR_ITEM);
}

bool ggml_cuda_rows_run(ggml_backend_cuda_context & ctx, ggml_tensor * dst, void (*attn)(ggml_backend_cuda_context &, ggml_tensor *)) {
    const ggml_tensor * Q = dst->src[0], * K = dst->src[1], * V = dst->src[2], * mask = dst->src[3], * rows = dst->src[5];
    const auto p = hr_pools().find(ctx.device);
    const auto l = hr_layers().find(K->data);
    if (p == hr_pools().end() || l == hr_layers().end() || !mask || mask->ne[3] != Q->ne[3] || l->second.cells < K->ne[1]) return false;
    hr_pool P = p->second;
    P.row_bytes = K->nb[1];
    const int pooled = hr_pooled(p->second, K);
    int * map = l->second.map;

    ggml_tensor Kp, Vp;
    ggml_cuda_rows_shape(dst, &Kp, &Vp);
    if (std::max(ggml_nbytes(&Kp), ggml_nbytes(&Vp)) > P.scratch_size) return false;
    ggml_cuda_pool_alloc<int> lists(ctx.pool(), ggml_nelements(rows));
    Kp.data = P.scratch[0];
    Vp.data = P.scratch[1];
    cudaStream_t st = ctx.stream();

    const int n = (int) ggml_nelements(rows);
    const int * from = (const int *) rows->data;
    const long long most = Kp.ne[1], words = 2 * K->nb[1] / 8;
    hr_begin<<<1, 1, 0, st>>>(P.state);
    hr_mark<<<hr_blocks(n), HR_BLOCK, 0, st>>>(P, map, from, n, pooled);
    if (pooled > 0) {
        hr_claim<<<hr_blocks(most), HR_BLOCK, 0, st>>>(P, map);
        hr_fill<<<hr_blocks(most * words), HR_BLOCK, 0, st>>>(P, (const char *) K->data, (const char *) V->data);
    }
    if (hr_to_f16(dst)) {
        hr_copy_f16<<<hr_blocks(most * words), HR_BLOCK, 0, st>>>(P, map, (const char *) K->data, (const char *) V->data, (half *) Kp.data, (half *) Vp.data, pooled);
    } else {
        hr_copy<<<hr_blocks(most * words), HR_BLOCK, 0, st>>>(P, map, (const char *) K->data, (const char *) V->data, (char *) Kp.data, (char *) Vp.data, pooled);
    }
    hr_remap<<<hr_blocks(n), HR_BLOCK, 0, st>>>(P.pos, from, lists.ptr, n);
    CUDA_CHECK(cudaGetLastError());

    ggml_tensor Rp = *rows, op = *dst;
    Rp.data = lists.ptr;
    op.src[1] = &Kp;
    op.src[2] = &Vp;
    op.src[5] = &Rp;
    attn(ctx, &op);
    return true;
}

void ggml_cuda_rows_written(const ggml_tensor * k, int64_t first, int64_t last) {
    hr_written & W = hr_writes()[k->data];
    if (first < W.end) W.drop = std::min(W.drop, first / HR_ITEM);
    W.end = last + 1;
}

static void hr_report(const hr_pool & P, int device) {
    static std::map<int, hr_state> last;
    hr_state s, & o = last[device];
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(&s, P.state, sizeof(s), cudaMemcpyDeviceToHost));
    const double asked = (double)(s.asked - o.asked), missed = (double)(s.missed - o.missed);
    fprintf(stderr, "hiattn: rows: device %d calls %u blocks asked %.0f missed %.0f (%.2f%%, %.1f MB) refused %llu most cells %d\n", device, s.now - o.now,
            asked, missed, asked > 0 ? 100 * missed / asked : 0.0, missed * 2 * HR_ITEM * P.row_bytes / 1e6, s.refused - o.refused, s.most);
    CUDA_CHECK(cudaMemset(&P.state->most, 0, sizeof(int)));
    CUDA_CHECK(cudaDeviceSynchronize());        // the streams of the backend do not wait for a plain cudaMemset
    o = s;
}

void ggml_cuda_rows_prepare(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph) {
    static const int every = hr_env("HIATTN_POOL_STAT", 0);
    static std::map<int, int> graphs;
    bool any = false;
    for (int i = 0; i < ggml_graph_n_nodes((ggml_cgraph *) cgraph); i++) {
        const ggml_tensor * node = ggml_graph_node((ggml_cgraph *) cgraph, i);
        if (node->op != GGML_OP_FLASH_ATTN_EXT || !ggml_cuda_rows_takes(node)) continue;
        const ggml_tensor * K = node->src[1];
        const long long cells = hr_base(K)->ne[1];
        hr_pool & P = hr_pools()[ctx.device];
        any = true;
        if (!P.state) {
            CUDA_CHECK(cudaMalloc(&P.state, sizeof(hr_state)));
            CUDA_CHECK(cudaMemset(P.state, 0, sizeof(hr_state)));
            P.row_bytes = (int) K->nb[1];
            const size_t item = (size_t) 2 * HR_ITEM * P.row_bytes, bytes = (size_t) std::max(0, hr_env("HIATTN_POOL", 1024)) * 1048576;
            const int slots = (int)(bytes / (item + sizeof(unsigned) + sizeof(int *)));
            if (slots > HR_TRY) {
                if (cudaMalloc(&P.data, slots * item) == cudaSuccess) {
                    CUDA_CHECK(cudaMalloc(&P.stamp, slots * sizeof(unsigned)));
                    CUDA_CHECK(cudaMalloc(&P.owner, slots * sizeof(int *)));
                    CUDA_CHECK(cudaMemset(P.stamp, 0, slots * sizeof(unsigned)));
                    CUDA_CHECK(cudaMemset(P.owner, 0, slots * sizeof(int *)));
                    P.slots = slots;
                } else {
                    cudaGetLastError();
                    P.data = nullptr;
                    fprintf(stderr, "hiattn: out of memory for the pool\n");
                }
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            fprintf(stderr, "hiattn: rows: pool of %d blocks of %d cells\n", P.slots, HR_ITEM);
        }
        if (P.cells < cells) {
            CUDA_CHECK(cudaDeviceSynchronize());
            for (void * old : {(void *) P.seen_cell, (void *) P.seen_block, (void *) P.pos, (void *) P.cell_list, (void *) P.todo, (void *) P.todo_slot}) CUDA_CHECK(cudaFree(old));
            CUDA_CHECK(cudaMalloc(&P.seen_cell, cells * sizeof(unsigned)));
            CUDA_CHECK(cudaMalloc(&P.seen_block, (cells / HR_ITEM + 1) * sizeof(unsigned)));
            CUDA_CHECK(cudaMalloc(&P.pos, cells * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&P.cell_list, cells * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&P.todo, (cells / HR_ITEM + 1) * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&P.todo_slot, (cells / HR_ITEM + 1) * sizeof(int)));
            CUDA_CHECK(cudaMemset(P.seen_cell, 0, cells * sizeof(unsigned)));
            CUDA_CHECK(cudaMemset(P.seen_block, 0, (cells / HR_ITEM + 1) * sizeof(unsigned)));
            CUDA_CHECK(cudaDeviceSynchronize());
            P.cells = cells;
        }
        // f16 rows of every cell at most
        const size_t row = ggml_row_size(GGML_TYPE_F16, K->ne[0]) * K->ne[2], size = std::max(row, (size_t) K->nb[1]) * cells;
        if (P.scratch_size < size) {
            CUDA_CHECK(cudaDeviceSynchronize());
            for (void * & part : P.scratch) {
                part = ggml_cuda_pages_scratch(ctx.device, size, hr_room(cells) * row);
                if (!part) GGML_ABORT("hiattn: out of memory for the gathered cells");
            }
            P.scratch_size = size;
            fprintf(stderr, "hiattn: rows: room for %lld gathered cells, %.0f MiB in VRAM\n", cells, 2.0 * hr_room(cells) * row / 1048576);
        }
        hr_layer & L = hr_layers()[K->data];
        hr_written & W = hr_writes()[K->data];
        if (L.cells != cells) {
            // a new cache at the address of an old one: the slots may still point to the old map, so it is kept
            CUDA_CHECK(cudaMalloc(&L.map, (cells / HR_ITEM + 1) * sizeof(int)));
            CUDA_CHECK(cudaMemset(L.map, 0xff, (cells / HR_ITEM + 1) * sizeof(int)));
            CUDA_CHECK(cudaDeviceSynchronize());
            L.cells = cells;
        } else if (W.drop < cells / HR_ITEM) {
            hr_drop<<<hr_blocks(cells / HR_ITEM - W.drop), HR_BLOCK, 0, ctx.stream()>>>(P, L.map, (int) W.drop, (int)(cells / HR_ITEM));
            CUDA_CHECK(cudaGetLastError());
        }
        W.drop = INT64_MAX;
    }
    if (any && every > 0 && ++graphs[ctx.device] % every == 0) hr_report(hr_pools()[ctx.device], ctx.device);
}
