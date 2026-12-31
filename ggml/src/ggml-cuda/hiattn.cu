// Indexed (hierarchical sparse) attention, in place of the flash attention of a long context. Used for one text whose cells
// follow each other, K and V in f16 or q8_0, causal attention; everything else is left to full attention.
// On for the caches whose engine says so (ggml_cuda_hiattn_layer), HIATTN=0 turns it off.
// All settings, their defaults and the limits are in docs/hiattn.md: keep it up to date.
// examples/hiattn-eval compares indexed and full attention on long texts.
//
// The KV cache is read where it is. Summaries are built here, lazily, as chunks of 128 cells complete: the means of
// clusters of 8 cells, the mean of the keys and values of chunks, and means of 16 keys each to rank them.
// A token reads the previous and current chunk, opens the chunks that hold the best of those means, scans the keys
// of the opened chunks, reads the best clusters exactly and everything else as summaries, all in one softmax.
#include "common.cuh"
#include "hiattn.h"
#include "fattn.cuh"
#include "hiattn-pages.h"
#include "hiattn/core.cuh"
#include "hiattn/limits.h"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

// ---------------------------------------------------------------- settings
static std::recursive_mutex ha_mutex;           // contexts of several threads share the indexes and the work space
static std::atomic<bool> ha_used{false};        // whether any cache can use HIA: nothing is locked before that
static bool ha_measuring = false;
static int ha_turns = 0;                        // counts how often another context got the work space of a device

std::unique_lock<std::recursive_mutex> ggml_cuda_hiattn_lock() {
    if (!ha_used && getenv("HIATTN")) ha_used = true;
    return ha_used ? std::unique_lock<std::recursive_mutex>(ha_mutex) : std::unique_lock<std::recursive_mutex>();
}

// HIATTN_READ_GROUPS and HIATTN_PP_READ_GROUPS override the read size by group of layers (ha_group_of)
struct ha_read_groups {
    int n[4] = {0, 0, 0, 0}, same = 0;
    bool given = false;
    void set(const std::string & groups, int other) {
        given = sscanf(groups.c_str(), "%d,%d,%d,%d", n, n + 1, n + 2, n + 3) == 4;
        same = other;
    }
    int of(int group) const {
        const int k = given && group >= 0 ? n[group] : same, most = ha_open_of(group) * HA_CHUNK / HA_CLUSTER;
        return k < 1 ? 1 : k > most ? most : k;
    }
};

// The settings that can differ between caches. A cache brings those for its model as words like the environment variables
// ("HIATTN=1 HIATTN_REST=2"); a variable that the user sets always wins. Caches with the same words share one of these, and
// with it the measured switch points.
struct ha_config {
    bool on, pp;
    int rest, subs, alike;
    ha_read_groups read, pp_read;
    // the cells from which tokens and prompts use HIA: HIATTN_MIN and HIATTN_PP_MIN, else measured on the device (ha_measure)
    long long gen_from, pp_from, gen_least, pp_least;
    bool gen_done, pp_done;

    explicit ha_config(const std::string & words) {
        const auto env = [](const char * name) { const char * e = getenv(name); return std::string(e ? e : ""); };
        const auto own = [&](const char * name) {
            const std::string key = std::string(" ") + name + "=", all = " " + words;
            const size_t at = all.find(key);
            return at == std::string::npos ? std::string() : all.substr(at + key.size(), all.find(' ', at + 1) - at - key.size());
        };
        const auto get = [&](const char * name, long long otherwise) {
            const std::string e = env(name), w = e.empty() ? own(name) : e;
            return w.empty() ? otherwise : atoll(w.c_str());
        };
        const auto sizes = [&](ha_read_groups & R, const char * name, const char * by_group, int otherwise) {
            const std::string e = env(by_group);
            // one size from the user replaces the groups of the model
            R.set(!e.empty() ? e : env(name).empty() ? own(by_group) : std::string(), (int) get(name, otherwise));
        };
        on = own("HIATTN") == "1";
        pp = get("HIATTN_PP", 0) != 0;
        rest = (int) get("HIATTN_REST", 0);
        subs = (int) get("HIATTN_SUBS", 8);
        alike = (int) get("HIATTN_ALIKE", 0);
        sizes(read, "HIATTN_READ", "HIATTN_READ_GROUPS", 512);
        sizes(pp_read, "HIATTN_PP_READ", "HIATTN_PP_READ_GROUPS", 2048);
        gen_from = gen_least = get("HIATTN_MIN", 65536);
        pp_from = pp_least = get("HIATTN_PP_MIN", 24576);
        gen_done = !env("HIATTN_MIN").empty();
        pp_done = !env("HIATTN_PP_MIN").empty();
    }
    // HIATTN is read each time: a program may switch it
    bool active() const {
        const char * e = getenv("HIATTN");
        return e && *e ? strcmp(e, "0") != 0 : on;
    }
    long long gen_min() const { return ha_measuring ? 0 : gen_from; }
    long long pp_min() const { return ha_measuring ? 0 : pp_from; }
};

static ha_config * ha_config_for(const std::string & words) {
    static std::map<std::string, std::unique_ptr<ha_config>> all;
    auto & C = all[words];
    if (!C) C = std::make_unique<ha_config>(words);
    return C.get();
}

// where the layer of each cache tensor is in the model and its settings, as the cache tells it (ggml_backend_cuda_cache_layer)
struct ha_depth { int layer, layers; ha_config * config; };
static std::map<const ggml_tensor *, ha_depth> & ha_depths() { static std::map<const ggml_tensor *, ha_depth> m; return m; }

static const ggml_tensor * ha_base(const ggml_tensor * k) {
    while (k->view_src) k = k->view_src;
    return k;
}

// a tensor that no cache has told of: off unless the user sets HIATTN
static ha_config & ha_config_of(const ggml_tensor * k) {
    const auto it = ha_depths().find(ha_base(k));
    return it != ha_depths().end() && it->second.config ? *it->second.config : *ha_config_for("");
}

// the settings of the cache that is read now
static ha_config * ha_now = nullptr;
static void ha_use(ha_config & C) {
    ha_now = &C;
    ha_subs_now = C.subs;
    ha_alike_now = C.alike;
}
static int ha_kread_of(int group) { return ha_now->read.of(group); }
static int ha_pp_kread_of(int group) { return ha_now->pp_read.of(group); }
static int ha_rest_mode() { return ha_now->rest; }

// the layer a key tensor belongs to; without word from the cache, from the name of the tensor it is a view of
// ("cache_k_l12"), and 28 layers are assumed. -1: unknown
static ha_depth ha_depth_of(const ggml_tensor * t) {
    const auto it = ha_depths().find(ha_base(t));
    if (it != ha_depths().end()) return it->second;
    for (; t; t = t->view_src) {
        const char * at = strstr(t->name, "cache_k_l");
        if (at) return {atoi(at + 9), 28, nullptr};
    }
    return {-1, 0, nullptr};
}
static int ha_layer_of(const ggml_tensor * t) { return ha_depth_of(t).layer; }

// the group of a layer for the settings by group: the layers of the model in quarters by depth; -1: unknown
static int ha_group_of(const ggml_tensor * t) {
    const ha_depth d = ha_depth_of(t);
    return d.layer < 0 || d.layers < 1 ? -1 : std::min(3, d.layer * 4 / d.layers);
}

// the cells the KV cache can hold: the length of the tensor the keys are a view of
static long long ha_cache_cells(const ggml_tensor * k) { return ha_base(k)->ne[1]; }

// the kernels are written for warps of 32 lanes; AMD GPUs with 64 (GCN, CDNA) would choose wrong clusters
static bool ha_lanes_ok() {
#if defined(GGML_USE_HIP)
    static const bool ok = [] {
        int n = 0;
        CUDA_CHECK(cudaGetDeviceCount(&n));
        for (int i = 0; i < n; i++) {
            cudaDeviceProp prop;
            CUDA_CHECK(cudaGetDeviceProperties(&prop, i));
            if (prop.warpSize == 32) continue;
            fprintf(stderr, "hiattn: %s has waves of %d lanes, HIA needs 32: full attention is used\n", prop.name, prop.warpSize);
            return false;
        }
        return true;
    }();
    return ok;
#else
    return true;
#endif
}

bool ggml_cuda_hiattn_applies(const ggml_tensor * k) {
    const auto lock = ggml_cuda_hiattn_lock();
    const ha_config & C = ha_config_of(k);
    return C.active() && ha_lanes_ok() && k->ne[1] >= C.gen_min();
}

// by the address of the keys of the cache
static std::map<const void *, ha_layer> & ha_layers() { static std::map<const void *, ha_layer> all; return all; }

// what the engine has written: the cells up to the last write, and the first chunk written again since the last graph
// fresh: the first cell written since then, whose graph may not have run yet
struct ha_written { long long end = 0, fresh = LLONG_MAX; int drop = INT_MAX; bool in_order = true; };
static int ha_epoch = 0;
static std::map<const void *, ha_written> & ha_writes() { static std::map<const void *, ha_written> all; return all; }

// the summaries of the cache that k is a view of, made for the whole cache once; nullptr: they do not fit
static ha_layer * ha_layer_for(int device, const ggml_tensor * k, long long n_kv, int H) {
    ha_layer & L = ha_layers()[k->data];
    if (L.capacity < n_kv || L.H != H) {
        if (L.failed) return nullptr;
        const long long cells = ha_cache_cells(k);
        if (!ha_init(L, H, cells > n_kv ? cells : n_kv, ha_rest_mode() < 2)) {
            L.failed = true;
            return nullptr;
        }
        ha_store * store = ha_planes_on() && !L.map[0] ? ha_store_for(device, ggml_cuda_pages_elastic(k->data)) : nullptr;
        if (store && !L.planes.init(store, H, L.capacity, L.row[0])) fprintf(stderr, "hiattn: out of memory for the maps of the store\n");
    }
    return &L;
}

// the size of the Walsh-Hadamard rotation of the queries (and keys), 0 if none: llama.cpp rotates both for quantized
// caches, as a matrix product marked GGML_HINT_SRC0_IS_HADAMARD under the views of q
static int ha_rot_of(const ggml_tensor * q) {
    for (const ggml_tensor * t = q; t; t = t->src[0]) {
        if (t->op == GGML_OP_MUL_MAT) {
            const int n = (int) t->src[0]->ne[0];
            return ggml_get_op_params_i32(t, 1) == GGML_HINT_SRC0_IS_HADAMARD && 128 % n == 0 ? n : 0;
        }
        if (t->op != GGML_OP_VIEW && t->op != GGML_OP_RESHAPE && t->op != GGML_OP_PERMUTE && t->op != GGML_OP_TRANSPOSE &&
            t->op != GGML_OP_CONT && t->op != GGML_OP_CPY)
            return 0;
    }
    return 0;
}

// HIATTN_NEAR: at least this many cells at the end are read exactly (default 0: the last one or two chunks)
static int ha_near_min() {
    static const int n = std::min(HA_NEAR_MAX, std::max(0, getenv("HIATTN_NEAR") ? atoi(getenv("HIATTN_NEAR")) : 0));
    return n;
}

// HIATTN_FAKE_K, HIATTN_FAKE_V (a mode, see ha_fake) and HIATTN_FAKE_BITS: the loss from older cells in fewer bits;
// HIATTN_FAKE_S: the same for the cluster summaries
static ha_fake ha_fake_of() {
    static const auto get = [](const char * name, int otherwise) { return getenv(name) ? atoi(getenv(name)) : otherwise; };
    static const ha_fake F = {get("HIATTN_FAKE_K", 0), get("HIATTN_FAKE_V", 0), get("HIATTN_FAKE_BITS", 4), get("HIATTN_FAKE_S", 0)};
    return F;
}
static void ha_build_launch(cudaStream_t st, const ha_rows & K, const ha_rows & V, const ha_tree & T, ha_state * S, const ha_lay * lay,
                            int H, ha_pool_state * P) {
    const ha_fake F = ha_fake_of();
    if (F.k || F.v || F.s) ha_build<true><<<64, HA_BLOCK, 0, st>>>(K, V, T, S, lay, H, F, P);
    else ha_build<false><<<64, HA_BLOCK, 0, st>>>(K, V, T, S, lay, H, F, P);
}

// ---------------------------------------------------------------- elastic caches
// Chunks stay in the cache while there is VRAM for them. When it runs short the oldest ones are closed: their upper planes go
// to the store in VRAM, the lower ones to RAM, and the cache gives their memory back. It can do so only for whole pages of
// some MiB, which hold the cells of all heads: so chunks are closed in the order of the cells.
struct ha_home { const char * k = nullptr, * v = nullptr; size_t knb1 = 0, knb2 = 0, vnb1 = 0, vnb2 = 0; bool kq8 = false, vq8 = false; };
static std::map<const void *, ha_home> & ha_homes() { static std::map<const void *, ha_home> all; return all; }

static ha_home ha_home_of(const ggml_tensor * k, const ggml_tensor * v) {
    return {(const char *) k->data, (const char *) v->data, k->nb[1], k->nb[2], v->nb[1], v->nb[2], k->type == GGML_TYPE_Q8_0, v->type == GGML_TYPE_Q8_0};
}
static ha_rows ha_rows_of(const ha_layer & L, const ha_home & M, bool keys) {
    if (keys) return {M.k, M.knb1, M.knb2, L.sk, L.total, L.capacity, M.kq8, 0};
    return {M.v, M.vnb1, M.vnb2, L.sv, L.total, L.capacity, M.vq8, 0};
}

// memory for the cells [from, to), or what it would take
static void ha_back(const ha_home & M, long long from, long long to) {
    if (to <= from) return;
    ggml_cuda_pages_back(M.k + from * M.knb1, (to - from) * M.knb1);
    ggml_cuda_pages_back(M.v + from * M.vnb1, (to - from) * M.vnb1);
}
static size_t ha_missing(const ha_home & M, long long from, long long to) {
    if (to <= from) return 0;
    return ggml_cuda_pages_missing(M.k + from * M.knb1, (to - from) * M.knb1) + ggml_cuda_pages_missing(M.v + from * M.vnb1, (to - from) * M.vnb1);
}

// all closed chunks come back into the cache, for a reader that knows only the cache
static void ha_restore(const void * key, cudaStream_t st) {
    const auto it = ha_layers().find(key);
    const auto home = ha_homes().find(key);
    if (it == ha_layers().end() || home == ha_homes().end() || it->second.planes.closed == 0) return;
    ha_planes & P = it->second.planes;
    if (getenv("HIATTN_PLANES_STAT")) fprintf(stderr, "hiattn: %d chunks come back into the cache\n", P.closed);
    CUDA_CHECK(cudaDeviceSynchronize());
    P.store->settle(st);
    ha_back(home->second, 0, (long long) P.closed * HA_CHUNK);
    P.reopen(st, ha_rows_of(it->second, home->second, true), ha_rows_of(it->second, home->second, false), 0, P.closed);
    P.drop(st, 0);
    CUDA_CHECK(cudaStreamSynchronize(st));
}

// ---------------------------------------------------------------- folded keys
// HIATTN_KPLANES: the chunks of a cache whose keys are in bit planes now, the first ones of the text. All of them are whole and
// have their summaries. Whoever reads or writes these cells other than indexed attention gets them back as q8_0 first
struct ha_folds { ha_rows K; int H = 0, chunks = 0; };
static std::map<const void *, ha_folds> & ha_folded() { static std::map<const void *, ha_folds> all; return all; }

static void ha_attach_folded(ha_rows & K, const void * key) {
    if (ha_measuring || !K.q8) return;
    // the scan rounds the keys in either form: the same choice whether they are folded yet or not
    K.kbits = ha_kplanes();
    const auto it = ha_folded().find(key);
    if (it != ha_folded().end()) K.folded = (long long) it->second.chunks * HA_CHUNK;
}

// chunks [from, to) to planes or back, some at a time through a buffer
static bool ha_fold_range(ha_folds & F, int from, int to, bool fold, cudaStream_t st) {
    const int most = 64;
    static std::map<int, std::pair<char *, size_t>> buffers;
    int device;
    CUDA_CHECK(cudaGetDevice(&device));
    auto & B = buffers[device];
    const size_t chunk = (size_t) F.H * HA_FOLD_BYTES;
    if (B.second < most * chunk) {
        if (B.first) {
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaFree(B.first));
        }
        B = {nullptr, 0};
        if (cudaMalloc(&B.first, most * chunk) != cudaSuccess) {
            GGML_ASSERT(fold && "hiattn: no memory to put the keys back");
            return false;
        }
        B.second = most * chunk;
    }
    ha_rows K = F.K;
    K.folded = fold ? 0 : (long long) F.chunks * HA_CHUNK;
    for (int at = from; at < to; at += most) {
        const int n = std::min(most, to - at);
        if (fold) ha_fold<<<ha_blocks((long long) n * F.H * HA_FOLD_ITEMS, HA_BLOCK / 32), HA_BLOCK, 0, st>>>(K, B.first, at, n, F.H);
        else ha_unfold<<<ha_blocks((long long) n * F.H * HA_CHUNK * 4, HA_BLOCK), HA_BLOCK, 0, st>>>(K, B.first, at, n, F.H);
        CUDA_CHECK(cudaMemcpyAsync((char *) F.K.kv + at * chunk, B.first, n * chunk, cudaMemcpyDeviceToDevice, st));
    }
    ha_epoch++;
    return true;
}

static void ha_unfold_from(const void * key, int from, cudaStream_t st) {
    const auto it = ha_folded().find(key);
    if (it == ha_folded().end() || it->second.chunks <= from) return;
    if (getenv("HIATTN_KPLANES_STAT")) fprintf(stderr, "hiattn: keys of the chunks %d to %d back to q8_0\n", from, it->second.chunks);
    ha_fold_range(it->second, from, it->second.chunks, false, st);
    it->second.chunks = from;
}

// all folded chunks from the first that these bytes touch; they stay so until the next graph
static void ha_unfold_at(const void * at, size_t size, cudaStream_t st, bool wait) {
    const char * a = (const char *) at;
    for (auto & it : ha_folded()) {
        const ha_folds & F = it.second;
        const size_t chunk = (size_t) F.H * HA_FOLD_BYTES;
        if (F.chunks == 0 || size == 0 || a >= F.K.kv + F.chunks * chunk || a + size <= F.K.kv) continue;
        if (wait) CUDA_CHECK(cudaDeviceSynchronize());
        ha_unfold_from(it.first, a <= F.K.kv ? 0 : (int)((a - F.K.kv) / chunk), st);
        if (wait) CUDA_CHECK(cudaStreamSynchronize(st));
    }
}

static void ha_fold_graph(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph) {
    if (ha_kplanes() == 0) return;
    static const bool check = getenv("HIATTN_CHECK") || getenv("HIATTN_ORACLE");     // full attention runs as well
    cudaStream_t st = ctx.stream();
    // the bytes from the first folded chunk to the last: few tensors of a graph are in there
    const char * lo = nullptr, * hi = nullptr;
    for (auto & it : ha_folded()) {
        const char * from = it.second.K.kv, * to = from + (size_t) it.second.chunks * it.second.H * HA_FOLD_BYTES;
        if (from == to) continue;
        lo = lo ? std::min(lo, from) : from;
        hi = std::max(hi, to);
    }
    for (int i = 0; i < ggml_graph_n_nodes((ggml_cgraph *) cgraph); i++) {
        const ggml_tensor * node = ggml_graph_node((ggml_cgraph *) cgraph, i);
        if (node->op == GGML_OP_VIEW || node->op == GGML_OP_RESHAPE || node->op == GGML_OP_PERMUTE || node->op == GGML_OP_TRANSPOSE || node->op == GGML_OP_NONE) continue;
        if (node->op != GGML_OP_FLASH_ATTN_EXT) {
            // new cells are written where the attention of the same graph reads: ggml_cuda_hiattn_written has told which
            for (int s = 0; s < GGML_MAX_SRC; s++) {
                const ggml_tensor * t = node->src[s];
                if (!t || (node->op == GGML_OP_SET_ROWS && s == 2) || (node->op == GGML_OP_CPY && s == 1)) continue;
                if (!lo || (const char *) t->data >= hi || (const char *) t->data + ggml_nbytes(t) <= lo) continue;
                ha_unfold_at(t->data, ggml_nbytes(t), st, false);
            }
            continue;
        }
        const ggml_tensor * k = node->src[1];
        const auto w = ha_writes().find(k->data);
        const long long n_kv = k->ne[1], H = k->ne[2];
        const size_t row = HA_FOLD_BYTES / HA_CHUNK;
        const long long done = w == ha_writes().end() ? 0 : std::min({w->second.end, w->second.fresh, n_kv});    // written by the graphs before
        if (check || k->type != GGML_TYPE_Q8_0 || k->nb[2] != row || k->nb[1] != row * H || !ggml_cuda_hiattn_takes(node) ||
            !ggml_cuda_hiattn_applies(k) || !ggml_cuda_hiattn_prompt_applies(k) || done < std::max(ha_config_of(k).gen_min(), ha_config_of(k).pp_min())) {
            ha_unfold_from(k->data, 0, st);
            continue;
        }
        if (w->second.drop != INT_MAX) ha_unfold_from(k->data, w->second.drop, st);
        ha_folds & F = ha_folded()[k->data];
        if (F.chunks == 0) {
            F.K = {(const char *) k->data, k->nb[1], k->nb[2], nullptr, 0, ha_cache_cells(k), true, 0};
            F.H = (int) H;
        }
        // the last graph with HIA has made the summaries of all chunks but the last two
        const int to = (int)(done / HA_CHUNK) - 2;
        if (to > F.chunks && ha_fold_range(F, F.chunks, to, true, st)) {
            F.chunks = to;
            lo = lo ? std::min(lo, F.K.kv) : F.K.kv;
            hi = std::max(hi, F.K.kv + (size_t) to * H * HA_FOLD_BYTES);
        }
    }
}

bool ggml_cuda_hiattn_folds() {
    const auto lock = ggml_cuda_hiattn_lock();
    return !ha_folded().empty();
}

void ggml_cuda_hiattn_access(const void * at, size_t size) {
    const auto lock = ggml_cuda_hiattn_lock();
    if (!ha_folded().empty()) ha_unfold_at(at, size, cudaStreamPerThread, true);
    if (size == 0 || !ggml_cuda_pages_elastic(at)) return;
    const char * a = (const char *) at, * b = a + size;
    for (auto & it : ha_homes()) {
        const auto L = ha_layers().find(it.first);
        const ha_home & M = it.second;
        if (L == ha_layers().end() || L->second.planes.closed == 0) continue;
        const size_t cells = (size_t) L->second.planes.closed * HA_CHUNK;
        if ((a < M.k + cells * M.knb1 && b > M.k) || (a < M.v + cells * M.vnb1 && b > M.v)) ha_restore(it.first, cudaStreamPerThread);
    }
    ggml_cuda_pages_back(at, size);
}

void ggml_cuda_hiattn_freed(const void * base, size_t size) {
    const auto lock = ggml_cuda_hiattn_lock();
    const char * a = (const char *) base;
    for (auto it = ha_folded().begin(); it != ha_folded().end();) {
        const char * key = (const char *) it->first;
        if (key >= a && key < a + size) it = ha_folded().erase(it);
        else ++it;
    }
    for (auto it = ha_homes().begin(); it != ha_homes().end();) {
        if (it->second.k < a || it->second.k >= a + size) { ++it; continue; }
        const auto L = ha_layers().find(it->first);
        if (L != ha_layers().end()) {
            CUDA_CHECK(cudaDeviceSynchronize());
            if (L->second.planes.store) L->second.planes.store->settle(cudaStreamPerThread);
            L->second.release();
            ha_layers().erase(L);
        }
        ha_writes().erase(it->first);
        it = ha_homes().erase(it);
    }
}

void ggml_cuda_hiattn_layer(const ggml_tensor * k, int layer, int layers, const char * settings) {
    if (settings) ha_used = true;
    const auto lock = ggml_cuda_hiattn_lock();
    k = ha_base(k);
    if (layer >= 0) {
        ha_depths()[k] = {layer, layers, settings ? ha_config_for(settings) : nullptr};
        return;
    }
    // the cache is about to be freed: another one at its address starts without an index
    ha_depths().erase(k);
    const auto L = ha_layers().find(k->data);
    if (L != ha_layers().end() || ha_folded().count(k->data)) {
        CUDA_CHECK(cudaDeviceSynchronize());
        ggml_cuda_hiattn_freed(k->data, ggml_nbytes(k));
        const auto left = ha_layers().find(k->data);
        if (left != ha_layers().end()) {
            left->second.release();
            ha_layers().erase(left);
        }
    }
    ha_writes().erase(k->data);
}

// the work space serves ha_measure, too, whose cache has this many cells
static long long ha_work_chunks(long long cells) { return ha_space_chunks(std::max(cells, 131072LL)); }

size_t ggml_cuda_hiattn_size(const char * settings, int64_t n_head_kv, int64_t cells, size_t * work) {
    const auto lock = ggml_cuda_hiattn_lock();
    ha_config * before = ha_now;
    ha_config & C = *ha_config_for(settings);
    *work = 0;
    if (!C.active()) return 0;
    ha_use(C);
    ha_space S;
    *work = ha_space_shape(S, (int) n_head_kv, ha_work_chunks(cells));
    const size_t bytes = ha_index_bytes((int) n_head_kv, cells, ha_rest_mode() < 2);
    if (before) ha_use(*before);
    return bytes;
}

// All layers or none: with an index for some of them only, the others would slow every token down.
bool ggml_cuda_hiattn_reserve(int (*device_of)(const ggml_tensor *)) {
    const auto lock = ggml_cuda_hiattn_lock();
    std::vector<const ggml_tensor *> todo;
    for (const auto & it : ha_depths()) {
        const ggml_tensor * k = it.first;
        // no data: a context that only measures its memory
        if (!k->data || !it.second.config || !it.second.config->active() || k->ne[0] % 128 != 0) continue;
        const auto L = ha_layers().find(k->data);
        if (L == ha_layers().end() || (!L->second.failed && L->second.capacity < k->ne[1])) todo.push_back(k);
    }
    bool ok = true;
    for (size_t i = 0; ok && i < todo.size(); i++) {
        const ggml_tensor * k = todo[i];
        const int device = device_of(k), H = (int)(k->ne[0] / 128);
        CUDA_CHECK(cudaSetDevice(device));
        ha_use(ha_config_of(k));
        ha_work & W = ha_works()[device];
        ha_space S;
        const size_t bytes = ha_space_shape(S, H, std::max(W.chunks, ha_work_chunks(k->ne[1])));
        if (W.size < bytes) {
            // tried first: another context may use the smaller one
            void * p = nullptr;
            ok = cudaMalloc(&p, bytes) == cudaSuccess;
            cudaFree(p);
            if (!ok) { cudaGetLastError(); break; }
            CUDA_CHECK(cudaDeviceSynchronize());
            ha_space_for(device, H, std::max((long long) k->ne[1], 131072LL));
        }
        ok = ha_layer_for(device, k, k->ne[1], H) != nullptr;
    }
    if (ok) return true;
    for (const ggml_tensor * k : todo) {
        CUDA_CHECK(cudaSetDevice(device_of(k)));
        CUDA_CHECK(cudaDeviceSynchronize());
        ha_layer & L = ha_layers()[k->data];
        L.release();
        L.failed = true;
    }
    fprintf(stderr, "hiattn: the index does not fit into VRAM, full attention is used. A smaller context (-c) leaves room for it\n");
    return false;
}

int ggml_cuda_hiattn_graph_state() {
    const auto lock = ggml_cuda_hiattn_lock();
    const char * e = getenv("HIATTN");
    return (ha_epoch + ha_space_moves) * 3 + (!e || !*e ? 0 : strcmp(e, "0") != 0 ? 1 : 2);
}

// Another context may still use the work space of this device, and the layouts in it are for its caches.
static std::map<int, const void *> & ha_owners() { static std::map<int, const void *> all; return all; }
static void ha_take_turn(const ggml_backend_cuda_context & ctx) {
    const void * & owner = ha_owners()[ctx.device];
    if (owner == &ctx) return;
    CUDA_CHECK(cudaDeviceSynchronize());
    owner = &ctx;
    ha_turns++;
    const auto W = ha_works().find(ctx.device);
    if (W == ha_works().end()) return;
    W->second.S.layer = 1 << 30;
    W->second.S.mask = nullptr;
}
void ggml_cuda_hiattn_context_freed(const ggml_backend_cuda_context & ctx) {
    const auto lock = ggml_cuda_hiattn_lock();
    for (auto & it : ha_owners()) if (it.second == &ctx) it.second = nullptr;
}

// the caches this graph reads and writes get their memory, and make room for it if they must
static void ha_make_room(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph) {
    std::vector<std::pair<const char *, const char *>> ranges;
    ggml_cuda_pages_elastic_ranges(ctx.device, ranges);
    if (ranges.empty()) return;
    const auto elastic = [&](const void * at) {
        for (auto & r : ranges) if ((const char *) at >= r.first && (const char *) at < r.second) return true;
        return false;
    };
    struct use { const void * key; ha_home home; ha_layer * L; long long end, cells; int most; };
    std::vector<use> uses;
    static const bool check = getenv("HIATTN_CHECK") != nullptr;        // full attention runs as well
    const int n_nodes = ggml_graph_n_nodes((ggml_cgraph *) cgraph);
    for (int i = 0; i < n_nodes; i++) {
        const ggml_tensor * node = ggml_graph_node((ggml_cgraph *) cgraph, i);
        if (node->op == GGML_OP_FLASH_ATTN_EXT) {
            const ggml_tensor * k = node->src[1], * v = node->src[2];
            if (!elastic(k->data) || !elastic(v->data)) continue;
            const long long n_kv = k->ne[1];
            use u = {k->data, ha_home_of(k, v), nullptr, std::min(ha_cache_cells(k), n_kv + 1024), ha_cache_cells(k), 0};
            ha_homes()[k->data] = u.home;
            const auto L = ha_layers().find(k->data);
            if (L != ha_layers().end() && L->second.state && L->second.planes.store) {
                // closed chunks are for indexed attention only, of tokens and of prompts
                if (check || !ggml_cuda_hiattn_takes(node) || !ggml_cuda_hiattn_applies(k) || !ggml_cuda_hiattn_prompt_applies(k)) {
                    ha_restore(k->data, ctx.stream());
                } else {
                    u.L = &L->second;
                    const auto W = ha_writes().find(k->data);
                    const long long ready = W == ha_writes().end() ? 0 : std::min({W->second.end, W->second.fresh, n_kv});
                    u.most = (int) std::min<long long>((ready - 4096) / HA_CHUNK, u.L->planes.chunks);
                }
            }
            uses.push_back(u);
            continue;
        }
        if (node->op == GGML_OP_VIEW || node->op == GGML_OP_RESHAPE || node->op == GGML_OP_PERMUTE || node->op == GGML_OP_TRANSPOSE || node->op == GGML_OP_NONE) continue;
        for (int s = 0; s < GGML_MAX_SRC; s++) {
            const ggml_tensor * t = node->src[s];
            // new cells are written where the attention of the same graph reads
            if (!t || !elastic(t->data) || (node->op == GGML_OP_SET_ROWS && s == 2) || (node->op == GGML_OP_CPY && s == 1)) continue;
            ggml_cuda_hiattn_access(t->data, ggml_nbytes(t));
        }
    }

    size_t need = 0;
    for (auto & u : uses) need += ha_missing(u.home, u.L ? (long long) u.L->planes.closed * HA_CHUNK : 0, u.end);
    static const ha_ladder::limits most = ha_ladder::limits::from_env();
    ha_store * store = nullptr;
    for (auto & u : uses) if (u.L) store = u.L->planes.store;
    // spare slots for what is read while it is in RAM
    const double spare_bytes = std::min(32.0 * 1048576, std::max(4.0 * 1048576, 0.02 * (double) (store ? store->held(false) : 0)));
    int spares[2] = {0, 0};
    bool refill = false;
    for (int k = 0; store && store->active && k < 2; k++) {
        spares[k] = std::min(HA_SPARE_MAX, (int) (spare_bytes / store->plane[k][0].bytes));
        refill = refill || (store->ram[k].end > 0 && (int) store->spares[k].size() < spares[k] / 2);
    }
    if (need == 0 && !refill && (!store || (double) (ggml_cuda_pages_held(ctx.device) + store->held(false)) <= most.most[0])) return;
    if (store) {
        size_t real = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&real, &total));
        const auto held = [&] { return (double) (ggml_cuda_pages_held(ctx.device) + store->held(false)); };
        const double before = held();
        const auto free = [&] { return std::min((double) real - most.keep_free + before - held(), most.most[0] - held()); };
        const double least = (double) need + 32.0 * 1048576;
        double fresh = 0;                                                   // memory that the spare slots need
        const auto count = [&] {
            fresh = 0;
            for (int k = 0; refill && k < 2; k++) fresh += (double) store->plane[k][0].lacks(std::max(0, spares[k] - (int) store->spares[k].size()));
        };
        store->most_ram = std::min(most.most[1], (double) store->held(true) + ha_ladder::limits::ram_free() - most.keep_free);
        count();
        static const bool stat = getenv("HIATTN_PLANES_STAT") != nullptr;
        if (fresh > 0 && free() >= least && free() < least + fresh) {       // the slots of colder items will do
            const auto start = std::chrono::steady_clock::now();
            store->evict(ctx.stream(), 4 * spare_bytes, false);
            count();
            if (stat) fprintf(stderr, "hiattn: swapped, %.1f ms; values to VRAM %lld to RAM %lld\n",
                              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count(), store->came[1], store->went[1]);
        }
        const double low = least + fresh;                  // the store grows before the cache shrinks
        if (free() < low) {
            const double target = low + std::min(512.0 * 1048576, std::max(64.0 * 1048576, 0.03 * before));
            const auto start = std::chrono::steady_clock::now();
            int closed = 0;
            CUDA_CHECK(cudaDeviceSynchronize());
            for (auto & u : uses) {                                         // cells of a longer text before this one
                ggml_cuda_pages_release(u.home.k + u.end * u.home.knb1, (u.cells - u.end) * u.home.knb1);
                ggml_cuda_pages_release(u.home.v + u.end * u.home.vnb1, (u.cells - u.end) * u.home.vnb1);
            }
            if (!store->active && store->start()) ha_epoch++;
            while (free() < target) {
                use * at = nullptr;
                for (auto & u : uses) if (u.L && u.L->planes.closed < u.most && (!at || u.L->planes.closed < at->L->planes.closed)) at = &u;
                if (!at) {
                    const double bytes = std::max(32.0 * 1048576, target - free());
                    if (!store->evict(ctx.stream(), bytes, true) && !store->prune(ctx.stream(), bytes)) break;
                    continue;
                }
                ha_planes & P = at->L->planes;
                const int was = P.closed, to = std::min(at->most, was + std::max<int>(1, (int) ((4u << 20) / (at->home.knb1 * HA_CHUNK))));
                const bool all = P.close(ctx.stream(), ha_rows_of(*at->L, at->home, true), ha_rows_of(*at->L, at->home, false), to);
                CUDA_CHECK(cudaDeviceSynchronize());
                ggml_cuda_pages_release(at->home.k, (size_t) P.closed * HA_CHUNK * at->home.knb1);
                ggml_cuda_pages_release(at->home.v, (size_t) P.closed * HA_CHUNK * at->home.vnb1);
                closed += P.closed - was;
                if (!all) at->most = P.closed;
            }
            if (stat) {
                int least = INT_MAX;
                for (auto & u : uses) if (u.L) least = std::min(least, u.L->planes.closed);
                fprintf(stderr, "hiattn: closed %d chunks, the first %d of every layer; cache %.0f MiB, store %.0f MiB, RAM %.0f MiB, %.0f ms; "
                        "keys to VRAM %lld (refused %lld) to RAM %lld (copied %lld), values %lld (%lld) %lld (%lld), pruned %lld\n", closed, least,
                        ggml_cuda_pages_held(ctx.device) / 1048576.0, store->held(false) / 1048576.0, store->held(true) / 1048576.0,
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count(),
                        store->came[0], store->refused[0], store->went[0], store->copied[0], store->came[1], store->refused[1], store->went[1], store->copied[1], store->pruned);
            }
            static bool told = false;
            if (free() < (double) need && !told) {
                fprintf(stderr, "hiattn: more VRAM than HIATTN_VRAM_MAX or HIATTN_KEEP_FREE allow is in use, there is nothing left to move\n");
                told = true;
            }
        }
    }
    if (store && store->active && (store->ram[0].end > 0 || store->ram[1].end > 0) && refill) store->refill(ctx.stream(), spares);
    if (store && store->active) store->verify(ctx.stream(), "ready");
    for (auto & u : uses) ha_back(u.home, u.L ? (long long) u.L->planes.closed * HA_CHUNK : 0, u.end);
}

static bool ha_one_rest() { return ha_rest_mode() != 0; }

// ---------------------------------------------------------------- prompts
// HIATTN_PP=1: prompts are read with the index as well, from HIATTN_PP_MIN cells (else measured, see ha_measure), each piece of a ubatch
// that stays inside one chunk choosing together (HIATTN_PP_QUERIES of them, default 16) the HIATTN_PP_READ clusters
// (default 2048) it reads; the chosen rows go through the flash attention kernels.

bool ggml_cuda_hiattn_prompt_applies(const ggml_tensor * k) {
    const auto lock = ggml_cuda_hiattn_lock();
    const ha_config & C = ha_config_of(k);
    return C.active() && C.pp && ha_lanes_ok() && k->ne[1] >= C.pp_min();
}

// flash attention of the op `like` on other tensors
static void ha_flash(ggml_backend_cuda_context & ctx, const ggml_tensor * like, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
                     ggml_tensor * mask, ggml_tensor * out, ggml_tensor * sinks = nullptr, ggml_tensor * bias = nullptr,
                     ggml_tensor * bias_idx = nullptr) {
    out->op = GGML_OP_FLASH_ATTN_EXT;
    memcpy(out->op_params, like->op_params, sizeof(out->op_params));
    ggml_set_op_params_i32(out, 4, 0);          // no sparse key set
    out->src[0] = q; out->src[1] = k; out->src[2] = v; out->src[3] = mask;
    out->src[4] = sinks; out->src[6] = bias; out->src[7] = bias_idx;
    ggml_cuda_flash_attn_ext(ctx, out);
}

static ggml_tensor ha_tensor(ggml_type type, void * data, std::initializer_list<int64_t> ne, std::initializer_list<size_t> nb) {
    ggml_tensor t;
    memset(&t, 0, sizeof(t));
    t.type = type;
    t.data = data;
    int i = 0;
    for (int64_t x : ne) t.ne[i++] = x;
    i = 0;
    for (size_t x : nb) t.nb[i++] = x;
    return t;
}

// the indexed bias of the op (src[6] [extent + 1, n_head, n_tok], src[7] [n_kv, n_tok]) and the sinks (src[4], one per head)
static bool ha_ebias_ok(const ggml_tensor * dst, int n_q) {
    const ggml_tensor * b = dst->src[6], * idx = dst->src[7], * sinks = dst->src[4];
    if (sinks && (sinks->type != GGML_TYPE_F32 || !ggml_is_contiguous(sinks) || sinks->ne[0] != dst->src[0]->ne[2])) return false;
    if (!b) return true;
    return idx && b->ne[0] - 1 <= HA_NEAR_MAX && b->type == GGML_TYPE_F32 && idx->type == GGML_TYPE_I32 && ggml_is_contiguous(b) && ggml_is_contiguous(idx) &&
           b->ne[1] == dst->src[0]->ne[2] && b->ne[2] >= n_q && idx->ne[0] >= dst->src[1]->ne[1] && idx->ne[1] >= n_q;
}

// the cells of the index are older than the last chunks, which is far for the bias: its last entry
static ha_ebias ha_ebias_of(const ggml_tensor * dst) {
    ha_ebias E;
    const ggml_tensor * b = dst->src[6];
    if (!b) return E;
    E.table = (const float *) b->data;
    E.head_stride = b->nb[1] / sizeof(float);
    E.idx = (const int *) dst->src[7]->data;
    E.far = (int) b->ne[0] - 1;
    return E;
}

// ---------------------------------------------------------------- the paths, once per query heads per key head
#define HA_Q 3
namespace ha_q3 {
#include "hiattn/shape.cuh"
#include "hiattn-run.cuh"
}
#undef HA_Q
#define HA_Q 4
namespace ha_q4 {
#include "hiattn/shape.cuh"
#include "hiattn-run.cuh"
}
#undef HA_Q
#define HA_Q 5
namespace ha_q5 {
#include "hiattn/shape.cuh"
#include "hiattn-run.cuh"
}
#undef HA_Q
#define HA_Q 6
namespace ha_q6 {
#include "hiattn/shape.cuh"
#include "hiattn-run.cuh"
}
#undef HA_Q
#define HA_Q 7
namespace ha_q7 {
#include "hiattn/shape.cuh"
#include "hiattn-run.cuh"
}
#undef HA_Q
#define HA_Q 8
namespace ha_q8 {
#include "hiattn/shape.cuh"
#include "hiattn-run.cuh"
}
#undef HA_Q

// ---------------------------------------------------------------- entry
void ggml_cuda_hiattn_written(const ggml_tensor * k, int64_t first, int64_t last, bool in_order) {
    const auto lock = ggml_cuda_hiattn_lock();
    ha_written & W = ha_writes()[k->data];
    if (W.in_order != in_order) ha_epoch++;
    W.in_order = in_order;
    static const bool all = getenv("HIATTN_DROP_ALL") != nullptr;      // to check that dropping a part is enough
    if (first < W.end) W.drop = all ? 0 : std::min<int64_t>(W.drop, first / HA_CHUNK);
    W.end = last + 1;
    W.fresh = std::min<long long>(W.fresh, first);
}

static bool ha_shape_ok(const ggml_tensor * dst, bool lengths);
static void ha_measure(ggml_backend_cuda_context & ctx, const ggml_tensor * like, bool prompt);

#define HA_LEAST 4096
void ggml_cuda_hiattn_prepare(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph) {
    // The switch points not given are measured once per model, on the first op of each kind that HIA could take. HIA is never
    // used below HA_LEAST cells, so shorter contexts do not measure
    for (int i = 0; ha_used && i < ggml_graph_n_nodes((ggml_cgraph *) cgraph); i++) {
        const ggml_tensor * node = ggml_graph_node((ggml_cgraph *) cgraph, i);
        if (node->op != GGML_OP_FLASH_ATTN_EXT) continue;
        ha_config & C = ha_config_of(node->src[1]);
        if (!C.active() || !ha_lanes_ok()) continue;
        const int n_q = node->src[0]->ne[1];
        const bool prompt = n_q > 1;
        if (node->src[1]->ne[1] >= HA_LEAST && (prompt ? C.pp && !C.pp_done && n_q >= 32 : !C.gen_done) && ha_shape_ok(node, false)) {
            ha_take_turn(ctx);
            ha_use(C);
            ha_measure(ctx, node, prompt);
            (prompt ? C.pp_done : C.gen_done) = true;
        }
        if (ggml_cuda_hiattn_takes(node)) ha_take_turn(ctx);
    }
    ha_fold_graph(ctx, cgraph);
    static const int every = getenv("HIATTN_POOL_STAT") ? atoi(getenv("HIATTN_POOL_STAT")) : 0;
    static std::map<int, int> graphs;
    const bool report = every > 0 && ++graphs[ctx.device] % every == 0;
    if (report) ha_pool_report(ctx.device);
    if (ha_layers().empty()) { ha_make_room(ctx, cgraph); return; }
    long long built = 0, dropped = 0;
    // what the last graph has moved; the next one is a new time
    std::vector<ha_store *> settled;
    for (int i = 0; i < ggml_graph_n_nodes((ggml_cgraph *) cgraph); i++) {
        const ggml_tensor * node = ggml_graph_node((ggml_cgraph *) cgraph, i);
        const auto L = node->op == GGML_OP_FLASH_ATTN_EXT ? ha_layers().find(node->src[1]->data) : ha_layers().end();
        ha_store * store = L != ha_layers().end() ? L->second.planes.store : nullptr;
        if (!store || std::find(settled.begin(), settled.end(), store) != settled.end()) continue;
        store->now++;
        store->settle(ctx.stream());
        store->verify(ctx.stream(), "settled");
        settled.push_back(store);
    }
    for (int i = 0; i < ggml_graph_n_nodes((ggml_cgraph *) cgraph); i++) {
        const ggml_tensor * node = ggml_graph_node((ggml_cgraph *) cgraph, i);
        if (node->op != GGML_OP_FLASH_ATTN_EXT) continue;
        const void * at = node->src[1]->data;
        const auto it = ha_layers().find(at);
        if (it == ha_layers().end() || !it->second.state) continue;
        ha_layer & L = it->second;
        const auto w = ha_writes().find(at);
        const int chunks = (int)(L.capacity / HA_CHUNK);
        if (w != ha_writes().end() && w->second.drop < chunks) {
            ha_drop<<<L.map[0] ? ha_blocks((long long)(chunks - w->second.drop) * L.H, HA_BLOCK) : 1, HA_BLOCK, 0, ctx.stream()>>>(
                L.state, w->second.drop, L.map[0], L.map[1], L.H, chunks);
        }
        if (w != ha_writes().end() && L.planes.store) {
            ha_written & W = w->second;
            const bool elastic = ggml_cuda_pages_elastic(at);
            if (W.drop < L.planes.closed && elastic) {
                // the first cells of that chunk stay: they come back into the cache
                const ha_home M = ha_home_of(node->src[1], node->src[2]);
                ha_back(M, (long long) W.drop * HA_CHUNK, (long long) (W.drop + 1) * HA_CHUNK);
                L.planes.reopen(ctx.stream(), ha_rows_of(L, M, true), ha_rows_of(L, M, false), W.drop, W.drop + 1);
            }
            if (W.drop < chunks) L.planes.drop(ctx.stream(), W.drop);
            // the last graph has written all cells before the fresh ones
            const int to = (int)(std::min(W.end, W.fresh) / HA_CHUNK);
            const ggml_tensor * k = node->src[1], * v = node->src[2];
            if (to > L.planes.closed && !elastic) {
                const ha_rows K = {(const char *) k->data, k->nb[1], k->nb[2], L.sk, L.total, L.capacity, k->type == GGML_TYPE_Q8_0, 0};
                const ha_rows V = {(const char *) v->data, v->nb[1], v->nb[2], L.sv, L.total, L.capacity, v->type == GGML_TYPE_Q8_0, 0};
                static bool told = false;
                if (!L.planes.close(ctx.stream(), K, V, std::min(to, chunks)) && !told) {
                    fprintf(stderr, "hiattn: no memory to close more chunks, they are read from the cache\n");
                    told = true;
                }
            }
        }
        if (w != ha_writes().end()) w->second.drop = INT_MAX;
        if (report) {
            ha_state s;
            CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
            CUDA_CHECK(cudaMemcpy(&s, L.state, sizeof(s), cudaMemcpyDeviceToHost));
            built += s.built;
            dropped += s.dropped;
        }
    }
    ha_make_room(ctx, cgraph);
    for (int i = 0; i < ggml_graph_n_nodes((ggml_cgraph *) cgraph); i++) {
        const ggml_tensor * node = ggml_graph_node((ggml_cgraph *) cgraph, i);
        const auto w = node->op == GGML_OP_FLASH_ATTN_EXT ? ha_writes().find(node->src[1]->data) : ha_writes().end();
        if (w != ha_writes().end()) w->second.fresh = LLONG_MAX;
    }
    if (report) fprintf(stderr, "hiattn: chunks summarised so far %lld, dropped %lld\n", built, dropped);
}

bool ggml_cuda_hiattn_left_over(const ggml_tensor * dst) {
    const auto lock = ggml_cuda_hiattn_lock();
    if (ha_measuring) return true;
    const ha_config & C = ha_config_of(dst->src[1]);
    if (!C.active() || !ha_lanes_ok() || ggml_get_op_params_i32(dst, 5) != 0) return false;
    // the switch points may have been others when the room was reserved
    const long long n_kv = dst->src[1]->ne[1];
    const bool gen = n_kv >= C.gen_least, pp = C.pp && n_kv >= C.pp_least;
    return dst->src[0]->ne[1] == 1 ? gen || pp : pp;
}

// the op has a form HIA takes; lengths: its length as well (else only the form, for ha_measure)
static bool ha_shape_ok(const ggml_tensor * dst, bool lengths) {
    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * mask = dst->src[3];
    const int d = q->ne[0], n_q = q->ne[1], n_head = q->ne[2], H = k->ne[2];
    const long long n_kv = k->ne[1];
    const auto kv_ok = [](const ggml_tensor * t) { return t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_Q8_0; };
    if (d != 128 || n_head % H != 0 || !mask || mask->type != GGML_TYPE_F16 || !kv_ok(k) || !kv_ok(v) ||
        q->type != GGML_TYPE_F32 || q->nb[2] != 128 * sizeof(float) || (!lengths && (q->ne[3] != 1 || !ggml_is_contiguous(dst))) ||
        dst->src[5] || ggml_get_op_params_i32(dst, 5) != 0 || ggml_get_op_params_i32(dst, 6) > HA_NEAR_MAX) {
        return false;
    }
    // a mask with values (ALiBi), a soft cap of the scores, and a mask that leaves out cells are not read here
    if (ggml_get_op_params_f32(dst, 1) != 0.0f || ggml_get_op_params_f32(dst, 2) != 0.0f || ggml_get_op_params_i32(dst, 4) != 0) return false;
    if (lengths && (n_kv % 256 != 0 || n_kv < 3 * HA_CHUNK + 256 || !ha_ebias_ok(dst, n_q))) return false;
    return n_head / H >= 3 && n_head / H <= 8;
}

bool ggml_cuda_hiattn_takes(const ggml_tensor * dst) {
    const auto lock = ggml_cuda_hiattn_lock();
    if (dst->src[0]->ne[1] == 1 ? !ggml_cuda_hiattn_applies(dst->src[1]) : !ggml_cuda_hiattn_prompt_applies(dst->src[1])) {
        return false;
    }
    if (!ha_shape_ok(dst, true)) return false;
    const ggml_tensor * k = dst->src[1];
    const auto W = ha_writes().find(k->data);
    if (W != ha_writes().end() && !W->second.in_order) {
        static bool told = false;
        if (!told) fprintf(stderr, "hiattn: the cells of the cache have gaps or are not in the order of the text, full attention is used\n");
        told = true;
        return false;
    }
    return true;
}

static bool ha_by_heads(ggml_backend_cuda_context & ctx, ggml_tensor * dst, int n_q, int per) {
    switch (per) {
        case 3: return n_q > 1 ? ha_q3::ha_prompt(ctx, dst) : ha_q3::ha_token(ctx, dst);
        case 4: return n_q > 1 ? ha_q4::ha_prompt(ctx, dst) : ha_q4::ha_token(ctx, dst);
        case 5: return n_q > 1 ? ha_q5::ha_prompt(ctx, dst) : ha_q5::ha_token(ctx, dst);
        case 6: return n_q > 1 ? ha_q6::ha_prompt(ctx, dst) : ha_q6::ha_token(ctx, dst);
        case 7: return n_q > 1 ? ha_q7::ha_prompt(ctx, dst) : ha_q7::ha_token(ctx, dst);
        case 8: return n_q > 1 ? ha_q8::ha_prompt(ctx, dst) : ha_q8::ha_token(ctx, dst);
        default: return false;
    }
}

// ---------------------------------------------------------------- the switch points
// HIATTN_MIN and HIATTN_PP_MIN, when they are not given: one layer like the op `like` (its heads, its cache types) is timed
// on random cells at two lengths, with full attention and with HIA (for each group of layers, then averaged). Both times
// are lines in the length; HIA takes over where they cross. About a second, once per model and process; it varies when
// another program uses the GPU.
static __device__ __forceinline__ unsigned ha_hash(unsigned long long x) {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33;
    return (unsigned) x;
}

// n halves in [-1, 1), or n q8_0 blocks with values in the same range
static __global__ void ha_noise(char * p, long long n, bool q8, unsigned seed) {
    for (long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x; i < n; i += (long long) gridDim.x * blockDim.x) {
        if (q8) {
            char * b = p + i * 34;
            *(half *) b = __float2half(1.0f / 127);
            for (int j = 0; j < 32; j++) b[2 + j] = (char) (ha_hash((unsigned long long) i * 32 + j + seed) & 0xff);
        } else {
            ((half *) p)[i] = __float2half((ha_hash(i + seed) >> 8) * (2.0f / 16777216.0f) - 1.0f);
        }
    }
}

static __global__ void ha_noise_f32(float * p, long long n, unsigned seed) {
    for (long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x; i < n; i += (long long) gridDim.x * blockDim.x) {
        p[i] = (ha_hash(i + seed) >> 8) * (2.0f / 16777216.0f) - 1.0f;
    }
}

// the mask of n_q queries at the end of n_kv cells: row r sees the cells up to n_kv - n_q + r
static __global__ void ha_causal(half * m, int n_kv, int rows, int n_q) {
    const long long n = (long long) n_kv * rows;
    for (long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x; i < n; i += (long long) gridDim.x * blockDim.x) {
        const int r = (int) (i / n_kv), c = (int) (i % n_kv);
        m[i] = __float2half(c <= n_kv - n_q + (r < n_q ? r : n_q - 1) ? 0.0f : -INFINITY);
    }
}

// the median time of f in ms, after one call to warm up
template <typename F> static double ha_clock(cudaStream_t st, F f, int reps) {
    cudaEvent_t a, b;
    CUDA_CHECK(cudaEventCreate(&a));
    CUDA_CHECK(cudaEventCreate(&b));
    f();
    std::vector<float> t(reps);
    for (int r = 0; r < reps; r++) {
        CUDA_CHECK(cudaEventRecord(a, st));
        f();
        CUDA_CHECK(cudaEventRecord(b, st));
        CUDA_CHECK(cudaEventSynchronize(b));
        CUDA_CHECK(cudaEventElapsedTime(&t[r], a, b));
    }
    CUDA_CHECK(cudaEventDestroy(a));
    CUDA_CHECK(cudaEventDestroy(b));
    std::sort(t.begin(), t.end());
    return t[reps / 2];
}

static void ha_measure(ggml_backend_cuda_context & ctx, const ggml_tensor * like, bool prompt) {
    const ggml_tensor * q0 = like->src[0], * k0 = like->src[1], * v0 = like->src[2], * m0 = like->src[3];
    const int n_q = q0->ne[1], n_head = q0->ne[2], H = k0->ne[2], rows = (int) m0->ne[1];
    const long long lens[2] = {prompt ? 16384 : 32768, prompt ? 65536 : 131072}, most = lens[1];
    const size_t krow = ggml_row_size(k0->type, 128), vrow = ggml_row_size(v0->type, 128);
    const size_t sizes[5] = {most * H * krow, most * H * vrow, most * rows * sizeof(half), (size_t) n_q * n_head * 128 * sizeof(float),
                             (size_t) n_q * n_head * 128 * sizeof(float)};
    void * p[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
    cudaStream_t st = ctx.stream();
    const char * what = prompt ? "prompts" : "tokens";
    ggml_cuda_set_device(ctx.device);
    CUDA_CHECK(cudaStreamSynchronize(st));
    bool ok = true;
    for (int i = 0; i < 5 && ok; i++) ok = cudaMalloc(&p[i], sizes[i]) == cudaSuccess;
    if (!ok) {
        (void) cudaGetLastError();
        for (void * x : p) cudaFree(x);
        fprintf(stderr, "hiattn: no memory to measure where HIA gets faster for %s, it is used from %lld cells\n", what,
                prompt ? ha_now->pp_from : ha_now->gen_from);
        return;
    }
    const bool kq8 = k0->type == GGML_TYPE_Q8_0, vq8 = v0->type == GGML_TYPE_Q8_0;
    ha_noise<<<1024, 256, 0, st>>>((char *) p[0], kq8 ? sizes[0] / 34 : sizes[0] / 2, kq8, 1);
    ha_noise<<<1024, 256, 0, st>>>((char *) p[1], vq8 ? sizes[1] / 34 : sizes[1] / 2, vq8, 2);
    ha_noise_f32<<<256, 256, 0, st>>>((float *) p[3], (long long) n_q * n_head * 128, 3);

    // the cache: a view of `most` cells, as the cache is a view of the whole cache tensor
    ggml_tensor kb = ha_tensor(k0->type, p[0], {128, most, H, 1}, {ggml_type_size(k0->type), H * krow, krow, most * H * krow});
    ggml_tensor vb = ha_tensor(v0->type, p[1], {128, most, H, 1}, {ggml_type_size(v0->type), H * vrow, vrow, most * H * vrow});
    ggml_tensor k = kb, v = vb;
    k.view_src = &kb;
    v.view_src = &vb;
    ggml_tensor q = ha_tensor(GGML_TYPE_F32, p[3], {128, n_q, n_head, 1}, {sizeof(float), (size_t) n_head * 512, 512, (size_t) n_q * n_head * 512});
    ggml_tensor out = ha_tensor(GGML_TYPE_F32, p[4], {128, n_head, n_q, 1}, {sizeof(float), 512, (size_t) n_head * 512, (size_t) n_q * n_head * 512});
    ggml_tensor dst = out;
    dst.op = GGML_OP_FLASH_ATTN_EXT;
    memcpy(dst.op_params, like->op_params, sizeof(dst.op_params));
    ggml_set_op_params_i32(&dst, 4, 0);
    // the bias is left out, but the cells it tells apart are still read exactly
    const int near = std::max(ggml_get_op_params_i32(like, 6), like->src[6] ? (int) like->src[6]->ne[0] - 1 : 0);
    ggml_set_op_params_i32(&dst, 6, std::min(near, HA_NEAR_MAX));
    dst.src[0] = &q; dst.src[1] = &k; dst.src[2] = &v; dst.src[4] = like->src[4];

    const ha_depth depth = ha_depth_of(k0);
    std::vector<int> layers;
    for (int g = 0; g < 4 && depth.layers > 0; g++) layers.push_back((2 * g + 1) * depth.layers / 8);
    if (layers.empty()) layers.push_back(-1);

    ha_measuring = true;
    double full[2] = {0, 0}, indexed[2] = {0, 0};
    for (int i = 0; i < 2 && ok; i++) {
        const long long n = lens[i];
        k.ne[1] = v.ne[1] = n;
        ggml_tensor mask = ha_tensor(GGML_TYPE_F16, p[2], {n, rows, 1, 1}, {sizeof(half), n * sizeof(half), n * rows * sizeof(half), n * rows * sizeof(half)});
        ha_causal<<<1024, 256, 0, st>>>((half *) p[2], (int) n, rows, n_q);
        dst.src[3] = &mask;
        full[i] = ha_clock(st, [&] { ggml_tensor o = out; ha_flash(ctx, like, &q, &k, &v, &mask, &o, like->src[4]); }, 5);
        for (int layer : layers) {
            if (layer >= 0) ha_depths()[&kb] = {layer, depth.layers, ha_now};
            indexed[i] += ha_clock(st, [&] {
                // a prompt builds the summaries of its own chunks each time (a token does so once in a chunk, which is little)
                const auto at = ha_layers().find(p[0]);
                const int before = (int)((n - 1) / HA_CHUNK) - 1 - n_q / HA_CHUNK;
                if (prompt && at != ha_layers().end() && at->second.state && before > 0)
                    ha_drop<<<1, HA_BLOCK, 0, st>>>(at->second.state, before, nullptr, nullptr, H, 0);
                ok = ha_by_heads(ctx, &dst, n_q, n_head / H) && ok;
            }, 5) / layers.size();
        }
    }
    ha_measuring = false;

    CUDA_CHECK(cudaDeviceSynchronize());
    ha_depths().erase(&kb);
    const auto L = ha_layers().find(p[0]);
    if (L != ha_layers().end()) {
        if (L->second.planes.store) L->second.planes.store->settle(st);
        L->second.release();
        ha_layers().erase(L);
    }
    ha_space & S = ha_space_for(ctx.device, H, 0);
    S.layer = 1 << 30;
    S.mask = nullptr;
    S.n_kv = 0;
    for (void * x : p) cudaFree(x);
    if (!ok) {
        fprintf(stderr, "hiattn: could not measure where HIA gets faster for %s, it is used from %lld cells\n", what, prompt ? ha_now->pp_from : ha_now->gen_from);
        return;
    }

    // ms = a + b * cells for both; they cross at (a_i - a_f) / (b_f - b_i)
    const double bf = (full[1] - full[0]) / (lens[1] - lens[0]), bi = (indexed[1] - indexed[0]) / (lens[1] - lens[0]);
    const double af = full[0] - bf * lens[0], ai = indexed[0] - bi * lens[0];
    long long from = LLONG_MAX / 2;
    if (bf > bi) from = std::max((long long) HA_LEAST, ((long long) std::ceil((ai - af) / (bf - bi)) + 255) / 256 * 256);
    (prompt ? ha_now->pp_from : ha_now->gen_from) = from;
    long long & least = prompt ? ha_now->pp_least : ha_now->gen_least;
    least = std::min(least, from);
    fprintf(stderr, "hiattn: %s on this GPU, one layer: full attention %.3f and %.3f ms, HIA %.3f and %.3f ms at %lld and %lld cells: ",
            what, full[0], full[1], indexed[0], indexed[1], lens[0], lens[1]);
    if (bf > bi) fprintf(stderr, "HIA from %lld cells\n", from);
    else fprintf(stderr, "full attention stays faster, HIA is not used\n");
}

bool ggml_cuda_hiattn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const auto lock = ggml_cuda_hiattn_lock();
    if (!ggml_cuda_hiattn_takes(dst)) return false;
    ha_use(ha_config_of(dst->src[1]));
    const int n_q = dst->src[0]->ne[1], n_head = dst->src[0]->ne[2], H = dst->src[1]->ne[2];
    ggml_cuda_set_device(ctx.device);
    const bool done = ha_by_heads(ctx, dst, n_q, n_head / H);
    if (!done) ha_restore(dst->src[1]->data, ctx.stream());
    if (!done) ha_unfold_from(dst->src[1]->data, 0, ctx.stream());
    return done;
}
