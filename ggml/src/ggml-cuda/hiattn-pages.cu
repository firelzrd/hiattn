// HIATTN_OFFLOAD=1: the long KV caches live in host memory, with their newest HIATTN_HOT cells (default 4096) in VRAM.
#include "hiattn-pages.h"
#include "common.cuh"
#include "hiattn/limits.h"

#if !defined(GGML_CUDA_NO_VMM) && !defined(GGML_USE_HIP)
#include <cuda.h>

#include <algorithm>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

#define HP_CHECK(call)                                                                      \
    do {                                                                                    \
        const CUresult hp_err = (call);                                                     \
        if (hp_err != CUDA_SUCCESS) {                                                       \
            const char * hp_str = nullptr;                                                  \
            cuGetErrorString(hp_err, &hp_str);                                              \
            GGML_ABORT("%s: %s", #call, hp_str ? hp_str : "unknown error");                 \
        }                                                                                   \
    } while (0)

struct ha_pages {
    int device = 0;
    size_t page = 0, n = 0, n_host = 0;      // page size, pages, pages created so far
    CUdeviceptr base = 0, alias = 0;         // the buffer, and its host pages at all times
    std::vector<CUmemGenericAllocationHandle> host, vram;   // vram: 0 while the page is in host memory
    std::vector<CUmemGenericAllocationHandle> spare;
    std::vector<int> users;                  // windows that hold the page
    std::vector<char> mapped;
    std::map<const void *, std::pair<size_t, size_t>> windows;   // per tensor: its hot pages [first, second)
    bool elastic = false;                    // no host pages: vram holds the pages that have memory, of either kind
    std::vector<char> in_host;
    size_t held = 0;                         // elastic: bytes of VRAM

    CUmemAllocationProp prop(bool in_vram) const {
        CUmemAllocationProp p = {};
        p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        p.location.type = in_vram ? CU_MEM_LOCATION_TYPE_DEVICE : CU_MEM_LOCATION_TYPE_HOST;
        p.location.id = in_vram ? device_handle() : 0;
        return p;
    }
    CUdevice device_handle() const {
        CUdevice d = 0;
        HP_CHECK(cuCtxGetDevice(&d));
        return d;
    }
    CUresult map(CUdeviceptr at, CUmemGenericAllocationHandle h) const {
        CUmemAccessDesc access = {};
        access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access.location.id = device_handle();
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        const CUresult r = cuMemMap(at, page, 0, h, 0);
        return r != CUDA_SUCCESS ? r : cuMemSetAccess(at, page, &access, 1);
    }

    bool init_elastic(size_t size) {
        const CUmemAllocationProp ph = prop(false), pv = prop(true);
        size_t gh = 0, gv = 0;
        if (cuMemGetAllocationGranularity(&gh, &ph, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS) return false;
        if (cuMemGetAllocationGranularity(&gv, &pv, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS) return false;
        elastic = true;
        page = std::max(gh, gv);
        n = (size + page - 1) / page;
        vram.assign(n, 0);
        in_host.assign(n, 0);
        if (cuMemAddressReserve(&base, n * page, 0, 0, 0) != CUDA_SUCCESS) { base = 0; return false; }
        return true;
    }

    void back(size_t i) {
        if (vram[i]) return;
        CUmemGenericAllocationHandle h = 0;
        bool host_page = false;
        const CUmemAllocationProp pv = prop(true), ph = prop(false);
        if (cuMemCreate(&h, page, &pv, 0) != CUDA_SUCCESS) {
            HP_CHECK(cuMemCreate(&h, page, &ph, 0));
            host_page = true;
        }
        HP_CHECK(map(base + i * page, h));
        HP_CHECK(cuMemsetD8(base + i * page, 0, page));
        vram[i] = h;
        in_host[i] = host_page;
        if (!host_page) held += page;
    }

    void give_up(size_t i) {
        if (!vram[i]) return;
        HP_CHECK(cuMemUnmap(base + i * page, page));
        HP_CHECK(cuMemRelease(vram[i]));
        vram[i] = 0;
        if (!in_host[i]) held -= page;
    }

    bool init(size_t size) {
        // the pages are pinned: taking more RAM than there is would end the program, not this call
        const double free = ha_ladder::limits::ram_free();
        if (free > 0 && (double) size + ha_ladder::limits::from_env().keep_free > free) return false;
        const CUmemAllocationProp ph = prop(false), pv = prop(true);
        size_t gh = 0, gv = 0;
        if (cuMemGetAllocationGranularity(&gh, &ph, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS) return false;
        if (cuMemGetAllocationGranularity(&gv, &pv, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS) return false;
        page = std::max(gh, gv);
        n = (size + page - 1) / page;
        host.assign(n, 0);
        vram.assign(n, 0);
        users.assign(n, 0);
        mapped.assign(n, 0);
        if (cuMemAddressReserve(&base, n * page, 0, 0, 0) != CUDA_SUCCESS) { base = 0; return false; }
        if (cuMemAddressReserve(&alias, n * page, 0, 0, 0) != CUDA_SUCCESS) { alias = 0; return false; }
        for (size_t i = 0; i < n; i++) {
            if (cuMemCreate(&host[i], page, &ph, 0) != CUDA_SUCCESS) { host[i] = 0; return false; }
            n_host = i + 1;
            if (map(alias + i * page, host[i]) != CUDA_SUCCESS) return false;
            if (map(base + i * page, host[i]) != CUDA_SUCCESS) return false;
            mapped[i] = 1;
        }
        return true;
    }

    ~ha_pages() {
        cuCtxSynchronize();
        if (elastic) {
            for (size_t i = 0; i < n; i++) {
                if (!vram[i]) continue;
                cuMemUnmap(base + i * page, page);
                cuMemRelease(vram[i]);
            }
        }
        for (size_t i = 0; i < n_host; i++) {
            if (mapped[i]) {
                cuMemUnmap(base + i * page, page);
                cuMemUnmap(alias + i * page, page);
            }
            if (vram[i]) cuMemRelease(vram[i]);
            cuMemRelease(host[i]);
        }
        for (auto h : spare) cuMemRelease(h);
        if (alias) cuMemAddressFree(alias, n * page);
        if (base) cuMemAddressFree(base, n * page);
    }

    void to_host(size_t i) {
        HP_CHECK(cuMemcpy(alias + i * page, base + i * page, page));
        HP_CHECK(cuCtxSynchronize());
        HP_CHECK(cuMemUnmap(base + i * page, page));
        HP_CHECK(map(base + i * page, host[i]));
        spare.push_back(vram[i]);
        vram[i] = 0;
    }

    void to_vram(size_t i) {
        CUmemGenericAllocationHandle h = 0;
        if (!spare.empty()) {
            h = spare.back();
            spare.pop_back();
        } else {
            const CUmemAllocationProp pv = prop(true);
            if (cuMemCreate(&h, page, &pv, 0) != CUDA_SUCCESS) return;   // no VRAM left: the page stays where it is
        }
        HP_CHECK(cuMemUnmap(base + i * page, page));
        HP_CHECK(map(base + i * page, h));
        HP_CHECK(cuMemcpy(base + i * page, alias + i * page, page));
        HP_CHECK(cuCtxSynchronize());
        vram[i] = h;
    }

    // the window of a tensor becomes the bytes [from, to) of the buffer
    void window(const void * tensor, size_t from, size_t to) {
        const std::pair<size_t, size_t> now(from / page, std::min(n, (to + page - 1) / page)), was = windows[tensor];
        if (now == was) return;
        HP_CHECK(cuCtxSynchronize());
        for (size_t i = now.first; i < now.second; i++) users[i]++;
        for (size_t i = was.first; i < was.second; i++) users[i]--;
        for (size_t i = was.first; i < was.second; i++) if (users[i] == 0 && vram[i]) to_host(i);
        for (size_t i = now.first; i < now.second; i++) if (!vram[i]) to_vram(i);
        windows[tensor] = now;
    }
};

static std::mutex ha_pages_mutex;
static std::map<void *, std::unique_ptr<ha_pages>> & ha_pages_all() {
    static auto * all = new std::map<void *, std::unique_ptr<ha_pages>>;   // not destroyed: the driver may be gone by then
    return *all;
}

void * ggml_cuda_pages_alloc(int device, size_t size) {
    ggml_cuda_set_device(device);
    std::lock_guard<std::mutex> lock(ha_pages_mutex);
    auto p = std::make_unique<ha_pages>();
    p->device = device;
    const auto on = [](const char * name) { return getenv(name) && atoi(getenv(name)) != 0; };
    if (!(on("HIATTN_PLANES") && !on("HIATTN_OFFLOAD") ? p->init_elastic(size) : p->init(size))) return nullptr;
    void * base = (void *) p->base;
    ha_pages_all()[base] = std::move(p);
    return base;
}

void * ggml_cuda_pages_scratch(int device, size_t size, size_t in_vram) {
    ggml_cuda_set_device(device);
    ha_pages P;   // only its helpers: the memory stays until the process ends
    const CUmemAllocationProp ph = P.prop(false), pv = P.prop(true);
    size_t gh = 0, gv = 0;
    HP_CHECK(cuMemGetAllocationGranularity(&gh, &ph, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    HP_CHECK(cuMemGetAllocationGranularity(&gv, &pv, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    P.page = std::max(gh, gv);
    const size_t n = (size + P.page - 1) / P.page;
    CUdeviceptr at = 0;
    if (cuMemAddressReserve(&at, n * P.page, 0, 0, 0) != CUDA_SUCCESS) return nullptr;
    for (size_t i = 0; i < n; i++) {
        CUmemGenericAllocationHandle h = 0;
        if (cuMemCreate(&h, P.page, i * P.page < in_vram ? &pv : &ph, 0) != CUDA_SUCCESS) return nullptr;
        HP_CHECK(P.map(at + i * P.page, h));
        HP_CHECK(cuMemRelease(h));   // the mapping keeps it
    }
    return (void *) at;
}

bool ggml_cuda_pages_free(void * base) {
    std::lock_guard<std::mutex> lock(ha_pages_mutex);
    const auto it = ha_pages_all().find(base);
    if (it == ha_pages_all().end()) return false;
    ggml_cuda_set_device(it->second->device);
    ha_pages_all().erase(it);
    return true;
}

bool ggml_cuda_pages_clear(void * base, int value) {
    std::lock_guard<std::mutex> lock(ha_pages_mutex);
    const auto it = ha_pages_all().find(base);
    if (it == ha_pages_all().end()) return false;
    ha_pages & P = *it->second;
    for (size_t i = 0; i < P.n; i++) if (!P.elastic || P.vram[i]) HP_CHECK(cuMemsetD8(P.base + i * P.page, (unsigned char) value, P.page));
    HP_CHECK(cuCtxSynchronize());
    return true;
}

bool ggml_cuda_pages_has(const void * at) {
    std::lock_guard<std::mutex> lock(ha_pages_mutex);
    for (auto & it : ha_pages_all()) {
        const ha_pages & P = *it.second;
        if (!P.elastic && (CUdeviceptr) at >= P.base && (CUdeviceptr) at < P.base + P.n * P.page) return true;
    }
    return false;
}

static ha_pages * ha_pages_elastic_at(const void * at) {
    for (auto & it : ha_pages_all()) {
        ha_pages & P = *it.second;
        if (P.elastic && (CUdeviceptr) at >= P.base && (CUdeviceptr) at < P.base + P.n * P.page) return &P;
    }
    return nullptr;
}

bool ggml_cuda_pages_elastic(const void * at) {
    std::lock_guard<std::mutex> lock(ha_pages_mutex);
    return ha_pages_elastic_at(at) != nullptr;
}

size_t ggml_cuda_pages_missing(const void * at, size_t size) {
    std::lock_guard<std::mutex> lock(ha_pages_mutex);
    const ha_pages * P = ha_pages_elastic_at(at);
    if (!P || size == 0) return 0;
    const size_t from = (CUdeviceptr) at - P->base;
    size_t bytes = 0;
    for (size_t i = from / P->page; i < P->n && i * P->page < from + size; i++) if (!P->vram[i]) bytes += P->page;
    return bytes;
}

void ggml_cuda_pages_back(const void * at, size_t size) {
    std::lock_guard<std::mutex> lock(ha_pages_mutex);
    ha_pages * P = ha_pages_elastic_at(at);
    if (!P || size == 0) return;
    const size_t from = (CUdeviceptr) at - P->base;
    bool fresh = false;
    for (size_t i = from / P->page; i < P->n && i * P->page < from + size; i++) {
        fresh = fresh || !P->vram[i];
        P->back(i);
    }
    if (fresh) HP_CHECK(cuCtxSynchronize());        // the zeros are there before any stream writes
}

void ggml_cuda_pages_release(const void * at, size_t size) {
    std::lock_guard<std::mutex> lock(ha_pages_mutex);
    ha_pages * P = ha_pages_elastic_at(at);
    if (!P) return;
    const size_t from = (CUdeviceptr) at - P->base;
    for (size_t i = (from + P->page - 1) / P->page; (i + 1) * P->page <= from + size; i++) P->give_up(i);
}

size_t ggml_cuda_pages_held(int device) {
    std::lock_guard<std::mutex> lock(ha_pages_mutex);
    size_t bytes = 0;
    for (auto & it : ha_pages_all()) if (it.second->elastic && it.second->device == device) bytes += it.second->held;
    return bytes;
}

void ggml_cuda_pages_elastic_ranges(int device, std::vector<std::pair<const char *, const char *>> & out) {
    std::lock_guard<std::mutex> lock(ha_pages_mutex);
    for (auto & it : ha_pages_all()) {
        const ha_pages & P = *it.second;
        if (P.elastic && P.device == device) out.push_back({(const char *) P.base, (const char *) (P.base + P.n * P.page)});
    }
}

long long ggml_cuda_pages_hot(long long n_kv) {
    static const long long hot = std::max(1024, getenv("HIATTN_HOT") ? atoi(getenv("HIATTN_HOT")) : 4096);
    // shorter caches are read whole by full attention
    static const long long whole = getenv("HIATTN_HOT_ALL") ? atoll(getenv("HIATTN_HOT_ALL")) : 32768;
    return n_kv <= whole ? n_kv : hot;
}

void ggml_cuda_pages_prepare(int device, const ggml_cgraph * cgraph) {
    std::lock_guard<std::mutex> lock(ha_pages_mutex);
    if (ha_pages_all().empty()) return;
    for (int i = 0; i < ggml_graph_n_nodes((ggml_cgraph *) cgraph); i++) {
        const ggml_tensor * node = ggml_graph_node((ggml_cgraph *) cgraph, i);
        if (node->op != GGML_OP_FLASH_ATTN_EXT) continue;
        for (int s = 1; s <= 2; s++) {
            const ggml_tensor * t = node->src[s];
            const long long n_kv = t->ne[1];
            while (t->view_src) t = t->view_src;
            for (auto & it : ha_pages_all()) {
                ha_pages & P = *it.second;
                const CUdeviceptr at = (CUdeviceptr) t->data;
                if (P.elastic || P.device != device || at < P.base || at >= P.base + P.n * P.page) continue;
                const long long cells = t->ne[1], from = n_kv - ggml_cuda_pages_hot(n_kv), to = std::min(cells, n_kv + 1024);
                P.window(t->data, at - P.base + from * t->nb[1], at - P.base + to * t->nb[1]);
            }
        }
    }
}

#else

void * ggml_cuda_pages_alloc(int, size_t) { return nullptr; }
void * ggml_cuda_pages_scratch(int, size_t, size_t) { return nullptr; }
bool ggml_cuda_pages_free(void *) { return false; }
bool ggml_cuda_pages_clear(void *, int) { return false; }
bool ggml_cuda_pages_has(const void *) { return false; }
long long ggml_cuda_pages_hot(long long n_kv) { return n_kv; }
void ggml_cuda_pages_prepare(int, const ggml_cgraph *) {}
bool ggml_cuda_pages_elastic(const void *) { return false; }
void ggml_cuda_pages_back(const void *, size_t) {}
size_t ggml_cuda_pages_missing(const void *, size_t) { return 0; }
void ggml_cuda_pages_release(const void *, size_t) {}
size_t ggml_cuda_pages_held(int) { return 0; }
void ggml_cuda_pages_elastic_ranges(int, std::vector<std::pair<const char *, const char *>> &) {}

#endif
