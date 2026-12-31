#include "common.cuh"

#include <mutex>

// whether HIA is on for the cache that the keys k are a view of, and the view is long enough for it
bool ggml_cuda_hiattn_applies(const ggml_tensor * k);

// the same for prompts (several queries, HIATTN_PP)
bool ggml_cuda_hiattn_prompt_applies(const ggml_tensor * k);

// Contexts of several threads share the indexes. Held while a graph is computed; empty if no cache can use HIA.
std::unique_lock<std::recursive_mutex> ggml_cuda_hiattn_lock();

// whether this op is one for indexed attention, as far as its shapes tell (the op can still be left to full attention)
bool ggml_cuda_hiattn_takes(const ggml_tensor * dst);

// for an op that full attention computes: whether HIA may have been expected when its room was reserved
bool ggml_cuda_hiattn_left_over(const ggml_tensor * dst);

// indexed attention in place of this flash attention op, if it applies (see hiattn.cu); false: not done
bool ggml_cuda_hiattn(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// cells first..last of the cache with these keys are about to be written. The index is a part of the cache: it keeps all
// chunks before the first cell written again
// in_order: the cells hold one text without gaps, else full attention is used
void ggml_cuda_hiattn_written(const ggml_tensor * k, int64_t first, int64_t last, bool in_order);
// The cache says which layer of how many in the model a key tensor belongs to, and the settings for the model: words like the
// environment variables ("HIATTN=1 HIATTN_REST=2"), which the user's own variables override. nullptr: HIA only if the user
// sets HIATTN. Caches with the same words share the measured switch points, so the engine adds what tells models apart.
// layer -1: the cache is about to be freed
void ggml_cuda_hiattn_layer(const ggml_tensor * k, int layer, int layers, const char * settings);

// VRAM that the index of one layer takes with these settings, and once per device the work space
size_t ggml_cuda_hiattn_size(const char * settings, int64_t n_head_kv, int64_t cells, size_t * work);

// Takes this VRAM for all caches whose engine gave settings, if they do not have it yet. The engine calls it when its other
// buffers are there. If it does not fit, these caches are read with full attention.
bool ggml_cuda_hiattn_reserve(int (*device_of)(const ggml_tensor *));

// the host or another backend reads or writes these bytes of a cache: they get memory, and closed chunks come back into the cache
void ggml_cuda_hiattn_access(const void * at, size_t size);
// some keys are in bit planes in the cache itself (HIATTN_KPLANES): the two calls around this one are for any buffer then
bool ggml_cuda_hiattn_folds();

// changes when indexed attention is switched or launches other kernels than before: recorded graphs are stale then
int ggml_cuda_hiattn_graph_state();

// the backend context is about to be freed
void ggml_cuda_hiattn_context_freed(const ggml_backend_cuda_context & ctx);

// the buffer is about to be freed
void ggml_cuda_hiattn_freed(const void * base, size_t size);

// before a graph runs: forgets the chunks written again; HIATTN_POOL_STAT=n: a report every n graphs
void ggml_cuda_hiattn_prepare(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph);
