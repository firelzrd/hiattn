#include "common.cuh"

// whether HIATTN is set and a cache of n_kv cells is long enough for it
bool ggml_cuda_hiattn_applies(long long n_kv);

// whether prompts (several queries) of a cache of n_kv cells are read with the index too (HIATTN_PP)
bool ggml_cuda_hiattn_prompt_applies(long long n_kv);

// whether this op is one for indexed attention, as far as its shapes tell (the op can still be left to full attention)
bool ggml_cuda_hiattn_takes(const ggml_tensor * dst);

// whether tokens or prompts of such a cache may be read with the index
bool ggml_cuda_hiattn_applies_any(long long n_kv);

// indexed attention in place of this flash attention op, if it applies (see hiattn.cu); false: not done
bool ggml_cuda_hiattn(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// cells first..last of the cache with these keys are about to be written. The index is a part of the cache: it keeps all
// chunks before the first cell written again
// in_order: the cells hold one text without gaps, else full attention is used
void ggml_cuda_hiattn_written(const ggml_tensor * k, int64_t first, int64_t last, bool in_order);
// the cache says which layer of how many in the model a key tensor belongs to
void ggml_cuda_hiattn_layer(const ggml_tensor * k, int layer, int layers);

// the host or another backend reads or writes these bytes of a cache: they get memory, and closed chunks come back into the cache
void ggml_cuda_hiattn_access(const void * at, size_t size);
// some keys are in bit planes in the cache itself (HIATTN_KPLANES): the two calls around this one are for any buffer then
bool ggml_cuda_hiattn_folds();

// changes when indexed attention launches other kernels than before: recorded graphs are stale then
int ggml_cuda_hiattn_epoch();

// the buffer is about to be freed
void ggml_cuda_hiattn_freed(const void * base, size_t size);

// before a graph runs: forgets the chunks written again; HIATTN_POOL_STAT=n: a report every n graphs
void ggml_cuda_hiattn_prepare(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph);
