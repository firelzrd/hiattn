#pragma once

#include "common.cuh"

// Flash attention over lists of cells (kv_rows) of a cache that lives in host memory, see hiattn-pages.h. The listed cells are
// gathered once into VRAM, through a pool of blocks kept from earlier calls, and the usual kernels read them there. The cells and
// their order in the lists do not change, so the result is the same as without it.

// whether the cells of this op are gathered
bool ggml_cuda_rows_takes(const ggml_tensor * dst);

// K, V: of the size of the most cells that the op can gather, without data
void ggml_cuda_rows_shape(const ggml_tensor * dst, ggml_tensor * K, ggml_tensor * V);

// false: not prepared, the op has to read the cells where they are
bool ggml_cuda_rows_run(ggml_backend_cuda_context & ctx, ggml_tensor * dst, void (*attn)(ggml_backend_cuda_context &, ggml_tensor *));

// cells first..last of the cache with these keys are about to be written
void ggml_cuda_rows_written(const ggml_tensor * k, int64_t first, int64_t last);

// before a graph runs: memory for its ops, and forgets the blocks written again
void ggml_cuda_rows_prepare(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph);
