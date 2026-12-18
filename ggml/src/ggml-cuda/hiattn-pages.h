#pragma once

#include "ggml-cuda.h"

#include <cstddef>
#include <utility>
#include <vector>

// A buffer whose every page lives in host memory, at device addresses that never change. Pages in use are backed by VRAM
// instead while they are hot. Where a page is changes the speed of a kernel, never its result.
void * ggml_cuda_pages_alloc(int device, size_t size);   // nullptr: not supported, or out of memory
bool   ggml_cuda_pages_free(void * base);                // false: not such a buffer
bool   ggml_cuda_pages_clear(void * base, int value);

// With HIATTN_PLANES=1 and without HIATTN_OFFLOAD such a buffer is elastic instead: its pages have no memory until they are
// needed, and give it back when their cells are kept elsewhere (see hiattn/planes.cuh).
bool   ggml_cuda_pages_elastic(const void * at);
void   ggml_cuda_pages_back(const void * at, size_t size);      // memory for these bytes: VRAM, or host memory if there is none
size_t ggml_cuda_pages_missing(const void * at, size_t size);   // what that would take
void   ggml_cuda_pages_release(const void * at, size_t size);   // of the pages that lie wholly inside; no kernel may use them
size_t ggml_cuda_pages_held(int device);                        // VRAM of the elastic buffers
void   ggml_cuda_pages_elastic_ranges(int device, std::vector<std::pair<const char *, const char *>> & out);

// memory for intermediate results with only its first in_vram bytes in VRAM, the rest is in host memory; never a buffer as above
void * ggml_cuda_pages_scratch(int device, size_t size, size_t in_vram);   // nullptr: out of memory

bool   ggml_cuda_pages_has(const void * at);             // whether the address is in such a buffer

// how many of the newest cells are in VRAM when attention reads n_kv cells
long long ggml_cuda_pages_hot(long long n_kv);

// before a graph runs: VRAM for the newest cells of every cache that its attention reads
void ggml_cuda_pages_prepare(int device, const ggml_cgraph * cgraph);
