#pragma once

#include "ggml.h"

#include <cstdint>
#include <string>

struct llama_model;
struct llama_cparams;

// HIA (docs/hiattn.md) is on by default for every model that it can read. This chooses its settings.
struct llama_hiattn {
    std::string settings;           // named like the environment variables, which override them; empty: HIA cannot be used
    const char * tested = nullptr;  // the model they were tested with; nullptr: the general settings
    std::string missing;            // the requirement that is not met
};

llama_hiattn llama_hiattn_for(const llama_model & model, ggml_type type_k, ggml_type type_v, uint32_t kv_size, uint32_t n_seq_max);

// whether HIA can read this layer, as far as the model tells
bool llama_hiattn_reads(const llama_model & model, uint32_t il);

// whether the user has turned everything off with HIATTN=0
bool llama_hiattn_off();

// whether a long cache is kept in RAM, with a part of it in VRAM (HIATTN_OFFLOAD, by default for Qwen4)
bool llama_hiattn_in_ram(const llama_model & model, uint32_t kv_size, uint32_t n_seq_max);

// VRAM for the indexes of all caches that do not have it yet; false: it does not fit, full attention is used, and
// the backend has said so
bool llama_hiattn_reserve(const llama_model & model);

// one line in the log: whether HIA is on, with which settings, or why not
void llama_hiattn_report(const llama_model & model, const llama_cparams & cparams, ggml_type type_k, ggml_type type_v);
