#include "llama-hiattn.h"

#include "llama-arch.h"
#include "llama-cparams.h"
#include "llama-impl.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-model.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

// the models that were tested, told apart by their shape
struct hiattn_model {
    llm_arch     arch;
    uint32_t     n_layer, n_head, n_head_kv;    // layers with a cache of their own: looped layers count each time
    uint32_t     n_ctx_train;                   // 0: any
    const char * name;
    const char * settings;
};

static const hiattn_model HIATTN_MODELS[] = {
    { LLM_ARCH_QWEN2,         28, 28, 4, 1010000, "Qwen2.5-7B-Instruct-1M",  "HIATTN_READ_GROUPS=6144,1216,512,512 HIATTN_ALIKE=6 HIATTN_SUBS=32" },
    { LLM_ARCH_QWEN2,         48, 40, 8, 1010000, "Qwen2.5-14B-Instruct-1M", "HIATTN_READ_GROUPS=6144,1216,512,512 HIATTN_ALIKE=6 HIATTN_SUBS=32" },
    { LLM_ARCH_NANBEIGE,      44, 48, 8, 0,       "Nanbeige4.3-3B",          "HIATTN_READ=256 HIATTN_ALIKE=6 HIATTN_SUBS=32" },
    { LLM_ARCH_INKLING2_LOOP, 48, 24, 8, 0,       "Inkling-2-Mini",          "HIATTN_READ=1216" },
};

// For all other models: more than any tested model needs, since nobody has looked at what is lost. The first quarter of the
// layers reads as much as Qwen2.5-7B, which needs the most there, the others twice the most of any tested model.
static const char * HIATTN_GENERAL = "HIATTN_READ_GROUPS=6144,2432,2432,2432 HIATTN_PP_READ=4096 HIATTN_ALIKE=6 HIATTN_SUBS=32";

static const uint32_t HIATTN_MIN_CELLS = 4096;  // HIA is never faster below, see ha_measure in hiattn.cu

static bool env_on(const char * name) {
    const char * e = getenv(name);
    return e && atoi(e) != 0;
}

bool llama_hiattn_off() {
    const char * e = getenv("HIATTN");
    return e && strcmp(e, "0") == 0;
}

static bool has_backend(const llama_model & model, int il) {
    ggml_backend_dev_t dev = model.dev_layer(il);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    return reg && ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_cache_layer") != nullptr;
}

// what keeps a layer from being read with HIA, empty: nothing
static std::string layer_missing(const llama_model & model, uint32_t il) {
    const auto & hparams = model.hparams;
    const uint32_t n_head = hparams.n_head(il), n_head_kv = hparams.n_head_kv(il), n_embd_head = hparams.n_embd_head_k(il);
    if (hparams.is_mla()) {
        return "a KV cache with keys and values per head";
    }
    if (n_embd_head != 128 || hparams.n_embd_head_v(il) != 128) {
        return format("128 dimensions per head, this model has %u", n_embd_head);
    }
    if (n_head_kv == 0 || n_head % n_head_kv != 0 || n_head/n_head_kv < 3 || n_head/n_head_kv > 8) {
        return format("3 to 8 query heads per key head, this model has %u for %u", n_head, n_head_kv);
    }
    if (hparams.attn_soft_cap || hparams.f_max_alibi_bias != 0.0f) {
        return "attention scores without a soft cap or ALiBi";
    }
    if (!has_backend(model, il)) {
        return "layers on a CUDA or HIP device";
    }
    return "";
}

bool llama_hiattn_reads(const llama_model & model, uint32_t il) {
    const auto & hparams = model.hparams;
    // every layer of Falcon-H1 has both a recurrent state and attention
    const bool recurrent = hparams.is_recr(il) && model.arch != LLM_ARCH_FALCON_H1;
    return hparams.has_kv(il) && !recurrent && !hparams.is_swa(il) && layer_missing(model, il).empty();
}

llama_hiattn llama_hiattn_for(const llama_model & model, ggml_type type_k, ggml_type type_v, uint32_t kv_size, uint32_t n_seq_max) {
    llama_hiattn res;

    const auto & hparams = model.hparams;

    // one layer that can be read is enough
    uint32_t n_head = 0;
    uint32_t n_head_kv = 0;
    for (uint32_t il = 0; il < hparams.n_layer_all && n_head == 0; ++il) {
        // every layer of Falcon-H1 has both a recurrent state and attention
        const bool recurrent = hparams.is_recr(il) && model.arch != LLM_ARCH_FALCON_H1;
        if (!hparams.has_kv(il) || recurrent || hparams.is_swa(il)) {
            continue;
        }
        const std::string missing = layer_missing(model, il);
        if (missing.empty()) {
            n_head    = hparams.n_head(il);
            n_head_kv = hparams.n_head_kv(il);
        } else if (res.missing.empty()) {
            res.missing = missing;
        }
    }
    if (n_head == 0) {
        if (res.missing.empty()) {
            res.missing = "layers with full attention";
        }
        return res;
    }

    const auto type_ok = [](ggml_type type) { return type == GGML_TYPE_F16 || type == GGML_TYPE_Q8_0; };
    if (!type_ok(type_k) || !type_ok(type_v)) {
        res.missing = format("a KV cache in f16 or q8_0, this one is in %s and %s", ggml_type_name(type_k), ggml_type_name(type_v));
        return res;
    }
    if (n_seq_max > 1) {
        res.missing = format("one sequence in the KV cache, this context has %u (use -np 1)", n_seq_max);
        return res;
    }
    if (kv_size < HIATTN_MIN_CELLS) {
        res.missing = format("a context of %u tokens or more, this one has %u", HIATTN_MIN_CELLS, kv_size);
        return res;
    }

    const char * settings = HIATTN_GENERAL;
    for (const auto & m : HIATTN_MODELS) {
        if (m.arch == model.arch && m.n_layer == hparams.n_layer_all && m.n_head == n_head && m.n_head_kv == n_head_kv &&
                (m.n_ctx_train == 0 || m.n_ctx_train == hparams.n_ctx_train)) {
            settings   = m.settings;
            res.tested = m.name;
            break;
        }
    }

    res.missing.clear();
    // MODEL is not a setting: caches of other shapes or types must not share the measured switch points
    res.settings = format("HIATTN=1 HIATTN_PP=1 HIATTN_REST=2 %s MODEL=%s-%u-%u-%u-%s-%s", settings, llm_arch_name(model.arch),
            hparams.n_layer_all, n_head, n_head_kv, ggml_type_name(type_k), ggml_type_name(type_v));

    return res;
}

bool llama_hiattn_in_ram(const llama_model & model, uint32_t kv_size, uint32_t n_seq_max) {
    if (kv_size <= 32768 || llama_hiattn_off()) {
        return false;
    }
    const char * e = getenv("HIATTN_OFFLOAD");
    if (e && *e) {
        return atoi(e) != 0;
    }
    // several sequences do not use the row lists that gather the cells in VRAM: they would be read from RAM one by one
    return model.arch == LLM_ARCH_QWEN4EXP && !env_on("HIATTN_PLANES") && llama_memory_hybrid_idx::pool_rows_allowed(model.hparams, n_seq_max);
}

bool llama_hiattn_reserve(const llama_model & model) {
    if (llama_hiattn_off()) {
        return true;
    }
    typedef bool (*reserve_fn)();
    for (uint32_t il = 0; il < model.hparams.n_layer_all; ++il) {
        if (!has_backend(model, il)) {
            continue;
        }
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(model.dev_layer(il));
        if (auto fn = (reserve_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_cache_index_reserve")) {
            return fn();
        }
        break; // one call does it for all layers and devices
    }
    return true;
}

// as warnings: the programs do not show the infos of the library
void llama_hiattn_report(const llama_model & model, const llama_cparams & cparams, ggml_type type_k, ggml_type type_v) {
    if (llama_hiattn_off()) {
        LLAMA_LOG_INFO("%s: HIA is off (HIATTN=0), full attention is used\n", __func__);
        return;
    }

    if (model.arch == LLM_ARCH_QWEN4EXP) {
        if (!cparams.offload_kqv || !has_backend(model, model.hparams.n_layer_all - 1)) {
            LLAMA_LOG_WARN("%s: HIA is not used: it needs the KV cache on a CUDA device\n", __func__);
        } else if (llama_hiattn_in_ram(model, cparams.n_ctx_seq, cparams.n_seq_max)) {
            LLAMA_LOG_WARN("%s: HIA is on for this model's own sparse attention: where the backend can, it keeps the KV cache in RAM and "
                    "copies of the cells in use in VRAM; the output does not change, HIATTN=0 turns it off\n", __func__);
        } else {
            LLAMA_LOG_WARN("%s: HIA is not used: for this model it needs a context of more than 32768 tokens, one sequence (-np 1) and "
                    "no other choice in HIATTN_OFFLOAD or HIATTN_PLANES\n", __func__);
        }
        return;
    }

    llama_hiattn hia = llama_hiattn_for(model, type_k, type_v, cparams.n_ctx_seq, cparams.n_seq_max);
    if (hia.missing.empty()) {
        if (!cparams.flash_attn) {
            hia.missing = "flash attention (-fa on)";
        } else if (!cparams.offload_kqv) {
            hia.missing = "the KV cache on the GPU";
        } else if (!cparams.causal_attn || cparams.embeddings) {
            hia.missing = "text generation, this context computes embeddings";
        }
    }
    if (!hia.missing.empty()) {
        LLAMA_LOG_WARN("%s: HIA is not used, full attention is: HIA needs %s\n", __func__, hia.missing.c_str());
    } else if (hia.tested) {
        LLAMA_LOG_WARN("%s: HIA is on with the settings tested for %s: in long contexts it replaces full attention where it is faster, "
                "replies are then close to those of full attention, not identical; HIATTN=0 turns it off\n", __func__, hia.tested);
    } else {
        LLAMA_LOG_WARN("%s: HIA is on with general settings, it was not tested with this model: in long contexts it replaces full attention "
                "where it is faster, replies are then close to those of full attention, not identical; HIATTN_READ_GROUPS and others "
                "(docs/hiattn.md) change the settings, HIATTN=0 turns it off\n", __func__);
    }
}
