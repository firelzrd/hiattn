// Scores chosen positions of a token sequence one token at a time (where indexed attention is used, see
// ggml/src/ggml-cuda/hiattn.cu); everything else is read in batches with full attention. Each scored position is
// computed twice, window by window: once with full and once with indexed attention, so the prefix is read once.
//
// usage: llama-hiattn-eval MODEL INPUT.bin OUTPUT.txt N_CTX
// INPUT (int32): n_tokens, tokens..., n_windows, (start, length)...   windows ascending, not overlapping
// OUTPUT: per scored position p (predicting token p + 1): p, then -log probability of token p + 1 and 1 if it is the
// argmax, for full attention and for indexed attention
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char ** argv) {
    if (argc != 5) { fprintf(stderr, "usage: %s MODEL INPUT OUTPUT N_CTX\n", argv[0]); return 1; }
    FILE * in = fopen(argv[2], "rb");
    int32_t n = 0, n_windows = 0;
    if (!in || fread(&n, 4, 1, in) != 1) { fprintf(stderr, "cannot read %s\n", argv[2]); return 1; }
    std::vector<llama_token> tokens(n);
    if (fread(tokens.data(), 4, n, in) != (size_t) n || fread(&n_windows, 4, 1, in) != 1) return 1;
    std::vector<int32_t> windows(2 * n_windows);
    if (fread(windows.data(), 4, windows.size(), in) != windows.size()) return 1;
    fclose(in);

    // CUDA graphs are recorded again when HIATTN changes; HIATTN_EVAL_NOGRAPH=1 turns them off
    if (getenv("HIATTN_EVAL_NOGRAPH")) setenv("GGML_CUDA_DISABLE_GRAPHS", "1", 1);
    setenv("HIATTN", "0", 1);
    ggml_backend_load_all();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = atoi(argv[4]);
    cp.n_batch = 2048;
    cp.n_ubatch = getenv("HIATTN_EVAL_UBATCH") ? atoi(getenv("HIATTN_EVAL_UBATCH")) : 512;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    // HIATTN_EVAL_PASS=0 or 1: only full or only indexed attention, without going back (a recurrent state cannot go
    // back a whole window); the other columns are -1
    const int only = getenv("HIATTN_EVAL_PASS") ? atoi(getenv("HIATTN_EVAL_PASS")) : -1;
    if (only >= 0) cp.swa_full = false;   // no window is read twice, so sliding-window layers need no full cache
    if (only < 0 && (llama_model_is_recurrent(model) || llama_model_is_hybrid(model))) {
        fprintf(stderr, "a recurrent state cannot go back a window: set HIATTN_EVAL_PASS=0 (full) or 1 (indexed)\n");
        return 1;
    }
    if (getenv("HIATTN_EVAL_KV8")) {   // the KV cache in q8_0, which the index reads directly
        cp.type_k = GGML_TYPE_Q8_0;
        cp.type_v = GGML_TYPE_Q8_0;
    }
    // only indexed attention: the buffers are reserved for it, without the room that full attention needs
    // (HIATTN_EVAL_RESERVE_FULL=1: with that room, to check that the result does not depend on it)
    if (only == 1 && !getenv("HIATTN_EVAL_RESERVE_FULL")) setenv("HIATTN", "1", 1);
    llama_context * ctx = llama_init_from_model(model, cp);
    setenv("HIATTN", "0", 1);
    if (!ctx) return 1;
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    FILE * out = fopen(argv[3], "w");
    int at = 0;
    auto decode = [&](int count) {
        if (llama_decode(ctx, llama_batch_get_one(tokens.data() + at, count)) != 0) {
            fprintf(stderr, "decode failed at %d\n", at);
            exit(1);
        }
        at += count;
    };
    const auto seconds = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    // HIATTN_EVAL_DIRTY=1: the context has held another text before (the same tokens backwards), nothing of it may be left
    if (getenv("HIATTN_EVAL_DIRTY")) {
        std::vector<llama_token> other(tokens.rbegin(), tokens.rend());
        for (int p = 0; p < windows[0]; p += 2048) {
            if (llama_decode(ctx, llama_batch_get_one(other.data() + p, std::min(windows[0] - p, 2048))) != 0) return 1;
        }
        llama_memory_clear(llama_get_memory(ctx), false);
    }
    for (int w = 0; w < n_windows; w++) {
        const int start = windows[2 * w], length = windows[2 * w + 1];
        // HIATTN_EVAL_PP=1: the text before the windows is read with the index as well (see HIATTN_PP)
        if (getenv("HIATTN_EVAL_PP")) setenv("HIATTN", "1", 1);
        const int from = at;
        double began = seconds();
        while (at < start) decode(std::min(start - at, 2048));
        llama_synchronize(ctx);
        if (start > from) fprintf(stderr, "eval: text %d to %d: %.1f t/s\n", from, start, (start - from) / (seconds() - began));
        // HIATTN_EVAL_STATE=1: the context is saved, cleared and restored before the window
        if (getenv("HIATTN_EVAL_STATE")) {
            std::vector<uint8_t> state(llama_state_seq_get_size(ctx, 0));
            const size_t got = llama_state_seq_get_data(ctx, state.data(), state.size(), 0);
            llama_memory_clear(llama_get_memory(ctx), true);
            const size_t set = got ? llama_state_seq_set_data(ctx, state.data(), got, 0) : 0;
            fprintf(stderr, "eval: state of %zu bytes, %zu restored\n", got, set);
            if (set == 0) return 1;
        }
        // HIATTN_EVAL_SHIFT=N: N cells after the first 1024 are removed and the later ones move up
        if (getenv("HIATTN_EVAL_SHIFT")) {
            const int cut = atoi(getenv("HIATTN_EVAL_SHIFT"));
            llama_memory_t mem = llama_get_memory(ctx);
            if (!llama_memory_can_shift(mem) || !llama_memory_seq_rm(mem, 0, 1024, 1024 + cut)) {
                fprintf(stderr, "eval: this context cannot be shifted\n");
                return 1;
            }
            llama_memory_seq_add(mem, 0, 1024 + cut, -1, -cut);
        }
        setenv("HIATTN", "0", 1);
        const int count = std::min(length, n - 1 - start);
        std::vector<double> nll[2];
        std::vector<int> hit[2];
        // the window once with each attention, each on the keys and values it wrote itself
        for (int indexed = 0; indexed < 2; indexed++) {
            if (only >= 0 && indexed != only) {
                nll[indexed].assign(count, -1.0);
                hit[indexed].assign(count, -1);
                continue;
            }
            if (indexed) setenv("HIATTN", "1", 1);
            double spent = 0;
            for (int p = start; p < start + count; p++) {
                began = seconds();
                decode(1);
                const float * logits = llama_get_logits_ith(ctx, -1);
                if (p >= start + 16) spent += seconds() - began;
                float top = logits[0];
                int best = 0;
                for (int i = 1; i < n_vocab; i++) if (logits[i] > top) { top = logits[i]; best = i; }
                double sum = 0;
                for (int i = 0; i < n_vocab; i++) sum += std::exp((double) logits[i] - top);
                const int target = tokens[p + 1];
                nll[indexed].push_back(std::log(sum) + top - logits[target]);
                hit[indexed].push_back(best == target ? 1 : 0);
            }
            setenv("HIATTN", "0", 1);
            if (count > 16) fprintf(stderr, "eval: %s at %d: %.1f t/s\n", indexed ? "indexed" : "full", start, (count - 16) / spent);
            if (only >= 0) continue;   // go on from the end of the window
            // forget the window: the next pass, and the text after it, start from full attention again
            llama_memory_seq_rm(llama_get_memory(ctx), 0, start, -1);
            at = start;
        }
        for (int i = 0; i < count; i++) {
            fprintf(out, "%d %.6f %d %.6f %d\n", start + i, nll[0][i], hit[0][i], nll[1][i], hit[1][i]);
        }
    }
    fclose(out);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
