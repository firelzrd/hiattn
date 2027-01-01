# HIA: Hierarchical Indexed Attention

HIA makes long contexts faster on NVIDIA GPUs (CUDA) and AMD GPUs (HIP) without training or converting the model. Full attention reads every cell of the KV cache for every token. HIA keeps an index of the older cells, reads exactly only the cells that matter for the token, and lets summaries stand in for the rest. It can also move older cells out of VRAM when VRAM runs short.

In the code and in all settings the name is `hiattn`. HIA is on by default for every model that it can read. `HIATTN=0` turns all of it off.

## Quick start

There is nothing to switch on. Any program that keeps one text in a KV cache on the CUDA or HIP backend uses HIA from the length where it is faster, for example `llama-server`, which then has one slot unless `-np` says otherwise. When a context is created, one line in the log says whether HIA is on and with which kind of settings, or which requirement is not met.

The settings are chosen from the model, which is recognised by its architecture and shape, not by its file name:

| Model | Settings chosen |
|---|---|
| Qwen2.5-7B-Instruct-1M, Qwen2.5-14B-Instruct-1M | `HIATTN=1 HIATTN_PP=1 HIATTN_REST=2 HIATTN_READ_GROUPS=6144,1216,512,512 HIATTN_ALIKE=6 HIATTN_SUBS=32` |
| Nanbeige4.3-3B | `HIATTN=1 HIATTN_PP=1 HIATTN_REST=2 HIATTN_READ=256 HIATTN_ALIKE=6 HIATTN_SUBS=32` |
| Inkling-2-Mini | `HIATTN=1 HIATTN_PP=1 HIATTN_REST=2 HIATTN_READ=1216` |
| Qwen4 (sparse attention of its own) | `HIATTN_OFFLOAD=1 HIATTN_POOL=1024`, without `HIATTN` |
| Every other model that meets the [requirements](#requirements) | `HIATTN=1 HIATTN_PP=1 HIATTN_REST=2 HIATTN_READ_GROUPS=6144,2432,2432,2432 HIATTN_PP_READ=4096 HIATTN_ALIKE=6 HIATTN_SUBS=32` |

- Replies in long contexts are close to those of full attention, not identical. With Qwen4 they are identical: only the place of its cells changes.
- The last row is for models that nobody has tested. It reads more than any tested model needs, so it is slower than it could be. Compare it with full attention before you rely on it, and see [Main](#main) for the settings to change.
- Settings are environment variables. One that you set always wins over the one chosen here, and the others stay as they are. `HIATTN_READ` also replaces the chosen `HIATTN_READ_GROUPS`, and `HIATTN_PP_READ` the chosen `HIATTN_PP_READ_GROUPS`.
- `HIATTN=0` gives exactly the output of llama.cpp without HIA.
- The index of HIA takes VRAM of its own: about 14% of the size of a `q8_0` cache with `HIATTN_SUBS=32`, 5% with 8, and some work space per GPU (Qwen2.5-7B with 81920 cells: 2380 MiB for the cache, 399 MiB for the index with its work space). It is part of the "context" size that llama.cpp prints and of what `--fit` counts, and it is allocated at the start. If it does not fit next to a `-c` that you chose, full attention is used for all layers and a message says so: a smaller `-c` leaves room for it.
- Set `HIATTN_PLANES=1` to move older cells out of VRAM when it runs short (not for Qwen4). It is not on by default.
- Add `GGML_CUDA_P2P=1` when the model is split over GPUs that can reach each other directly.
- The right read sizes depend on the model: Qwen2.5-7B loses accuracy without its `HIATTN_READ_GROUPS`.
- Nanbeige4.3-3B found the same 159 of 160 hidden codes at 256k tokens with every read size from 64 to 6144 clusters, but fewer without `HIATTN_ALIKE` and `HIATTN_SUBS`. Generation at 131k on an RTX 3090: 37.0 tokens/s with `HIATTN_READ_GROUPS=6144,1216,512,512`, 44.3 with `HIATTN_READ=512`, 46.1 with 256, 46.7 with 128, 47.5 with 64.

## Requirements

HIA takes over an attention operation only if all of this holds. Otherwise full attention is used, with the same result as without HIA.

- The CUDA or HIP backend, with flash attention on. See [AMD GPUs](#amd-gpus).
- A KV cache in `f16` or `q8_0`, and 128 dimensions per head.
- 3 to 8 query heads per key head.
- One text in the cache: the cells follow the text, without gaps. See [Limits](#limits).
- `llama-server` therefore starts with 1 slot instead of 4 where HIA can be used: requests that come at the same time wait for each other. With `-np N` it has N slots, and with more than one HIA is not used. `HIATTN=0` brings back the 4 slots.
- Text generation. Contexts that compute embeddings, encoders and training always use full attention.
- Scores without a soft cap and without ALiBi.
- A context of 4096 tokens or more, and enough cells in it: see `HIATTN_MIN` and `HIATTN_PP_MIN`.

For Qwen4, whose cache is moved to RAM: an NVIDIA GPU, a context of more than 32768 tokens, `-np 1`, and enough free RAM for the whole cache. Without enough RAM the cache stays in VRAM, and a message says so.

This frees VRAM and is faster in long contexts, but not in short ones. On two RTX 3090s, with Qwen4-35B-A3B Q2_K and a text of 39k tokens in a context of 65536, it read the prompt at 3,669 tokens/s and generated 103.7, against 4,753 and 109.1 with `HIATTN=0`. The output was identical. If your texts stay that short and the cache fits in VRAM, set `HIATTN=0`.

## AMD GPUs

HIA runs on AMD GPUs through the HIP backend, which is built from the same sources. The settings are the same. Differences:

- Tested on one GPU only: a Radeon 8060S (Strix Halo, `gfx1151`, RDNA3) with ROCm 7.2.1. For other GPUs it is only known which ones it compiles for: `gfx1030`, `gfx1100` and `gfx1201`.
- On RDNA3 the scans use the matrix instructions of the GPU (WMMA). Other AMD GPUs do the same work with ordinary instructions, more slowly.
- GPUs with waves of 64 lanes (GCN and CDNA, such as the MI series) are not supported: full attention is used there, and a message says so.
- Cells cannot be moved to RAM. With `HIATTN_PLANES=1` or `HIATTN_OFFLOAD=1` the cache stays in VRAM, and a message says so. So for Qwen4, which uses only that part, HIA does nothing on AMD GPUs.

Measured on the Radeon 8060S, Qwen2.5-7B with the settings above, means of three runs with `q8_0` and of two with `f16`. Generation in tokens/s at 131k cells:

| Cache | Full attention | HIA |
|---|---|---|
| `q8_0` | 14.8 | 27.3 |
| `f16` | 7.2 | 20.2 |

The switch point for generation was measured at 24064 cells. In `llama-server`, 8 of 8 codes hidden in a text of 62k tokens were found with and without HIA.

Speed of a prompt by segment, in tokens/s, `q8_0` cache. HIA starts at the measured switch point, 31232 cells on the Radeon and 29952 on an RTX 3090:

| Segment | Radeon 8060S, full | Radeon 8060S, HIA | RTX 3090, full | RTX 3090, HIA |
|---|---|---|---|---|
| 0-16k | 1162 | 1022 | 4188 | 3837 |
| 33k-49k | 516 | 570 | 2134 | 2330 |
| 49k-66k | 403 | 547 | 1708 | 2203 |
| 115k-131k | 213 | 521 | 940 | 1955 |

The whole 131k take 366 s with full attention and 221 s with HIA on the Radeon (means of three runs), 85 and 57 s on the RTX 3090. The first segment with HIA holds the time of the startup measurement.

## Where HIA takes over

Below some length full attention is faster: it reads every cell, but a short cache is quick to read, and the index has a fixed cost. Where the two meet depends on the GPU, the model and the cache type. So unless `HIATTN_MIN` (tokens) or `HIATTN_PP_MIN` (prompts) is set, HIA measures it once per model and cache type, when the context first reaches 4096 cells:

- One layer like the model's (its heads, its cache types) is timed on random cells: full attention and HIA, at 32768 and 131072 cells for tokens, at 16384 and 65536 for a ubatch of the prompt. HIA is timed for each quarter of the layers and averaged.
- Both times are taken as lines in the length. HIA takes over where they cross, at 4096 cells at least. If full attention stays faster, HIA is not used.
- It takes about a second and prints the times and the result. Another program on the same GPU makes it vary: set the variables for repeatable runs.

Below the switch point the model runs exactly as without HIA.

## How it works

1. The cache is divided into chunks of 128 cells, and these into clusters of 8 cells. When a chunk is complete, its mean key and value and 8 to 32 means of its keys are computed on the GPU.
2. For each token and key head, the chunks are ranked by the best of their means, and the best 384 are opened.
3. The keys in the opened chunks are scanned, and the best clusters are read exactly.
4. Everything that is not read exactly is represented by a summary. The last one or two chunks are always read exactly.
5. One softmax covers the exact cells and the summaries.

A prompt works the same way, but a piece of it chooses its clusters together.

## Less VRAM: `HIATTN_PLANES=1`

While there is enough VRAM, nothing changes. When it runs short, these steps follow, each only if the one before was not enough:

1. The oldest chunks are closed: their numbers are split into an upper and a lower plane of 4 bits each. The upper planes stay in VRAM, the lower planes go to RAM.
2. Upper planes go to RAM too. Those read least often go first, by the logarithm of the number of reads, and then those not read for longest. Keys go one step later than values. An item that is read comes back to VRAM at once.
3. If RAM runs short, all lower planes are dropped, those of values first, and then the RAM copies of items that are also in VRAM.
4. If that is not enough either, chunks are pruned: the keys and values of a chunk of one key head are dropped, those read least first. Only the mean of the chunk is left, and ranking never opens it again. The first chunk, and a quarter more chunks per key head than are opened, always stay.

From step 1 on, closed chunks are read with their upper 4 bits. Pruning loses information: facts that were never asked for are read least, so they go first, as the measurements below show. If something other than HIA needs the cells, for example to save the state, they are put back into the cache. They are then close to what they were, not identical: a pruned chunk gets its mean in every cell, keys have been rounded to the format of the planes, and without their lower planes cells have only 4 bits. With `HIATTN_KEY_ROWS=1` and all lower planes they are identical.

The space counted as free is the smaller of what is really free, less `HIATTN_KEEP_FREE`, and what the limits below leave. If nothing is left to move, HIA says so once and goes over the limit.

### Measured

254k tokens on one RTX 3090. The limit covers the cache and the planes, not the model.

| Model | `HIATTN_VRAM_MAX` | `HIATTN_RAM_MAX` | Prompt t/s | Generation t/s | Peak VRAM |
|---|---|---|---|---|---|
| Qwen2.5-7B | none | none | 1907 | 66.6 | 13.6 GB |
| Qwen2.5-7B | 5200 | none | 1900 | 67.5 | 11.1 GB |
| Qwen2.5-7B | 2000 | none | 1792 | 61.7 | 8.0 GB |
| Qwen2.5-7B | 2000 | 3000 | 1780 | 58.9 | 8.0 GB |
| Inkling-2-Mini | none | none | 1002 | 65.2 | 20.4 GB |
| Inkling-2-Mini | 1200 | none | 982 | 58.9 | 17.3 GB |
| Inkling-2-Mini | 1200 | 1500 | 983 | 48.2 | 17.3 GB |

With pruning, 254k tokens, hidden codes found out of 40 per set, against none pruned:

| Model | `HIATTN_VRAM_MAX` | `HIATTN_RAM_MAX` | Chunks pruned | Codes | Generation t/s |
|---|---|---|---|---|---|
| Qwen2.5-7B | 2000 | 1500 | 55% | 116 of 120 (120) | 67.0 |
| Inkling-2-Mini | 1200 | 800 | 38% | 147 of 160 (160) | 60.8 |

## Settings

The defaults below are those without a choice for the model. What is chosen for the model is in the [Quick start](#quick-start).

### Main

| Variable | Default | Meaning |
|---|---|---|
| `HIATTN` | on if the requirements are met | `0`: everything is off, `HIATTN_OFFLOAD` and `HIATTN_PLANES` too. Any other value: on, for caches as well that HIA would leave alone by default |
| `HIATTN_MIN` | measured | Cells from which generation uses HIA. Unset: measured on the GPU before the first token from 4096 cells (see [Where HIA takes over](#where-hia-takes-over)) |
| `HIATTN_READ` | 512 | Clusters read exactly per key head and token. More is closer to full attention, and slower |
| `HIATTN_READ_GROUPS` | unset | `a,b,c,d`: `HIATTN_READ` for the four quarters of the model's layers, from the first (layers 0-6, 7-13, 14-20 and 21-27 of 28) |
| `HIATTN_REST` | 0 | What stands in for unread clusters of opened chunks. 0: a summary per cluster. 1: one per chunk for all its unread clusters. 2: the mean of the chunk, which needs the least memory. 3: nothing |
| `HIATTN_OPEN` | 384 | Chunks opened per key head |
| `HIATTN_OPEN_GROUPS` | unset | `a,b,c,d`: `HIATTN_OPEN` by layer, as above |
| `HIATTN_SUBS` | 8 | Means per chunk that rank it: 8, 16 or 32 |
| `HIATTN_ALIKE` | 0 | Rounds of k-means that group similar keys into these means. 0: neighbouring keys |
| `HIATTN_NEAR` | 0 | At least this many cells at the end are read exactly, at most 8192 |
| `HIATTN_KPLANES` | 3 on integrated RDNA3 GPUs, else 0 | `b` (2 to 8), RDNA3 with a `q8_0` cache only: the keys of complete chunks are folded into bit planes in their place in the cache, so this takes no more memory. The scan of the opened chunks reads their top `b` planes; the chosen rows are still read exactly. Before full attention, a rewind, or the host (for example to save the state) needs these cells, they are put back as they were. 0: off |

### Prompts

| Variable | Default | Meaning |
|---|---|---|
| `HIATTN_PP` | 0 | 1: prompts use HIA as well. Chosen for every model that uses HIA |
| `HIATTN_PP_MIN` | measured | Cells from which prompts use HIA. Unset: measured on the GPU before the first prompt of 32 tokens or more from 4096 cells |
| `HIATTN_PP_READ` | 2048 | Clusters read exactly per key head and piece of a prompt |
| `HIATTN_PP_READ_GROUPS` | unset | `a,b,c,d`: `HIATTN_PP_READ` by layer, as above |
| `HIATTN_PP_QUERIES` | 16 | Tokens of a piece that take part in the choice, at most 16 |

### Memory

| Variable | Default | Meaning |
|---|---|---|
| `HIATTN_PLANES` | 0 | 1: move older cells out of VRAM when it runs short. For caches of more than 32768 cells and one stream. Needs `HIATTN_PP=1` |
| `HIATTN_VRAM_MAX` | none | MiB of VRAM per GPU for the cache and the planes |
| `HIATTN_RAM_MAX` | none | MiB of RAM for planes. 0: lower planes are dropped at once, and upper planes cannot leave VRAM |
| `HIATTN_KEEP_FREE` | 512 | MiB of VRAM and of RAM to leave free |
| `HIATTN_LOWER` | unset | Lower planes are read only if they are in VRAM. 0: never. 1: from RAM as well, which is very slow |
| `HIATTN_KEY_ROWS` | 0 | 1: closed keys keep the scales of `q8_0`. Default: a range per dimension and chunk, which loses less on 4 bits |

### The older way to use RAM

With `HIATTN_OFFLOAD=1` the whole cache is in RAM, with its newest cells and a pool of copies in VRAM. Qwen4 uses this. For other models use `HIATTN_PLANES`.

| Variable | Default | Meaning |
|---|---|---|
| `HIATTN_OFFLOAD` | 1 for Qwen4 with one sequence, else 0 | 1: keep caches of more than 32768 cells in RAM. If there is not enough RAM they stay in VRAM |
| `HIATTN_POOL` | 1024 for Qwen4, else 0 | MiB of VRAM per GPU for copies of cells that were read |
| `HIATTN_POOL_KEYS` | 60 | Percent of the pool for keys. Not used by Qwen4 |
| `HIATTN_POOL_BITS` | 4 | 4, or 8 for copies in the format of the cache. Qwen2.5-7B needs 8. Not used by Qwen4 |
| `HIATTN_HOT` | 4096 | Newest cells kept in VRAM, at least 1024 |
| `HIATTN_HOT_ALL` | 32768 | Up to this many cells the whole cache is in VRAM |
| `HIATTN_ROWS` | 1 | Qwen4: gather the cells it chose into VRAM before they are read. 0: off |
| `HIATTN_ROOM` | 0 | Qwen4: room in VRAM for this many gathered cells. 0: for all cells of the cache. Further cells are read from RAM, which is far slower |

### Related settings of the backend

| Variable | Meaning |
|---|---|
| `GGML_CUDA_P2P` | Set to let GPUs copy to each other directly |
| `GGML_CUDA_FA_FOLD_BIAS` | 1: faster prompts with full attention on models with a relative position bias, such as Inkling. Use it for a fair comparison with HIA |

### Checks and reports

| Variable | Meaning |
|---|---|
| `HIATTN_CHECK` | Run full attention as well and report the difference |
| `HIATTN_PROF` | Report the time per section. Slows everything down |
| `HIATTN_PLANES_STAT` | Report every time that planes are moved |
| `HIATTN_KPLANES_STAT` | Report every time that folded keys are put back |
| `HIATTN_PLANES_CHECK` | Compare the maps on the GPU with the books of the host after every graph, and abort if they differ. Slow |
| `HIATTN_POOL_STAT` | `n`: report on the index and the pool every `n` graphs |
| `HIATTN_NOGRAPH` | No CUDA graphs for generation with HIA |
| `HIATTN_DROP_ALL` | Build the whole index again when any cell is written again |
| `HIATTN_DUMP`, `HIATTN_DUMP_PP` | Files for traces of the clusters that generation (needs `HIATTN_NOGRAPH=1`) and prompts read, for `hiattn/ladder-sim.cpp` |
| `HIATTN_SPREAD` | `a`: rank chunks by the mean score of their keys plus `a` standard deviations, for comparison |
| `HIATTN_FAKE_K`, `HIATTN_FAKE_V`, `HIATTN_FAKE_S`, `HIATTN_FAKE_BITS` | Round older keys, values or cluster summaries to fewer bits, to see what is lost. The modes are listed at `ha_fake` in `hiattn/core.cuh` |

### `llama-hiattn-eval`

`llama-hiattn-eval MODEL INPUT.bin OUTPUT.txt N_CTX` scores a text with full attention and with HIA. The file formats are described in `examples/hiattn-eval/hiattn-eval.cpp`.

| Variable | Meaning |
|---|---|
| `HIATTN_EVAL_PASS` | 0: only full attention, 1: only HIA. Default: both |
| `HIATTN_EVAL_PP` | Set to read the text before the scored windows with HIA as well |
| `HIATTN_EVAL_KV8` | Set for a cache in `q8_0`. Default: `f16` |
| `HIATTN_EVAL_UBATCH` | Size of a ubatch, default 512 |
| `HIATTN_EVAL_DIRTY` | Set to fill the context with another text first |
| `HIATTN_EVAL_STATE` | Set to save, clear and restore the context before a window |
| `HIATTN_EVAL_SHIFT` | `n`: remove `n` cells after the first 1024 and shift the rest, before a window |
| `HIATTN_EVAL_NOGRAPH` | Set to switch CUDA graphs off |
| `HIATTN_EVAL_RESERVE_FULL` | Set to reserve the memory that full attention needs, with `HIATTN_EVAL_PASS=1` |

## Limits

- One sequence. If a cache holds several sequences in one stream, its cells do not follow one text, and full attention is used.
- A context shift leaves a gap in the cells. With HIA on, the cells are moved together and the index is built again. Where that is not possible, or if a part is removed without a shift, full attention is used until the cache is cleared, and a message says so once.
- Older cells that were split when VRAM ran short are read with 4 bits from then on, even while their lower 4 bits are still in RAM: to read those there (`HIATTN_LOWER=1`) makes generation several times slower (Qwen2.5-7B, 62k tokens, one RTX 3090 on PCIe 3.0 x16: 14 instead of 76 tokens/s), and they are not brought back to VRAM. They serve to put cells back into the cache. So when RAM runs short they are dropped all at once, not the least read first, which does not change replies. There is no choice of modes (`quality`, `balanced`, `speed`, `uma`) as in the edition for vLLM.
- After pruning, a saved state holds the means of the pruned chunks, not their cells.
- The index is not part of a saved state. It is built again from the cells after the state is loaded.
- Contexts of one process share the work space of a GPU. They can use HIA in turns or from several threads, but the graphs of one wait for those of the other.
- HIA is an approximation. Compare it with full attention on your own model, with facts hidden in a long text as well as with the likelihood of a text.

## Not implemented

- Moving planes to an SSD. `HIATTN_SSD_DIR`, `HIATTN_SSD_MAX` and `HIATTN_SSD_WRITES` are read, but have no effect yet.

## Using HIA in another engine

HIA lives in the CUDA backend and needs only this from the engine (`ggml-cuda/hiattn.h`):

1. Attention as one flash attention op over a KV cache, with a mask. HIA takes the op over (`ggml_cuda_hiattn`) or leaves it to full attention.
2. Before a cache is used, the layer of each key tensor, the number of layers of the model, and the settings for the model (`ggml_cuda_hiattn_layer`). Settings by group of layers use the layer. A cache without settings uses HIA only if `HIATTN` is set. Once more before the cache is freed, with layer -1.
3. Before cells are written, which cells, and whether the cells still hold one text without gaps (`ggml_cuda_hiattn_written`). The index follows the writes, so a new prompt does not build it again.
4. Before each graph, a call between graphs (`ggml_cuda_hiattn_prepare`). Chunks are closed, moved and pruned there. An engine that records CUDA graphs records them again when `ggml_cuda_hiattn_graph_state` changes, and holds `ggml_cuda_hiattn_lock` while a graph is computed.
5. When the host reads or writes cells, and when a cache buffer is freed (`ggml_cuda_hiattn_access`, `ggml_cuda_hiattn_freed`).

In llama.cpp, points 2 and 3 are calls from `llama_kv_cache` through `ggml_backend_reg_get_proc_address` (`ggml_backend_cuda_cache_layer`, `ggml_backend_cuda_cache_written`), and the others are in `ggml-cuda.cu`. The settings for each model are in `src/llama-hiattn.cpp`. Nothing else in HIA depends on the model: the same code runs on Qwen2.5 and Inkling-2, with relative position biases and sliding-window layers.

## Source files

All in `ggml/src/ggml-cuda`.

| File | Content |
|---|---|
| `hiattn.cu`, `hiattn-run.cuh` | Entry points, work between graphs, one token and one prompt piece |
| `hiattn/core.cuh`, `hiattn/shape.cuh` | Reading cells, building the index, choosing chunks and clusters |
| `hiattn/planes.cuh`, `hiattn/tiers.cuh` | Closed chunks in two planes, and their way between VRAM and RAM |
| `hiattn/limits.h` | Limits for VRAM, RAM and SSD |
| `hiattn/pool.cuh`, `hiattn-pages.cu` | `HIATTN_OFFLOAD`, and caches whose memory comes and goes in pages |
| `hiattn-rows.cu` | `HIATTN_OFFLOAD` for the sparse attention of Qwen4 |
| `hiattn/ladder.h`, `hiattn/ladder-sim.cpp` | Simulation of the steps above on recorded traces, not used for inference |
