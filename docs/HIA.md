# HIA in vLLM for Muse Glimmer 1.5

HIA (Hierarchical Indexed Attention) makes long contexts faster without training or converting the model. It works on the 13
of the 52 layers that attend to the whole text; the others see a window of 2,048 tokens and stay as they are. The method, the
paper and the versions for other engines: [github.com/firelzrd/hiattn](https://github.com/firelzrd/hiattn).

## Use

```sh
HIA=1 ./scripts/start.sh                                                # contexts up to 262,144 tokens
HIA=1 HIA_SLOTS=1 MAXLEN=1048576 MAX_SEQS=4 UTIL=0.80 ./scripts/start.sh   # up to 1,048,576
```

It needs the `fast` tier (int8 KV cache, `TRITON_ATTN`), the pinned vLLM image and two GPUs as in the README. The first
start builds the kernels with the `nvcc` of the image (`scripts/build_hia.sh`), for RTX 30 and newer.

| Variable | Default | Meaning |
|---|---|---|
| `HIA` | `0` | `1`: on. `full`: only the rewritten attention kernels, reading everything; HIA is compared with this |
| `HIA_SLOTS` | `4` | requests that can use HIA while generating at the same time; further ones use full attention |
| `VLLM_HIA_TG` | `61440,768,4096,8` | generation: tokens from which it is used, chunks opened, clusters read, steps between two choices |
| `VLLM_HIA_PP_MIN` | `24576` | tokens from which prompts use it; `0`: never |
| `VLLM_HIA_PP_READ` | `384,1024` | prompts: chunks opened, clusters read, for every piece of 128 tokens |
| `IMAGES` | `4` | images per request; `0` does not load the vision tower and leaves 2 GiB more for the KV cache |
| `UTIL` | `0.90` with HIA | HIA takes memory that vLLM does not plan for: leave room |

### Q8 weights

The same server runs the Q8_0 weights of a GGUF file, whose answers were better than those of INT4 in our coding tests. The
codes and scales are copied, not quantized again; the drafter stays INT4.

```sh
python3 convert_q8.py muse-glimmer-1.5-30b-Q8_0.gguf models/INT4_DIR models/Q8_DIR      # needs the converted INT4 checkpoint
MODEL_DIR=models/Q8_DIR IMAGES=0 HIA=1 ./scripts/start.sh
```

The weights take about 5 GiB more per GPU than INT4, so that long contexts need `IMAGES=0`.

## How it works

- The older cells of the KV cache form chunks of 64. Each chunk has 16 means of alike keys, kept as int8 with a scale, and
  one mean key and value.
- Every 8 steps each layer ranks the chunks by the queries of the step before, opens the best 768, and chooses the 4,096
  clusters of 8 cells that weigh most. They are copied, together with the means of all chunks, into a table of the request.
- The kernels in the captured CUDA graph read that table and the cells after the last whole block of 448. A mean stands for
  the cells of its chunk that are not read, in the same softmax.
- Prompts choose for every piece of 128 tokens. The rows read are gathered for FlashAttention.

## Results

Two RTX 3090s with NVLink, speculative decoding, one run each. "Full" is `HIA=full`: the stock int8 kernel is much slower for
verify steps (84.7 ms at about 100k tokens; the rewritten one 27 to 29 ms), so it would not be a fair baseline.

| Tokens | Step, full | Step, HIA | Prompt, full | Prompt, HIA |
|---|---|---|---|---|
| 100k (prompt: 120k) | 27.1 ms | 26.3 ms | 2,261 tokens/s | 2,601 tokens/s |
| 250k (prompt: 213k) | 34.4 ms | 25.7 ms | 1,910 tokens/s | 2,543 tokens/s |
| 500k | 44.4 ms | 25.9 ms | 1,291 tokens/s | 2,387 tokens/s |
| 1,039k | 67.8 ms | 27.1 ms | 800 tokens/s | 2,218 tokens/s |

- Hidden codes: 60 of 60 at 250k and 500k in both. At 1,039k 58 with full attention, 60 with HIA; one run, not a sign that HIA is better.
- Four requests about different texts of 108k tokens: 298 -> 321 tokens/s in total for lists of codes, 138 -> 159 for prose,
  all 80 codes right (mean of two runs).
- The first question after a prompt is slower (35 to 38 ms per step at 1M) because the summaries are made then.
- These numbers are from before the summaries became int8. After that change the component tests gave the same errors.
- Memory of the summaries at 1,039k tokens: 569 MiB per request and GPU. The tables take about 10 MB per slot and layer at 262,144 tokens.

## Limits

- Only for this model and recipe: 16 query heads per KV head on each GPU, 128 dimensions per head, int8 per token and head.
- A step that also reads a prompt uses full attention for generation. Prompts use HIA when a step reads only one.
- The output is an approximation, and depends on when a choice was made: the same request can give another text.
- The settings were chosen on this model. HIA starts at fixed lengths, which are not measured at the start.

## Tests

`bench/hia/`: `many.py` (requests at once), `stress.py` (random starts, different texts; finds mix-ups) and `long.py` (up to
1M). They ask for codes hidden in a long text of your own, for example a few books joined. They switch the settings of the
running server through files:

```sh
mkdir -p ctl; echo "0 1 1 1" > ctl/tokens; echo "24576 384 1024" > ctl/prompts
HIA=1 HIA_CTL=ctl ./scripts/start.sh
python3 bench/hia/many.py 8021 book.txt ctl/tokens 109000 "0,1,1,1;61440,768,4096,8" 4 apart
python3 bench/hia/stress.py 8021 book.txt ctl/tokens "61440,768,4096,8" 66000 8 5
```
