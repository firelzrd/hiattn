# Results in detail

All values are measured. The paper has the full tables and conditions.

## The speed chart of the README

All values are measured. Full attention is the fastest variant that fits: for llama.cpp on the RTX 3090 an f16 cache. Both sides use the same GPUs. QEngine is without speculative decoding; vLLM and Gufo use it, so the time per step is given.

## Memory

The VRAM chart of the README is in units of 1,000 MiB. Moving cells does not make them vanish: Inkling-2-Mini at 1.04M tokens in QEngine, which does not fit without it, keeps 4.8 GB of KV per GPU in VRAM and 12.4 GB in RAM. In vLLM, up to a chosen size of the KV cache can be in RAM, and copies of the chunks opened lately stay in VRAM. In Gufo everything stays in VRAM. The index takes some more: in vLLM about 0.6 GB per GPU for a conversation of a million tokens.

## Results in llama.cpp

Measured on an RTX 3090, generation in tokens/s. HIA uses a q8_0 cache. One GPU unless noted; where full attention does not fit on one, it ran on two.

| Model, context | Full attention, q8_0 | Full attention, f16 | HIA |
|---|---|---|---|
| Qwen2.5-7B-Instruct-1M, 262k | 13.4 | 42.9 | 73.0 |
| Qwen2.5-7B-Instruct-1M, 512k | 7.2 (2 GPUs) | 25.4 (2 GPUs) | 70.2 (2 GPUs), 66.0 |
| Qwen2.5-7B-Instruct-1M, 993k | 3.6 (2 GPUs) | does not fit | 47.0 (no code found, with or without HIA) |
| Qwen2.5-14B-Instruct-1M, 256k | 7.0 (2 GPUs) | does not fit | 28.7 |
| Inkling-2-Mini, 262k | 37.1 | 28.2 (2 GPUs) | 70.1 |
| Inkling-2-Mini, 1,038k | does not fit (2 GPUs) | does not fit | 50.5 |
| Nanbeige4.3-3B, 131k | 10.7 | 24.9 (2 GPUs) | 46.1 |
| Qwen4-35B-A3B, 1,038k (2 GPUs) | 57.9 (without HIA) | | 90.2 (memory part only) |

Qwen4 has a sparse attention of its own, so only the memory part of HIA is used: the cells it reads do not change and the output is identical, on two GPUs in both runs. At 256k tokens, retrieval of 120 to 160 hidden codes and the loss on book text stay nearly the same as with full attention. In llama.cpp, below the length where HIA gets faster, full attention is used and the output is exactly as without HIA.

On an AMD GPU (Radeon 8060S, the integrated GPU of Strix Halo), Qwen2.5-7B-Instruct-1M at 131k generates 27.3 tokens/s with HIA and 14.8 with full attention, both with a q8_0 cache. It reads a prompt of 131k tokens in 221 s in place of 366. See [AMD GPUs](https://github.com/firelzrd/hiattn/blob/hia-llama/docs/hiattn.md#amd-gpus) for what is tested and what is missing there.

## HIA in QEngine

QEngine is a fast engine for RTX 3090-class GPUs. HIA is built into it for Inkling-2-Mini (switch on with `INK_HIA=1`; see [docs/models/inkling-2-mini.md](https://github.com/firelzrd/hiattn/blob/hia-qengine/docs/models/inkling-2-mini.md) there). There it works with tensor parallelism over two GPUs, speculative decoding and several conversations at once. Measured on two RTX 3090s, one conversation, decode in tokens/s with speculative decoding (two runs each, the paper's table):

| Context | QEngine | QEngine with HIA | Prompt time |
|---|---|---|---|
| 250k | 137.7 / 136.7 | 241.5 / 226.4 | 38-40 s -> 29.5 s |
| 520k | 105.0 / 105.0 | 295.6 / 287.8 | 123.6 s -> 65.0 s |
| 1.04M | does not fit | 198.9 (KV partly in RAM, an earlier build) | 148-153 s |

Hidden codes 40/40 at both lengths with and without HIA. Four conversations of about 125k decode 316 instead of 220 tokens/s in total.

## HIA in vLLM and Gufo

Muse-Glimmer-1.5-30B with speculative decoding, measured. The time per step is shown because tokens/s also change with how many drafted tokens are accepted.

| Engine, GPU | Context | Step, full attention | Step, HIA | Prompt, full attention | Prompt, HIA |
|---|---|---|---|---|---|
| vLLM, two RTX 3090s | 500k | 44.4 ms | 25.9 ms | 1,291 tokens/s | 2,387 tokens/s |
| vLLM, two RTX 3090s | 1,039k | 67.8 ms | 27.1 ms | 800 tokens/s | 2,218 tokens/s |
| vLLM, two RTX 3090s, 8-bit weights | 523k | 52.8 ms | 34.4 ms | 1,050 tokens/s* | 2,260 tokens/s* |
| vLLM, two RTX 3090s, 8-bit weights | 1,039k | 75.7 ms | 40.7 ms | 859 tokens/s | 2,099 tokens/s |
| Gufo, Radeon 8060S | 241k | 108.7 ms | 85.3 ms | 372 tokens/s | 559 tokens/s |

\* The section from 262k to 524k. With 8-bit weights HIA had 3 GiB of the KV cache per GPU in RAM and read 8,192 tokens at a time; full attention had all of it in VRAM and read 4,096 at a time, or 1M tokens would not have fit.

At about 100k tokens there is little difference in vLLM. Full attention in vLLM is not the stock one here: its int8 kernel was rewritten first, so that the comparison is with a fast baseline. Hidden codes: 58 of 60 with full attention and 60 of 60 with HIA at 1,039k in vLLM, 60 of 60 for both at 241k in Gufo.
