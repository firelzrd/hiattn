# hiattn: HIA (Hierarchical Indexed Attention)

[Paper (English, PDF)](https://github.com/firelzrd/hiattn/releases/latest/download/hia_en.pdf) | [Paper (Japanese, PDF)](https://github.com/firelzrd/hiattn/releases/latest/download/hia_ja.pdf) | [Models (Hugging Face)](https://huggingface.co/collections/firelzrd/hia-hierarchical-indexed-attention-6b274da0021e7a0c44bd673e) | [All results](docs/results.md) | [What each edition has](docs/features.md)

HIA makes long contexts faster in LLM inference engines, on NVIDIA and AMD GPUs, with no training and no conversion of the model. Full attention reads every cell of the KV cache for every token. HIA keeps an index of the older cells, reads exactly only the cells that matter for the token, and lets summaries stand in for the rest, in the same softmax. In llama.cpp, QEngine and vLLM, older cells can also be in RAM when VRAM runs short.

HIA is a method, not one program. This repository holds an implementation for each of four engines, one per branch. This branch is only the entrance and has no code:

| Branch | Engine | GPUs | Models | Several conversations at once |
|---|---|---|---|---|
| [`hia-llama`](https://github.com/firelzrd/hiattn/tree/hia-llama) | [llama.cpp](https://github.com/ggml-org/llama.cpp) | NVIDIA (CUDA), AMD (HIP, tested on a Radeon 8060S) | models with full-attention layers, 128 dimensions per head and 3 to 8 query heads per key head; no per-model code | no: full attention is used |
| [`hia-qengine`](https://github.com/firelzrd/hiattn/tree/hia-qengine) | [QEngine](https://github.com/bpx03/QEngine) | NVIDIA, tested on two RTX 3090s | Inkling-2-Mini | yes |
| [`hia-vllm`](https://github.com/firelzrd/hiattn/tree/hia-vllm) | [vLLM](https://github.com/vllm-project/vllm), through the recipe [Muse-Glimmer-1.5-30B-vLLM-2x-RTX3090](https://github.com/tonyd2wild/Muse-Glimmer-1.5-30B-vLLM-2x-RTX3090) | NVIDIA, tested on two RTX 3090s | Muse-Glimmer-1.5-30B with 4-, 6- or 8-bit weights | yes, four by default |
| [`hia-gufo`](https://github.com/firelzrd/hiattn/tree/hia-gufo) | [Gufo](https://github.com/gufo-org/gufo), through its [Muse Glimmer extension](https://github.com/franzmoca/muse-glimmer-gufo-extension) | AMD, tested on a Radeon 8060S | Muse-Glimmer-1.5-30B | yes |

HIA is on by default in all of them, from the length where it is faster than full attention. The table shows how to turn it off.

**For everyday use**, four more branches add what makes a server practical, with everything on by default:

| Branch | Built on | Adds |
|---|---|---|
| [`hia-llama-plus`](https://github.com/firelzrd/hiattn/tree/hia-llama-plus) | `hia-llama` | models larger than VRAM: the experts of MoE models stay in RAM and those in use in VRAM ([MoE Jukebox](https://github.com/firelzrd/moe-jukebox)), or are swapped between the two if they do not fit in RAM either; older KV cells move out of VRAM when it runs short; copies over the links of all GPUs ([bunsui](https://github.com/firelzrd/bunsui)) |
| [`hia-qengine-plus`](https://github.com/firelzrd/hiattn/tree/hia-qengine-plus) | `hia-qengine` | on one GPU, for Agnes-3.1-Flash and Qwen4-35B-A3B: the CPU computes part of the experts that do not fit in VRAM (MoE Jukebox). Agnes-3.1-Flash on an RTX 3090 with 16 GB free writes one reply at 106 to 131 tokens per second instead of 69 to 80. Nothing changes for Inkling-2-Mini |
| [`hia-vllm-plus`](https://github.com/firelzrd/hiattn/tree/hia-vllm-plus) | `hia-vllm` | trees of drafts, which make generation 17 to 33% faster; copies over the links of both GPUs (bunsui); 8-bit weights by default |
| [`hia-gufo-plus`](https://github.com/firelzrd/hiattn/tree/hia-gufo-plus) | `hia-gufo` | trees of drafts, which make one request 16 to 32% faster and are worth less with several at once. |

`hia-vllm` itself keeps older KV cells in RAM, saves the KV cache of a prompt to files by name, and lowers the precision of old text step by step when VRAM and RAM are full, before it drops a conversation. Another reply or a changed message mostly does not read the whole text again.

On integrated GPUs the KV cache of `hia-gufo` takes memory as texts grow, and keeps only summaries of the least read parts when no more is free.

`hia-qengine-plus` and `hia-qengine` also run Agnes-3.1-Flash ([guide](https://github.com/firelzrd/hiattn/blob/hia-qengine-plus/docs/models/agnes-3.1-flash.md), [converted weights](https://huggingface.co/firelzrd/Agnes-3.1-Flash-QEngine)). The model has sparse attention of its own, so HIA's index is not used with it. On one GPU without enough VRAM, MoE Jukebox in `hia-qengine-plus` helps; on two RTX 3090s everything fits:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/hia-charts/agnes-dark.png">
  <img alt="Agnes-3.1-Flash on two RTX 3090s with hia-qengine-plus, tokens per second: reading a prompt of 114k tokens 13,000, generating JSON 532, Rust code 491 to 532, English prose 279 to 354." src="docs/hia-charts/agnes-light.png">
</picture>

No edition has all of the design yet. [What each edition has](docs/features.md) compares them part by part.

## Results at a glance

How many times as fast as full attention, on a long context. The rows differ in model, length and hardware, so compare each with its own full attention, not the engines with each other.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/hia-charts/speed-dark.png">
  <img alt="Speed of HIA against full attention. Generation: llama.cpp on an RTX 3090 2.8x, on a Radeon 8060S 1.8x, QEngine 2.5x, vLLM 2.5x, Gufo 1.3x. Reading the prompt: 2.4x, 1.7x, 1.9x, 2.8x, 1.5x." src="docs/hia-charts/speed-light.png">
</picture>

All values are measured. Full attention is the fastest variant that fits. The conditions and all numbers are in [docs/results.md](docs/results.md).

The gain grows with the context, because HIA slows down much less than full attention:

![Generation speed from 100k to a million tokens in llama.cpp, QEngine and vLLM: HIA slows down much less than full attention, which at a million tokens is 2.5 to 13 times slower or does not fit](docs/hia-charts/length.png)

In the llama.cpp panels full attention has an 8-bit cache, because a 16-bit one does not fit at a million tokens. Where it fits, full attention on Qwen2.5-7B is faster with it: see the table in [docs/results.md](docs/results.md).

In llama.cpp (CUDA), QEngine and vLLM, HIA can also keep older cells of the KV cache in RAM. With it, vLLM runs the 8-bit weights of Muse-Glimmer-1.5-30B at a million tokens at 40.7 ms per step, against 75.7 ms with full attention. For llama.cpp and QEngine:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/hia-charts/vram-dark.png">
  <img alt="Peak VRAM per GPU with the whole KV cache in VRAM and with older cells in RAM: Qwen4 in llama.cpp 18.2 and 12.4 GB, Qwen2.5-7B in llama.cpp 13.6 and 8.0 GB, Inkling-2-Mini in QEngine 23.3 and 19.7 GB." src="docs/hia-charts/vram-light.png">
</picture>

## Does it change the answers?

HIA is an approximation, so replies can differ from those with full attention. In our tests the quality stayed nearly the same:

| Hidden codes found | Context | Full attention | HIA |
|---|---|---|---|
| Qwen2.5-7B, llama.cpp | 256k | 120/120 | 119/120 |
| Qwen2.5-14B, llama.cpp | 256k | 118/120 | 118/120 |
| Inkling-2-Mini, llama.cpp | 256k | 160/160 | 160/160 |
| Inkling-2-Mini, QEngine | 520k | 40/40 | 40/40 |
| Muse-Glimmer-1.5-30B, vLLM, INT4 | 1,039k | 58/60 | 60/60 |
| Muse-Glimmer-1.5-30B, vLLM, 8-bit | 1,039k | 58/60 | 60/60 |
| Muse-Glimmer-1.5-30B, Gufo | 241k | 60/60 | 60/60 |

- HIA does not extend what a model can do: at about 1M tokens Qwen2.5-7B finds no code in llama.cpp, with or without HIA (0/40).
- Short contexts are left to full attention. All four engines measure at startup from which length HIA is faster.
- Broad benchmarks such as RULER have not been run.

## Quick start

Get the branch of your engine, for example llama.cpp:

```sh
git clone --single-branch -b hia-llama https://github.com/firelzrd/hiattn
```

Then build and start it as its guide says:

| Engine | Branch | Turn off with | Guide |
|---|---|---|---|
| llama.cpp | `hia-llama` | `HIATTN=0` | [README.md](https://github.com/firelzrd/hiattn/blob/hia-llama/README.md), [docs/hiattn.md](https://github.com/firelzrd/hiattn/blob/hia-llama/docs/hiattn.md) |
| QEngine | `hia-qengine` | `INK_HIA=0` | [docs/models/inkling-2-mini.md](https://github.com/firelzrd/hiattn/blob/hia-qengine/docs/models/inkling-2-mini.md) |
| vLLM | `hia-vllm` | `HIA=0` | [docs/HIA.md](https://github.com/firelzrd/hiattn/blob/hia-vllm/docs/HIA.md) |
| Gufo | `hia-gufo` | `MUSE_GLIMMER_HIA=0 MUSE_GLIMMER_HIA_PROMPT=0` | [docs/HIA.md](https://github.com/firelzrd/hiattn/blob/hia-gufo/docs/HIA.md) |

The llama.cpp version was on this branch, `hia`, until December 2026. If you have a clone of it: `git fetch origin && git switch hia-llama`.

## License

Each branch has the license of its engine: MIT for llama.cpp, QEngine and the Gufo extension, Apache 2.0 for vLLM.
