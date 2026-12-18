# hiattn: HIA (Hierarchical Indexed Attention) for llama.cpp and QEngine

[Paper (English, PDF)](https://github.com/firelzrd/hiattn/releases/latest/download/hia_en.pdf) | [Paper (Japanese, PDF)](https://github.com/firelzrd/hiattn/releases/latest/download/hia_ja.pdf) | [Models (Hugging Face)](https://huggingface.co/collections/firelzrd/hia-hierarchical-indexed-attention-6b274da0021e7a0c44bd673e) | [Documentation](docs/hiattn.md)

HIA makes long-context generation faster on CUDA GPUs, with no training and no conversion of the model. Full attention reads every cell of the KV cache for every token. HIA keeps an index of the older cells, reads exactly only the cells that matter for the token, and lets summaries stand in for the rest, in the same softmax. When VRAM runs short, it moves older cells to RAM step by step, so a context of a million tokens fits on one 24 GB GPU.

This repository holds two implementations of HIA, one per branch:

| Branch | Engine | Models |
|---|---|---|
| `hia` (this one) | [llama.cpp](https://github.com/ggml-org/llama.cpp) with HIA added to its CUDA backend. Everything else is llama.cpp as it was; its README is [README-llama.cpp.md](README-llama.cpp.md). | models with full-attention layers, no per-model code |
| [`hia-qengine`](https://github.com/firelzrd/hiattn/tree/hia-qengine) | [QEngine](https://github.com/bpx03/QEngine) with HIA added to its Inkling-2-Mini engine: two GPUs, speculative decoding, several conversations ([below](#hia-in-qengine)) | Inkling-2-Mini |

## Results

Measured on an RTX 3090, generation in tokens/s. HIA runs on one GPU with a q8_0 cache; full attention on one or two GPUs, whichever is faster.

| Model, context | Full attention, q8_0 | Full attention, f16 | HIA |
|---|---|---|---|
| Qwen2.5-7B-Instruct-1M, 262k | 13.4 | 42.9 | 73.0 |
| Qwen2.5-7B-Instruct-1M, 512k | 7.2 | 25.4 | 66.0 |
| Qwen2.5-7B-Instruct-1M, 993k | 3.6 (2 GPUs) | does not fit | 47.0 |
| Qwen2.5-14B-Instruct-1M, 256k | 7.0 (2 GPUs) | does not fit | 28.7 |
| Inkling-2-Mini, 262k | 37.1 | 28.2 | 70.1 |
| Inkling-2-Mini, 1,038k | does not fit (2 GPUs) | does not fit | 50.5 |
| Nanbeige4.3-3B, 131k | 12.7 (2 GPUs) | 24.9 (2 GPUs) | 46.1 |
| Qwen4-35B-A3B, 1,038k (2 GPUs) | 57.9 (without HIA) | | 90.2 (memory part only) |

Qwen4 has a sparse attention of its own, so only the memory part of HIA is used: the cells it reads do not change and the output is identical, on two GPUs in both runs. At 256k tokens, retrieval of 120 to 160 hidden codes and the loss on book text stay nearly the same as with full attention. Below the length where HIA gets faster, full attention is used and the output is exactly as without HIA.

## HIA in QEngine

HIA is also built into [QEngine](https://github.com/bpx03/QEngine), a fast engine for RTX 3090-class GPUs, for Inkling-2-Mini: branch [`hia-qengine`](https://github.com/firelzrd/hiattn/tree/hia-qengine) of this repository (switch on with `INK_HIA=1`; see [docs/models/inkling-2-mini.md](https://github.com/firelzrd/hiattn/blob/hia-qengine/docs/models/inkling-2-mini.md) there). There it works with tensor parallelism over two GPUs, speculative decoding and several conversations at once. Measured on two RTX 3090s, one conversation, decode in tokens/s with speculative decoding (two runs each, the paper's table):

| Context | QEngine | QEngine with HIA | Prompt time |
|---|---|---|---|
| 250k | 137.7 / 136.7 | 241.5 / 226.4 | 38-40 s -> 29.5 s |
| 520k | 105.0 / 105.0 | 295.6 / 287.8 | 123.6 s -> 65.0 s |
| 1.04M | does not fit | 198.9 (K/V partly in RAM) | |

Hidden codes 40/40 at both lengths with and without HIA. Four conversations of about 125k decode 316 instead of 220 tokens/s in total.

## Build

```sh
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --target llama-server llama-hiattn-eval
```

## Use

HIA is off unless switched on. Settings are environment variables. The ones measured above:

| Model | Settings |
|---|---|
| Qwen2.5-7B-Instruct-1M, Qwen2.5-14B-Instruct-1M | `HIATTN=1 HIATTN_PP=1 HIATTN_REST=2 HIATTN_READ_GROUPS=6144,1216,512,512 HIATTN_ALIKE=6 HIATTN_SUBS=32` |
| Nanbeige4.3-3B | `HIATTN=1 HIATTN_PP=1 HIATTN_REST=2 HIATTN_READ=256 HIATTN_ALIKE=6 HIATTN_SUBS=32` |
| Inkling-2-Mini | `HIATTN=1 HIATTN_PP=1 HIATTN_REST=2 HIATTN_READ=1216` |
| Qwen4 (sparse attention of its own) | `HIATTN_OFFLOAD=1 HIATTN_POOL=1024`, without `HIATTN` |

For example on Qwen2.5-7B-Instruct-1M:

```sh
HIATTN=1 HIATTN_PP=1 HIATTN_REST=2 HIATTN_PLANES=1 \
HIATTN_READ_GROUPS=6144,1216,512,512 HIATTN_ALIKE=6 HIATTN_SUBS=32 \
  build/bin/llama-server -m Qwen2.5-7B-Instruct-1M-IQ4_NL.gguf -c 262144 -fa on -ctk q8_0 -ctv q8_0 -np 1
```

- `-np 1`: in llama.cpp HIA needs one text in the cache. With several server slots it is not used (the QEngine version serves several).
- `HIATTN_PLANES=1` moves older cells to RAM when VRAM runs short. Without it the whole cache has to fit in VRAM.
- The settings for other models, all options, the requirements and the limits are in [docs/hiattn.md](docs/hiattn.md).

## License

MIT, as llama.cpp.
