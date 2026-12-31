# HIA (Hierarchical Indexed Attention) for llama.cpp

[Paper (English, PDF)](https://github.com/firelzrd/hiattn/releases/latest/download/hia_en.pdf) | [Paper (Japanese, PDF)](https://github.com/firelzrd/hiattn/releases/latest/download/hia_ja.pdf) | [Models (Hugging Face)](https://huggingface.co/collections/firelzrd/hia-hierarchical-indexed-attention-6b274da0021e7a0c44bd673e) | [Documentation](docs/hiattn.md) | [Other engines and all results](https://github.com/firelzrd/hiattn)

This is [llama.cpp](https://github.com/ggml-org/llama.cpp) with HIA added to its CUDA backend, which is also its HIP backend for AMD GPUs. HIA makes long contexts faster with no training and no conversion of the model: it reads exactly only the cells of the KV cache that matter for the token and lets summaries stand in for the rest. On NVIDIA GPUs it can also move older cells to RAM, so a context of a million tokens fits on one 24 GB GPU.

It works for models with full-attention layers, 128 dimensions per head and 3 to 8 query heads per key head, without code per model, and is on by default for all of them: replies in long contexts are then close to those of full attention, not identical. `HIATTN=0` turns it off. Everything else is llama.cpp as it was; its README is [README-llama.cpp.md](README-llama.cpp.md). The versions for QEngine, vLLM and Gufo are on [other branches](https://github.com/firelzrd/hiattn).

## Quick start

```sh
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --target llama-server llama-hiattn-eval
```

For AMD GPUs (ROCm), with the architecture of the GPU as `rocminfo` prints it:

```sh
HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" \
  cmake -B build -DGGML_HIP=ON -DGPU_TARGETS=gfx1151 -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --target llama-server llama-hiattn-eval
```

Then, for example with Qwen2.5-7B-Instruct-1M:

```sh
build/bin/llama-server -m Qwen2.5-7B-Instruct-1M-IQ4_NL.gguf -c 262144 -fa on -ctk q8_0 -ctv q8_0 -np 1
```

HIA is on without any setting. The log says so in one line, or says which requirement is not met. The settings are chosen from the model:

| Model | Settings chosen |
|---|---|
| Qwen2.5-7B-Instruct-1M, Qwen2.5-14B-Instruct-1M | `HIATTN=1 HIATTN_PP=1 HIATTN_REST=2 HIATTN_READ_GROUPS=6144,1216,512,512 HIATTN_ALIKE=6 HIATTN_SUBS=32` |
| Nanbeige4.3-3B | `HIATTN=1 HIATTN_PP=1 HIATTN_REST=2 HIATTN_READ=256 HIATTN_ALIKE=6 HIATTN_SUBS=32` |
| Inkling-2-Mini | `HIATTN=1 HIATTN_PP=1 HIATTN_REST=2 HIATTN_READ=1216` |
| Qwen4 (sparse attention of its own) | `HIATTN_OFFLOAD=1 HIATTN_POOL=1024`, without `HIATTN` |
| Every other model that meets the [requirements](docs/hiattn.md#requirements) | `HIATTN=1 HIATTN_PP=1 HIATTN_REST=2 HIATTN_READ_GROUPS=6144,2432,2432,2432 HIATTN_PP_READ=4096 HIATTN_ALIKE=6 HIATTN_SUBS=32` |

- An environment variable that you set wins over the chosen one, and `HIATTN=0` gives exactly the output of llama.cpp without HIA.
- The last row has not been tested with your model. It reads more than any tested model needs, to be careful.
- `-np 1`: in llama.cpp HIA needs one text in the cache, so `llama-server` here has 1 slot by default where HIA can be used, and requests that come at the same time wait. With several slots (`-np 4`) it is not used (the versions for QEngine, vLLM and Gufo serve several).
- `HIATTN_PLANES=1` moves older cells to RAM when VRAM runs short. Without it the whole cache has to fit in VRAM. Not on AMD GPUs, where the cache always stays in VRAM.
- All options, the requirements and the limits are in [docs/hiattn.md](docs/hiattn.md).

## Results

Generation in tokens/s, measured on an RTX 3090. HIA uses a q8_0 cache. One GPU unless noted; where full attention does not fit on one, it ran on two.

| Model, context | Full attention, q8_0 | Full attention, f16 | HIA |
|---|---|---|---|
| Qwen2.5-7B-Instruct-1M, 262k | 13.4 | 42.9 | 73.0 |
| Qwen2.5-7B-Instruct-1M, 512k | 7.2 (2 GPUs) | 25.4 (2 GPUs) | 70.2 (2 GPUs), 66.0 |
| Qwen2.5-7B-Instruct-1M, 993k | 3.6 (2 GPUs) | does not fit | 47.0 |
| Qwen2.5-14B-Instruct-1M, 256k | 7.0 (2 GPUs) | does not fit | 28.7 |
| Inkling-2-Mini, 262k | 37.1 | 28.2 (2 GPUs) | 70.1 |
| Inkling-2-Mini, 1,038k | does not fit (2 GPUs) | does not fit | 50.5 |
| Nanbeige4.3-3B, 131k | 10.7 | 24.9 (2 GPUs) | 46.1 |
| Qwen4-35B-A3B, 1,038k (2 GPUs) | 57.9 (without HIA) | | 90.2 (memory part only) |

Qwen4 has a sparse attention of its own, so only the memory part of HIA is used: the cells it reads do not change and the output is identical, on two GPUs in both runs. At 256k tokens, retrieval of 120 to 160 hidden codes and the loss on book text stay nearly the same as with full attention. Below the length where HIA gets faster, full attention is used and the output is exactly as without HIA.

On an AMD GPU (Radeon 8060S, the integrated GPU of Strix Halo), Qwen2.5-7B-Instruct-1M at 131k generates 27.3 tokens/s with HIA and 14.8 with full attention, both with a q8_0 cache. It reads a prompt of 131k tokens in 221 s in place of 366. See [AMD GPUs](docs/hiattn.md#amd-gpus) for what is tested and what is missing there.

More numbers, with quality and memory: [docs/results.md](https://github.com/firelzrd/hiattn/blob/hia/docs/results.md).

## License

MIT, as llama.cpp.
