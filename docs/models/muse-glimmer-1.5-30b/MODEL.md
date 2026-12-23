# Muse Glimmer 1.5 30B: model and implementation

The model as this extension implements it, its files, memory, drafting, images
and the correctness reference. Measurements are in
[BENCHMARKS.md](BENCHMARKS.md), [QUALITY.md](QUALITY.md) and
[EXPERIMENTS.md](EXPERIMENTS.md) (one `E<n>` section per experiment); open work
is in [BACKLOG.md](BACKLOG.md).

## Model

From the checkpoint's `config.json`, `qat_quantization_spec.json` and
`packed_quant_config.json`:

| Item | Value |
| --- | --- |
| Layers | 52: three of four attend to the last 2,048 positions and use rotary positions (theta 500,000), every fourth attends to everything and uses none |
| Width | hidden 6,656, FFN 19,968 (SwiGLU), vocab 202,048, context 1,048,576 |
| Attention | 32 query heads sharing 2 KV heads of 128; normed queries and keys, output gate |
| Drafter | DFlash2, a separate 5-layer model |
| Vision | 50-layer ViT, hidden 1,536, patch 14 |

Meta trained it with the rounding it ships with:

- **Weights** are 4-bit codes in groups of 256, with a binary16 scale and
  fractional offset per group.
- **Activations** entering a matrix are rounded to INT8 with one scale per
  token.
- **Keys and values** of the global layers are rounded to 4 bits in groups of
  32. The extension applies the rounding and stores the result as binary16.
  A nearly constant group, whose values differ by less than about 2.3e-4 of
  their size, can need an offset beyond binary16. Its scale then widens to the
  value times 2^-15.

## Model files

Both are directories of packed INT4 safetensors, read as they are:

| Directory | Revision | Size | Holds |
| --- | --- | ---: | --- |
| `Muse-Glimmer-1.5-30B-INT4` | `a40eef96` | 14.95 GiB | Text model, vision encoder, tokenizer, chat template |
| `Muse-Glimmer-1.5-30B-INT4-assistant` | `1966a87a` | 1.63 GiB | DFlash2 drafter, optional |

The full revisions are in the README's download commands.

Meta's GGUF is not supported, because its weights are not the INT4 files'. Its
Q4_K export keeps the INT4 codes and scales and re-encodes the offsets. Of 6,688
sampled target blocks, 635 keep the offset exactly. After rounding to bfloat16,
96.5% of sampled target weights and 77% of sampled drafter weights are equal.
The sampling is 16 groups per matrix and covers language weights only, so it
says nothing about replies or speed. It was made by the
[muse-legacy extension](https://github.com/mecattaf/muse-legacy-gufo-extension/blob/v0.5.0/docs/QAT.md#L31-L42).
This extension reads the INT4 files, as Meta trained them.

## Memory

| | Size |
| --- | --- |
| A session's keys and values | 3.8 GB at the default context of 262,144, 14 GB at 1,048,576 |
| Vision encoder | 3.7 to 4.0 GiB, from the first image on |

A sliding layer keeps its keys and values in a ring. The ring is longer than
the window by a pass and a checkpoint chunk, so going back a few tokens needs
nothing but evaluating them again.

## Implementation

| Part | Where |
| --- | --- |
| Reading and checking the model's files | `config`, `tensor_files`, `weights`, `draft_weights` |
| Text to tokens | `tokenizer`, `pretokenizer`, `unicode*` |
| Messages to a prompt; the model's output to reasoning, answers and tool calls | `chat_template`, `output_stream` |
| INT4 × INT8 products, up to 16 rows and for more | `hip/packed_gemv`, `hip/packed_gemm` |
| The other kernels of a layer | `hip/attention`, `hip/attend`, `hip/layers` |
| Running the layers on a stream; KV caches | `hip/executor` |
| DFlash2 drafter, draft width policy | `hip/draft_*`, `hip/drafter`, `draft_policy` |
| Sessions: prefill, decode, verify, draft | `engine` |
| Checkpoints for Gufo's prompt cache | `cache_adapter`, `hip/state_copy` |
| Requests, sampling, grammars, budgets | `runner` |
| Images | `vision/` |
| CPU references, in validation builds only | `reference`, `vision/reference` |

The files are read as released. In device memory, columns 0 to 255 of 128 weight
rows are stored together, then the next 256 columns of the same rows, so that a
block of a product reads one stream (`GroupRows`, E8).

Two executors share the weights, one for prefill passes of 2,048 rows and one
for up to 32 rows, 16 of a session, so other requests keep decoding between the layers of a long
prefill.

## Drafting

DFlash2 proposes 15 tokens at once. The target evaluates them in one forward,
which costs little more than one token does.

- **Input:** the anchor, which is the token that comes next, and 15 mask tokens.
  They attend to each other in both directions.
- **Context:** the target's residual after layers 1, 13, 25, 37 and 49, for
  every earlier position. `fc` fuses the five; each drafter layer turns the
  result into keys and values, kept in a ring like a sliding layer's.
  `Executor::FuseDraft` computes them in every forward, prefill included.
- **Convolutions:** before and after each sublayer, a row is mixed with the one
  before it. The weights are a fixed part plus one projected from the row.
- **Selector:** for each position, the 16 best tokens and a score for each pair
  of neighbors. `WalkLattice` picks a chain through them.

Query and key rows are in half-split rotary order in both the INT4 and the GGUF
drafter, unlike those of the target's GGUF, which are interleaved (E28).

It was trained with bfloat16 activations. They are rounded to INT8 so that it
can use the target's kernels, with `fc` split into one matrix per target layer
(E1).

A step is `DraftAndVerify` in `runner.cpp`:

1. Select the anchor from the session's logits, with the request's sampler.
2. Draft. Greedy requests take the best chain. Sampled ones draw from the
   drafter's distribution with the same random numbers the sampler will use for
   those positions, so both tend to pick the same token.
3. Choose how many drafts to verify, from how often drafts of that confidence
   were accepted before and what a forward of that many rows costs.
4. Evaluate them all. Keep each draft the sampler itself selects from the logits
   before it. At the first difference, put the random state back: the next step
   selects that token again as its anchor.

The output is therefore the undrafted one, greedy or seeded. A request whose
drafts do not pay for their time stops drafting for 8 to 64 steps. The costs in
`draft_policy.cpp` come from `muse_glimmer_draft_probe ... bench`; measure them
again when a kernel's speed changes.

## Vision

Images only: Gufo's chat messages carry no video. The encoder's weights are in
the model's directory, so there is no `--mmproj`. The first image uploads them.

**Preparation.** `vision/resize` picks the grid of at most 4,096 tokens, 28 × 28
pixels each, whose shape is closest to the image's, and stretches the image to
it with Pillow's Lanczos filter, bit for bit. Two grids are equally close
whenever two of the candidates, each side rounded up or down, are the same
distance from the image's shape. That is so for a square of 29 to 1,791 pixels
whose side is not a multiple of 28, and for other sizes too, such as 73 wide by
78 high. The larger grid is taken, as llama.cpp does; transformers takes
whichever a Python set yields first. `tests/fixtures/vision_smart_resize.txt`
has transformers' grid for 6,603 entries (6,046 different sizes). 656 of them
have two equally close grids, and on 578 of those `GridFor` differs from
transformers, always with the larger grid. On the other 5,947 it is equal.

**Prompt.** The chat template writes `<|patch|>` for an image. `vision/prompt`
replaces it by `<|image_start|>`, one `<|patch|>` per token and `<|image_end|>`.
Request text cannot spell a special token, so each one is an image. When a
prefill reaches an image, its encoded rows replace the tokens' embeddings. They
attend only to what is before them, like text, so a pass or a checkpoint may end
inside an image. The prompt cache tells images apart by a hash of their
position, size and resized pixels.

**Encoder.** 16 heads of 96, FFN 8,960, LayerNorm before each half, exact GELU:

- A patch is 14 × 14 pixels by 2 frames. An image repeats its only frame, so the
  two halves of the patch matrix are added once.
- The 32 × 32 position table is interpolated bilinearly and counts as zero
  outside. **Its axes are swapped**: patch (row, column) is looked up at
  (column, row) (E5).
- Rotary positions start at 1. The first 24 pairs of a head turn with the
  column, the other 24 with the row.
- Three of four layers attend within windows of 32 × 32 patches. Every fourth
  and the last attend to the whole image.
- 2 × 2 patches become one row of 6,144 values, where the four patches take
  turns. Two matrices with GELU after each and a projection bring it to the text
  model's 6,656, and an RMS norm without gain to the scale of its embeddings.

| Part | Stored as |
| --- | --- |
| `q_proj`, `k_proj`, `proj`, `fc1` | 4-bit codes with a scale and minimum per 32 weights |
| `v_proj`, `fc2` | INT8 with a scale per 32 weights |
| Patch and position embeddings, norms, biases, adapter, projection | bfloat16 |

Unlike the text model it was quantized after training, so its activations are
not rounded to INT8. All weights are expanded to binary16 at upload and
multiplied on the matrix cores with FP32 sums (E6). Each window is padded to
whole tiles of 64 patches, so that a tile of queries never spans two windows;
padding is never attended to.

## Correctness reference

`reference.cpp` evaluates the text model and the drafter, and
`vision/reference.cpp` the vision encoder, on the CPU in FP32 from the same
files. The text reference applies the trained rounding, which is the model Meta
released; it can be turned off. Gates for a kernel change:

- With up to 16 rows of a session, a row's logits do not depend on the batch, on
  its width or on what unused memory holds, to the last bit
  (`muse_glimmer_draft_probe ... exact`). Drafting relies on it.
- Greedy and seeded replies are identical with and without drafting
  (`tools/check_serving.py ... drafting`).
- Mean KL and perplexity against transformers no worse than in
  [QUALITY.md](QUALITY.md) (`tools/compare_text.py`). With the trained rounding, a KL
  of 0.02 to 0.08 depending on the text is noise: judge it against transformers'
  distance from itself (`--nudged`, E7).
- The vision reference agrees with transformers, and the GPU encoder is closer
  to it than bfloat16 is (`tools/compare_vision.py`).
