# Muse Glimmer 1.5 30B experiments

One section per experiment, kept or not. Measurements are on Strix Halo
`gfx1151` with Meta's INT4 safetensors, December 19, 2026, unless noted.

| # | Experiment | Result | Status |
| --- | --- | --- | --- |
| E1 | Drafter with INT8 instead of bfloat16 activations | accepted tokens unchanged: 6.10 → 6.12 code, 1.25 → 1.25 prose | retained |
| E2 | Drafter's accepted length on documentation and on the model's own replies | 0.59 against 6.1 tokens: the text, not a bug | analysis |
| E3 | Pauses beside a long prompt | hidden tokens at 290 ms each, not a stall | analysis |
| E4 | Excluded keys kept out of the attention sums | drafted and plain replies identical, from 5 of 10 | retained |
| E5 | Image positions looked up with swapped axes | against transformers 5.3e-1 → 7.4e-5 | retained |
| E6 | Binary16 vision encoder | 3.2e-2 from FP32, where bfloat16 is 1.8e-1 | retained |
| E7 | Text model against transformers on 8,192-token texts | as close as transformers is to itself; the trained rounding costs 0.027 nats on code | analysis |
| E8 | Matrix cores and a grouped weight layout for 1 to 16 rows | 16 rows 139 → 70 ms, a draft 27.3 → 19.9 ms | retained |
| E9 | The drafter's bfloat16 product on the matrix cores | 770 → 120 µs a launch, about 7 ms of a draft | retained |
| E10 | Prefill product in 32-column stages with one barrier each | products of 2,048 tokens 2,493 → 2,292 ms | retained |
| E11 | Vision: GELU and residual inside the product, grouped weights, head placement by slot | encode 17 to 22% faster | retained |
| E12 | Drafter attention split over four waves; new draft costs | draft 11.4 ms; code 52.9 → 87.3 tok/s served | retained |
| E13 | SwiGLU keeping its values; registers of the vision attention | no gain; slower | rejected |
| E14 | Key segments that follow the position instead of `--context` | 16 rows at 262,000 tokens 130.6 → 108.6 ms; 3% at short depths with a context of 1,048,576 | retained |
| E15 | Prefill product: bank-free activation staging, aliased epilogue LDS and unrolled group loop | prefill 2,048 tokens 2,719 → 2,694 ms (-0.9%); LDS 24.6 → 19.5 KB | retained |
| E16 | Prefill attention sharing K/V tiles across 8 query rows in double-buffered LDS | `WholeKernel` at depth 32,768: 610.6 → 527.0 ms (-13.7%); VGPR 248 → 192 | retained |
| E17 | Multi-row decode attention sharing K/V tiles across up to 8 rows in LDS | depth 32,768: 8-row partials 4.12 → 3.18 ms (-22.8%), 16-row 6.19 → 4.98 ms (-19.5%); bit-exact | retained |
| E18 | Packed INT4 storage of global layers' KV cache (32-dim groups, 20 B vs 64 B) | global 1-row attention at 32,768: 2.10 → 1.27 ms (-39.5%); 8-row 71.6 → 71.4 ms; KV memory 3.8 → 1.34 GB at 262k; bit-exact | retained |
| E19 | Copy verified logits into `session.logits` once per step instead of per accepted token | removes up to 15 × 808 KB CPU copies per verify step (~1.5 ms at 16 rows); all 15 `check_serving.py drafting` checks identical | retained |
| E20 | Drafter: split-K `BrainKernel`, 4-way split `TopCandidates`, fused `Convolve` kernels | draft busy 11.22 → 10.67 ms (-4.9%); ABBA wall 11.60 → 11.25 ms (-3.0%) | retained |
| E21 | Fuse `MergeKernel` + `QuantizeActivationRows` and pair `FuseDraft` K/V projections | decode dispatches 602 → 548; 16-row forward at depth 2,048: 71.2 → 70.8 ms; bit-exact | retained |
| E22 | Reduced draft LM head (first 98,304 BPE rows + 256 special rows, no session table) | draft 10.9 → 9.5 ms, but missed tokens hurt net served tok/s (JSON schema 88.1 → 74.1, code sampled 58.4 → 55.7) | rejected |
| E23 | Deterministic split-K reduction in `BrainKernel` and updated `draft_policy.cpp` costs | removes FP32 `atomicAdd` jitter at same draft latency (11.2 ms trace); `draft_policy` updated to E15–E21 timings | retained |
| E24 | Prompt lookup speculation (`<gufo/ext/prompt_lookup.hpp>`) before DFlash2 | file-edit +8.0% greedy / +12.3% sampled with drafter (+601% / +551% without); C++ refactor +2.8% / +4.8%; all replies identical | retained |
| E25 | 32 shared rows and drafts of eight sessions in one pass | four requests at once: INT4 code 81.0 → 98.3, prose 53.1 → 67.7 tok/s; `UD-IQ4_XS` 42.8 → 46.7 and 34.3 → 36.8; more than four no longer fail | retained |
| E26 | Two-tile GGUF kernels within 192 VGPRs and 32 KB of LDS; the GGUF draft head once for all sessions | `UD-IQ4_XS`: 32 rows 115.5 → 95 ms, a draft for four 36.7 → 26 ms; four requests at once +12% on 0.2.0; one row +0.3 ms | retained |
| E27 | Prefill kernels unpack weights after they arrive; 8-byte headers for uniform `Q4_K` | 2,048 tokens: `UD-Q4_K_XL` 4,644 → 4,015 ms, `UD-IQ4_XS` 4,710 → 4,173 ms, INT4 2,627 → 2,595 ms; the same bits | retained |
| E28 | GGUF drafter: rotary pairs of half-split rows, not interleaved ones | accepted drafts as with INT4; served code +50% (`UD-Q4_K_XL`) and +66% (`UD-IQ4_XS`), prose +24% and +25% | retained |

## E1: INT8 activations in the drafter

The drafter was trained with bfloat16 activations, while the target's fast
kernels take INT8. Tokens of the best chain that match the model's own greedy
reply, over 40 positions (`muse_glimmer_draft_probe MODEL DRAFT reference 40
PROMPT`):

| Reply | bfloat16, CPU | INT8, CPU | INT8, GPU |
| --- | ---: | ---: | ---: |
| Code | 6.10 | 6.17 | 6.12 |
| Maths | 6.10 | 6.00 | 6.40 |
| Prose | 1.25 | 1.25 | 1.25 |

INT8 costs no accepted tokens, so the drafter shares the target's kernels.

## E2: judge a drafter on the model's own replies

On human-written documentation the drafter matched 0.59 tokens on average, which
looked like a bug. The target itself predicts only 46% of that text. On its own
greedy replies the same code matches 6.1 tokens for code and maths.

## E3: the wait before a visible token is not always a stall

Beside a long prompt, a chat could pause for 2 seconds. Nothing was blocked: the
model was writing 7 tokens that are not shown, the end of its thought and the
header of its answer, at 290 ms each. Count generated tokens, not visible ones.

## E4: a zero weight does not remove a value from a matrix-core sum

Five of ten replies differed with and without drafting, by a word or so after
hundreds of tokens. Plain decoding differed from itself too: a first run on an
empty cache did not match later ones. It came down to one layer at one position
in 320 tokens.

Attention excluded keys by giving them weight 0. On `gfx1151`,
`wmma_f32_16x16x16_f16` does not ignore such a term: 0 times a negative value is
-0, and adding that changes the last bit of the sum. In isolation, over 10
million sums with 9 of 16 weights at zero:

| Excluded values | Sums that changed |
| --- | ---: |
| Positive, any size | 0% |
| Ordinary, both signs | 8.4% |
| All negative, or all -0 | 16.8% |

So a token's output depended on what unused cache slots held, such as rejected
drafts. Rounding to INT8 right after attention hid nearly all of it.

`Attend` now clears excluded values before the product. After that, 0 of 320
positions differ at widths 1, 2, 5, 13 and 16, and all ten replies are
identical. `attention_test` compares the output before it is rounded, and fails
without the fix (2,064 of 4,096 values differ); the same test on a whole model
passed with the bug in place.

## E5: transformers 5.17.0 looks image positions up with the wrong axes

The encoder differed from transformers' by 5.8% before the first layer and by
53% in its output. The patch projection and the interpolation each agreed on
their own.

The model was trained with the axes of its position table swapped. transformers
5.17.0 does not swap them. Its current source does, with a comment on the
original code, and so does llama.cpp since ggml-org/llama.cpp#32433. The
extension swaps them, and `tools/compare_vision.py` corrects older versions of
transformers; after that the CPU reference agrees to 7.4e-5.

A reference is a program with bugs too: when it disagrees, find the step and ask
a second one.

## E6: binary16 in the vision encoder

Relative RMS difference from transformers in FP32, on one 1210 × 845 image
([output](artifacts/2026-12-19-vision/compare_vision.txt),
[image](artifacts/2026-12-19-vision/make_image.py)):

| | Before layer 1 | After layer 31 | After layer 34 | After layer 50 | Output |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU reference, FP32 | 5.3e-7 | 1.5e-6 | 3.0e-5 | 6.1e-5 | 7.4e-5 |
| GPU, binary16 | 3.7e-4 | 1.1e-3 | 1.5e-2 | 3.8e-2 | 3.2e-2 |
| transformers, bfloat16 | 3.0e-3 | 1.5e-2 | 1.4e-1 | 2.1e-1 | 1.8e-1 |

The jump in layers 32 to 34 is the model's: any small difference grows 9 to 20
times there, also the one between two FP32 programs. Judge a kernel by the early
layers, and the output against bfloat16's, the released precision.

## E7: the text model against transformers

Until here the text model had been compared with this repository's own CPU
reference, on 384 tokens, and with llama.cpp on three short prompts.
`tools/compare_text.py` runs transformers' layers in FP32 with Meta's weights,
and adds the rounding `qat_quantization_spec.json` describes through hooks.

**The rounding makes the model chaotic.** Without it, the CPU reference is at KL
5.4e-5 from transformers on 512 tokens. With it, at 0.025. A change of the
embeddings by one part in a million moves transformers 0.027 away from itself:
it flips a few INT8 codes, and the flips add up over 52 layers. The engine is
to be judged against that distance, not against zero.

**Weights.** Meta's layout file rounds decoded weights to bfloat16; the engine
multiplies the codes, scales and offsets exactly. That alone moves the first
layer's output by 1.5%. With exact weights in transformers as well, the first
layer agrees to 2.6e-7. The results do not differ beyond the noise above.

**What the rounding costs.** llama.cpp, which does not apply it, predicts the
texts 0.004 to 0.045 nats per token better than transformers with it. On the code
text past position 2,048:

| | PPL | KL against transformers without rounding | Same top token |
| --- | ---: | ---: | ---: |
| transformers, without rounding | 1.521 | 0 | 100% |
| llama.cpp | 1.520 | 0.0008 | 99.5% |
| transformers, trained rounding | 1.563 | 0.033 | 96.2% |
| This engine | 1.558 | 0.032 | 96.2% |

The difference between the first and third rows is 0.027 +- 0.010 nats. So the
engine reproduces the released recipe, and the recipe is slightly worse than the
same weights with finer activations. Finer ones need another kernel: the INT8
products are what makes prefill and decode fast.

**torch.** The fused attention of torch 2.14.1 returns garbage on `gfx1151`, and
non-finite values from the second layer on. The tool uses transformers' plain
attention, which agrees with the CPU to 1.4e-6.

## E8: one matrix-core product for 1 to 16 rows

A trace of 16-row forwards showed 96% of the time in the projections, and 16
rows took twice as long as 4. The weights were read once either way; what grew
was loading the activation words again for every row.

`PackedGemv` now computes 16 weight rows by 16 activation rows per integer
matrix-core operation, with the activations in shared memory. Group sums are
still exact integers and are added in one order, so a row keeps the same bits at
every width (0 of 522 positions differ at widths 1, 2, 5, 13 and 16, with and
without the drafter).

That alone was slower at one row, because a block read 128 separate rows. So the
upload now stores columns 0 to 255 of 128 rows together, then the next 256
columns of the same rows. The files are read as released; only the order in GPU
memory changes. Matrices that share an input (Q, K, V and gate; the two
feed-forward inputs) go out in one launch. The upload takes 1.2 s instead of 0.6
to 0.8.

Products of the whole model, milliseconds per pass:

| Rows | Before | Matrix cores, file order | Matrix cores, grouped |
| ---: | ---: | ---: | ---: |
| 1 | 63.6 | 72.5 | 62.2 |
| 4 | 64.4 | 72.8 | 62.5 |
| 8 | 69.8 | 74.0 | 62.7 |
| 16 | 122.5 | 74.5 | 63.4 |

Forwards and drafts, `muse_glimmer_draft_probe MODEL DRAFT bench`, in the order
before, after, after, before:

| | Before | After |
| --- | ---: | ---: |
| 1 row, depth 2,048 | 68.3 ms | 66.9 ms |
| 8 rows | 76.3 to 78.3 ms | 68.4 ms |
| 16 rows | 139.1 to 144.4 ms | 70.3 ms |
| 16 rows, depth 34,816 | 147.7 to 153.8 ms | 78.9 ms |
| Draft, 1 block | 27.3 to 28.3 ms | 19.9 ms |
| Prefill, depth 2,048 | 711 to 718 tok/s | 722 tok/s |
| Prefill, depth 34,816 | 560 to 585 tok/s | 562 to 564 tok/s |

Rejected on the way: reading each row's codes once and exchanging them between
the halves of a wave (no change), blocks of 64 and 32 weight rows (no gain, and
8% slower), and keeping two or three groups of weights in flight (no gain).

## E9: the drafter's bfloat16 product

The matrices that steer the drafter's convolutions stay in bfloat16. Each of the
ten products per draft read 22 MB in 770 µs, 29 GB/s: every wave loaded the same
FP32 inputs again for its one matrix row. They now use `PackedGemv`'s scheme, with
the bfloat16 matrix cores, shared inputs and rows grouped at upload. A launch
takes 120 µs.

The inputs are rounded to bfloat16, as they were in training. The CPU reference
now rounds them too, and the two agree as before. Tokens of the best chain that
match the model's own reply, over 40 positions:

| Reply | Trained activations, CPU | INT8, CPU | INT8, GPU |
| --- | ---: | ---: | ---: |
| Code | 9.18 | 9.30 | 9.20 |
| Maths | 5.22 | 5.50 | 5.72 |
| Prose | 1.70 | 1.70 | 1.77 |

The matrix cores add less exactly than FP32 code does. For sums of 6,656 products
of unit normals the error is 9e-4 rms, against 7e-5 for a chain of `fmaf`, without
bias. Binary16 operands behave alike. Tests of such products need room for it.

## E10: shorter stages for the prefill product

`PackedGemm` is 87% of a prefill and ran at 41 of the 57 TOPS the matrix cores
reach. A stage was 128 columns: all waves wrote it, waited, multiplied, and
waited again. Now a stage is 32 columns, and the next one is written while the
current one is in use, with one wait per stage.

Products of 2,048 tokens through the whole model (`Q`, gate, FFN and output
matrices), milliseconds:

| Stage | Waits | Time |
| --- | --- | ---: |
| 128 columns, before | two | 2,493 |
| 64 columns | one | 2,325 |
| 32 columns | one | 2,292 |

The results are the same bits as before. Waves of 64 rows by 32 tokens instead
of 32 by 64 were 5% slower, and stages of 256 columns 4%, both with two waits
and against 128 columns in the same test program.

**Arrays of `uint4` can end up on the stack.** Several variants were slower for a
reason that had nothing to do with their design: the compiler left arrays of
`uint4`, copied from memory, in scratch memory, so each load was waited for and
stored again at once. It shows as a nonzero `private_segment_fixed_size` in the
assembly. `ext_vector_type(4)` arrays stay in registers. Check that number before
believing a timing.

## E11: the vision encoder

A trace gave 62% of an encode to the matrix product, 15% to `PlaceQkv`, 11% to
attention and 9% to GELU and the residuals.

- **GELU and residual** already ran at memory speed. They are now the last step
  of the product, which saves a write and a read of every value.
- **`PlaceQkv`** only moves and rotates values, but took 1 ms a launch: each store
  of a value row went to another cache line, and rows are 18 KB apart, so
  concurrent blocks met in the same memory channels. A block now takes 32 slots
  of one head, and neighbouring blocks take neighbouring heads: 225 µs.
- **The product** has stages of 32 columns as in E10, 32 rows by 64 tokens per wave,
  and weights stored in groups of 128 rows: 4.50 → 4.08 ms for the four shapes of
  a layer.

Encode, in the order before, after, after, before:

| Tokens | Before | After |
| ---: | ---: | ---: |
| 266 | 187.0, 187.4 ms | 147.8, 147.9 ms |
| 1,290 | 990, 1,001 ms | 775, 777 ms |
| 2,691 | 2,347, 2,349 ms | 1,911, 1,911 ms |
| 4,015, one run each | 4,127 ms | 3,418 ms |

Rejected: taking 1, 2, 4 or 8 token tiles through all weights before the next
ones, to keep their activations in the cache. It changed nothing beyond 1% on
larger images and was slower on small ones, so the product is not limited by
memory.

## E12: the rest of a draft, and what a draft costs

The drafter's attention ran 32 waves on 80 SIMD units, each waiting for its own
loads: 344 µs a launch. Four waves now share each wave's keys and merge their
sums. Together with E8 and E9 a draft takes 11.4 ms instead of 27.3 to 28.3.

With forwards of 16 rows at 70 ms instead of 140, `draft_policy.cpp` was measured
again; it now verifies more of each draft. Served, 400 tokens per reply, tok/s:

| Reply | Before | E8 to E12, old costs | E8 to E12 |
| --- | ---: | ---: | ---: |
| Code, greedy | 52.9 | 82.3 | 87.3 |
| Code, sampled | 48.1 | 61.4 | 66.2 |
| Maths, greedy | 51.9 | 79.8 | 88.8 |
| Maths, sampled | 41.7 | 54.1 | 56.5 |
| Prose, greedy | 21.9 | 24.6 | 26.0 |
| Prose, sampled | 19.4 | 25.7 | 26.5 |
| Reasoning | 50.6 | 69.9 | 74.3 |
| JSON schema | 51.9 | 78.2 | 77.2 |
| Code beside prose | 46.6 and 17.2 | 77.6 and 21.3 | 74.8 and 24.3 |
| Without drafting | 14.9 | 15.2 | 15.2 |

One run each; every drafted reply equals the plain one. Part of the differences
is the text: new kernels add in another order, so a reply can differ from the
one before the change.

## E13: two that did not help

- **SwiGLU** computes its values twice, once for the maximum and once for the
  codes. Keeping them in registers took 129 instead of 131 µs on average: the
  second read comes from the cache.
- **The vision attention** spills 27 registers. Loading one tile of keys at a time
  avoids it but took 2.65 ms instead of 2.19.

## E14: segments that follow the position

December 20, 2026. Up to 16 rows split their keys into segments, sum each, and
merge the sums. The segments had 256 keys, or 1/1024 of `--context` if that was
more. So a context of 1,048,576 made a short prompt 3% slower, with too few waves
to fill the GPU, and the default made a long one slower, with up to 1,024 sums to
merge.

Segments now have 256 keys before position 8,192 and 1,024 from there on, for
any context. Sliding layers read 2,048 keys and always use 256. Milliseconds per
forward, 0.1.0 → new, means of two runs in ABBA order
([output](artifacts/2026-12-20-segments/depths.txt)):

| Context | Depth | 1 row | 16 rows |
| ---: | ---: | ---: | ---: |
| 262,144 | 2,048 | 65.9 → 66.0 | 69.2 → 69.3 |
| 262,144 | 8,192 | 66.3 → 66.3 | 70.7 → 70.7 |
| 262,144 | 34,816 | 68.5 → 68.1 | 77.7 → 75.0 |
| 262,144 | 131,072 | 79.0 → 74.7 | 100.4 → 89.8 |
| 262,144 | 262,000 | 93.0 → 84.0 | 130.6 → 108.6 |
| 1,048,576 | 2,048 | 68.1 → 66.0 | 71.4 → 69.2 |
| 1,048,576 | 8,192 | 68.3 → 66.3 | 71.8 → 70.7 |
| 1,048,576 | 34,816 | 69.4 → 68.1 | 76.2 → 75.0 |
| 1,048,576 | 131,072 | 75.7 → 74.7 | 90.3 → 89.8 |
| 1,048,576 | 262,000 | 85.3 → 84.0 | 109.9 → 108.6 |
| 1,048,576 | 524,288 | 103.9 → 102.4 | 148.5 → 147.0 |
| 1,048,576 | 1,000,000 | 136.8 → 135.8 | 217.8 → 215.9 |

**The segment must not depend on the batch.** Choosing it by the current depth
looks simpler, but then a row gets other bits beside later rows than alone, and
drafting can change a reply. `attention_test` compares every position alone and
in batches of 2, 5 and 16 across a change of size, and fails if the batch picks
the size or if a segment loses keys. On the released weights, 320 tokens of two
replies that cross position 8,192 are bit-identical at every width, with and
without the drafter ([output](artifacts/2026-12-20-segments/exact.txt)).

**Replies to long prompts change.** Up to position 8,192 a context of 262,144
gives the bits of 0.1.0. After it the sums are added in another order, and all
four replies to a prompt of 94,000 tokens were worded differently
([output](artifacts/2026-12-20-segments/served.txt)). The quality is the same
within the noise: [QUALITY.md](QUALITY.md#segments-of-010-and-after).

## E15: prefill product LDS layout and unrolled group loop

December 20, 2026. In `PackedGemm` (`hip/packed_gemm.hip.cpp`), `s_acts[2][128][2]`
of `uint4` had a 32-byte (8-bank) stride per token; with `c ^ (token & 1)`,
every fourth token collided on the same four LDS banks while half the banks went
unused. Padding each token to three `uint4`s (12 banks) spreads 16 consecutive
tokens across all 32 banks, aliasing `s_out` with the staging buffers via a
union lowers LDS from 24,576 to 19,456 bytes, and structuring the loop by
256-column group with an unrolled 8-stage inner loop removes the per-stage
modulo branches.

`muse_glimmer_projection_test bench-prefill` at `sweep = 2`, ABBA order (mean of
two runs):

| Shape | Before | After |
| --- | ---: | ---: |
| 19,968 × 6,656 | 11.72 ms (46.5 TFLOP/s) | 11.60 ms (46.9 TFLOP/s) |
| 6,656 × 19,968 | 11.66 ms (46.7 TFLOP/s) | 11.49 ms (47.4 TFLOP/s) |
| 4,096 × 6,656 | 2.50 ms (44.8 TFLOP/s) | 2.43 ms (46.0 TFLOP/s) |
| 6,656 × 4,096 | 2.64 ms (42.3 TFLOP/s) | 2.71 ms (41.3 TFLOP/s) |
| 256 × 6,656 | 0.21 ms (33.8 TFLOP/s) | 0.20 ms (34.6 TFLOP/s) |
| Model sum (52 layers) | 2,243 ms | 2,218 ms |

Full-model prefill of 2,048 tokens at depth 2,048 (`muse_glimmer_draft_probe ...
trace 2048`), ABBA order: before 2,701.2 and 2,736.9 ms (mean 2,719.0), after
2,690.8 and 2,696.6 ms (mean 2,693.7, -25.3 ms / -0.9%). Scratch stays at 0
bytes; `VGPR` rises from 192 to 224. Hoisting `b[kTokTiles]` outside the row
loop was slightly slower (11.76 ms on 19,968 × 6,656) and rejected.

## E16: prefill attention sharing K/V tiles in double-buffered LDS

December 20, 2026. `WholeKernel` (`hip/attention.hip.cpp`) previously ran each
query row independently via `Attend()`, issuing 8× redundant global KV loads per
workgroup at 248 VGPRs (1 block per CU). Assigning each 8-wave workgroup to
8 consecutive query rows of one KV head lets all 256 threads cooperatively load
one 16-key K/V tile (one `uint4` of K and one of V per thread) into
double-buffered, bank-padded LDS (20,992 bytes, `kKStride = 136`,
`kVStride = 24`), dropping VGPRs from 248 to 192 (0 scratch) and overlapping KV
fetches with WMMA.

Kernel trace (`rocprofv3`, `muse_glimmer_draft_probe ... trace`):

| Depth | `WholeKernel` before | `WholeKernel` after |
| ---: | ---: | ---: |
| 2,048 | 143.2 ms | 137.1 ms (-4.3%) |
| 32,768 | 610.6 ms | 527.0 ms (-13.7%) |

Full-model prefill of 2,048 tokens at depth 32,768 in ABBA order against
pre-E15: 3,242.5 and 3,389.1 ms (mean 3,315.8) → 3,152.9 and 3,293.3 ms (mean
3,223.1, -92.7 ms / -2.8% combined with E15). `muse_glimmer_attention_test`
passes.

## E17: multi-row decode attention sharing K/V tiles in LDS

December 20, 2026. For 2 to 16 rows (speculative verification and batched
decode), `PartialKernel` assigned one wave per `(row, kv_head, segment)` at 256
VGPRs (1 block per CU), reading the KV cache ~2.4× at 16 rows. `PartialSharedKernel`
(`hip/attention.hip.cpp`) assigns each 8-wave workgroup to up to 8 rows of one
`(kv_head, segment)`, loading each 16-key K/V tile once into double-buffered
LDS via the shared `AttendTile` helper (192 VGPRs, 0 scratch). Single-row
forwards keep `PartialKernel`.

`rocprofv3` kernel trace at depth 32,768 (`muse_glimmer_draft_probe ... trace
32768`):

| Rows | Partials before | Partials after | Forward before | Forward after |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2.91 ms | 2.92 ms | 69.4 ms | 69.4 ms |
| 8 | 4.12 ms | 3.18 ms (-22.8%) | 72.5 ms | 71.6 ms |
| 16 | 6.19 ms | 4.98 ms (-19.5%) | 76.6 ms | 75.4 ms |

Bit-exactness: `muse_glimmer_attention_test` passes, and
`muse_glimmer_draft_probe ... exact` reports 0 of 310 positions differing in
logits and per-layer residuals at widths 1, 2, 5, 13 and 16, plain and
drafting.

## E18: packed INT4 storage of the global layers' keys and values

December 20, 2026. Global layers' keys and values were already quantized to 4
bits in groups of 32 (`PrepareKernel`) but expanded back to binary16 in device
memory (64 bytes per group). They are now stored packed: 16 bytes of 4-bit
codes plus 4 bytes of binary16 scale and offset per 32-element group (20 bytes,
3.2× smaller), and dequantized to the same binary16 values on the fly while
staging each 16-key tile into LDS (`TileLoader<true>` in
`hip/attention.hip.cpp`). Sliding and drafter layers remain binary16.
`StateKernel`, `CacheAdapter` (`kGlobal` `layout_version = 2`), and
`kStateAbi` (`muse-glimmer-session-v2`) are updated accordingly.

Session KV cache size drops from 3.74 to 1.34 GB at 262,144 tokens (and 14.0 to
4.7 GB at 1,048,576). Using `ext_vector_type(4)` in `TileLoader<false>` keeps
scratch at 0 bytes across all four attention kernel variants (E10).

`rocprofv3` kernel trace at depth 32,768 (`muse_glimmer_draft_probe ... trace
32768`, against E17):

| Phase | E17 (FP16 global KV) | E18 (Packed INT4 global KV) |
| --- | ---: | ---: |
| 1-row global partials (13 layers) | 2.10 ms | 1.27 ms (-39.5%) |
| 1-row forward | 69.4 ms | 68.9 ms |
| 8-row partials (all 52 layers) | 3.18 ms | 2.96 ms (-6.9%) |
| 8-row forward | 71.6 ms | 71.4 ms |
| 16-row partials + merge | 4.98 + 1.22 = 6.20 ms | 5.35 + 0.70 = 6.05 ms |
| Prefill `WholeKernel` (52 layers) | 526.3 ms | 591.5 ms (+65.2 ms) |

Tradeoff: `WholeKernel<true>` uses 216 VGPRs (1 block per CU vs 2 at 192 VGPRs)
and dequantizes during compute-bound prefill (+2.0% prefill at depth 32,768,
still faster than pre-E16's 610.6 ms), while long-context decode/verify and KV
capacity gain substantially. All 13 `muse_glimmer` tests (including prompt
cache save/restore in `session_test`) pass.

## E19: copy verified logits once per speculative step

December 20, 2026. `KeepVerified` (`runner.cpp`) called `engine_->Accept` on
every verified token, copying 808 KB of FP32 logits (`202,048 × 4` bytes) into
`session.logits` up to 16 times per step (~1.6 ms in host benchmark; Rust
sampling itself takes 0.22 ms greedy / 0.60 ms sampled for 16 rows, and D2H
`ReadLogits` takes 0.16 ms on unified memory). `KeepVerified` now samples
directly from `engine_->VerifiedLogits(row + i)` via `SelectFromLogits` and
copies only the final row into `session.logits` once on exit.

All 13 `muse_glimmer` tests and all 15 `tools/check_serving.py drafting` checks
pass with identical plain and drafted replies (code greedy 78.1 tok/s, maths
sampled 73.7 tok/s, JSON schema 87.3 tok/s, held-out Python 157.6 tok/s,
held-out extraction 188.3 tok/s).

## E20: drafter split-K `BrainKernel`, split-row `TopCandidates` and fused convolutions

December 20, 2026. Three under-occupied or unfused parts of a single-block draft
(`hip/draft_layers.hip.cpp`, `hip/drafter.cpp`):

- **`BrainKernel`** launched 13 blocks for the 10 convolution projections (182
  GB/s) and 2 blocks for the selector (45 GB/s) on 40 CUs. Splitting `K` across
  blocks when `base_blocks < 40` (4 splits for conv, 16 for selector, with
  `hipMemsetAsync` + `atomicAdd`) drops the 11 launches from 1.30 to 1.07 ms
  (-17.7%).
- **`TopCandidates`** launched 15 blocks over 202,048 logits (0.46 ms). Splitting
  each row across 4 blocks (`CandidateSplitKernel`, 60 blocks) into idle `gate_`
  scratch and merging 64 candidates (`CandidateMergeKernel`) drops it to 0.24 ms
  (-48%).
- **Fused convolutions:** `ConvolveQuantize` fuses side 0 with
  `QuantizeActivationRows` (10 launches saved), and `ConvolveResidualNorm` fuses
  side 1 with the next sublayer's `ResidualNorm` (10 launches saved), dropping
  those kernels from 0.50 to 0.36 ms (-28%) with 0 scratch spills.

`rocprofv3` draft GPU busy time drops from 11.22 to 10.67 ms (-4.9%). Unprofiled
ABBA (`muse_glimmer_draft_probe ... trace 2048`): before 11.5 and 11.7 ms (mean
11.60), after 11.2 and 11.3 ms (mean 11.25, -0.35 ms / -3.0%).
`muse_glimmer_drafter_test` passes (18 of 18 best chains equal).

## E21: fuse attention merge with activation quantization and pair drafter K/V projections

December 20, 2026. Decode forwards previously ran 602 launches per step with
2.38 ms of inter-kernel gaps (`rocprofv3`). Two fusions cut 54 launches:

- **`MergeQuantizeKernel`** (`hip/attention.hip.cpp`): one 256-thread block per
  row merges both KV heads (4,096 dims = 16 groups of 256, matching
  `StoreActivationGroup`'s wave/lane layout) and writes INT8 `act_` directly,
  removing all 52 `QuantizeActivationRows(attn_)` launches and eliminating
  writes/reads of FP32 `attn_`.
- **Paired `FuseDraft` K/V** (`hip/executor.cpp`): launches pairs of drafter
  layers' K and V projections together (4 matrices = 32 blocks instead of 16,
  using the already-allocated `fused_` and `fused_part_` scratch), removing 2
  `GemvKernel` launches.

`rocprofv3` trace at depth 2,048: dispatches drop from 602 to 548, inter-kernel
gap drops from 2.38 to 2.28 ms, 8-row forward drops from 69.0 to 68.7 ms, and
16-row forward drops from 71.2 to 70.8 ms (0 scratch spills). All 13
`muse_glimmer` tests and `muse_glimmer_draft_probe ... exact` pass (0 of 310
positions differ at widths 1, 2, 5, 13 and 16).

## E22: reduced draft LM head without a per-session token table

December 20, 2026. The drafter's `lm_head` (`202,048 × 6,656` INT4) takes 3.06
ms of a 10.9 ms draft. In `tokenizer.json`, token IDs `0..199,999` are ordered
by BPE merge rank (with `0..98,303` covering 96.3–97.3% of text/code tokens)
and all 15 active special tokens lie in `199,936..200,191`. Scoring only those
98,560 rows cut draft time from 10.9 to 9.5 ms (-12.8%), and improved
high-frequency replies (held-out Python 159.0 → 162.5 tok/s, held-out
extraction 190.0 → 194.1).

However, without a per-session table of later token IDs seen in the prompt and
history, the missing 3% of domain/identifier/schema tokens broke draft chains
and reduced net served throughput on most prompts (`tools/check_serving.py
drafting`, E21 → E22): code greedy 80.1 → 79.2, code sampled 58.4 → 55.7,
maths greedy 81.2 → 77.8, maths sampled 74.3 → 71.9, JSON schema 88.1 → 74.1
tok/s. Rejected; a reduced draft head needs a dynamic per-session token table.

## E23: remove `BrainKernel` split-K and update draft policy costs

December 20, 2026. E20's `BrainKernel` split-K (first with FP32 `atomicAdd`,
then with deterministic `BrainReduceKernel`) saved only ~0.23 ms per draft block
(~0.3% of a round), while its altered FP32 summation order flipped borderline
draft proposals by ±1–3 rounds on RAG and JSON extraction prompts, swinging
end-to-end throughput by ±3%. Removing `BrainKernel` split-K restores
bit-identical draft chains to `main` while keeping E20's 4-way split
`TopCandidates` and fused `ConvolveQuantize` / `ConvolveResidualNorm`.
`draft_policy.cpp`'s `kForwardMs` and `kDraftMs` (11.4 → 10.9 ms) are updated
to the ABBA timings measured after E15–E21. `muse_glimmer_drafter_test` and
`muse_glimmer_draft_policy_test` pass.

## E24: prompt lookup speculation

December 20, 2026. `Runner` (`runner.cpp`) now maintains each session's
committed token history (including restoring it from `ReplyContext` after a
100% prompt-cache hit) and queries `gufo::speculative::PromptLookup` before
invoking DFlash2 (24-token match when DFlash2 is active or sampling, 12-token
match for greedy without a drafter, rejecting copies that cross message-framing
tokens). Requiring 24 tokens when DFlash2 is active avoids false triggers on
short verbatim quotes in paraphrased RAG summaries while preserving full gains
on code/file editing. Because 16-row verification costs only +1.9 ms over 8-row
on Muse Glimmer, both greedy and sampled copies propose up to 15 tokens
(capping sampled copies to 7 regressed file-edit with DFlash2 from 192.5 to
118.7 tok/s). Prompt lookup also enables multi-token decode when no drafter is
loaded.

File-edit workload (renaming `DraftCalibration` in `draft_policy.hpp`, 663
tokens, `main` → E24, all replies identical):

| Mode | Without drafter | With DFlash2 |
| --- | ---: | ---: |
| Greedy | 14.8 → 103.7 tok/s (+601%) | 144.2 → 155.8 tok/s (+8.0%) |
| Sampled (temp 0.8, seed 1) | 15.2 → 98.7 tok/s (+551%) | 192.5 → 216.2 tok/s (+12.3%) |

ABBA realistic mixed-prompt suite with DFlash2 (`main` → E24 + E23 split-K
removal, 450 tokens, greedy and default sampling `temperature: 1.0, top_p:
0.95, top_k: 64, seed: 42`, all 10/10 replies and draft round counts identical
across all 4 arms):

- **Greedy:** decode geomean 67.6 → 68.4 tok/s (+1.3%), mean 72.5 → 73.5
  (+1.4%); every prompt faster (`refactor_cpp` +3.2%, `rag_doc_qa` +0.9%,
  `novel_code` +0.9%, `json_extract` +0.7%, `tech_explain` +0.8%).
- **Default sampling:** decode geomean 52.1 → 52.5 tok/s (+0.8%), mean 56.8 →
  57.2 (+0.8%); every prompt faster (`refactor_cpp` +0.8%, `rag_doc_qa` +0.9%,
  `novel_code` +0.8%, `json_extract` +0.7%, `tech_explain` +0.7%).

All 13 `muse_glimmer` tests (including packed INT4 KV bit-exactness in
`attention_test`) and `check_serving.py` `drafting`, `cache`, and `chat` suites
pass.

## E25: 32 shared rows and drafts of eight sessions in one pass

December 22, 2026. Requests that decode together shared the 16 rows of one
forward, so four of them verified three drafts each, and drafted at most four at
a time, with a pass of the drafter's products per session.

**A row has the same bits in the narrow and the wide products.** The comments
said they add in another order. They do not: `projection_test` and
`gguf_gpu_test` now compare them, for the packed INT4 format and all eleven GGUF
formats. So a forward may have 32 rows, at most 16 of one session, whose
attention stays on the narrow path.

**An almost empty prefill block cost a whole one.** `GemmKernel` multiplied all
128 rows of its last block. It now leaves out empty tiles of 16 and deals the
others to both halves of its waves. The GGUF kernels got the same, but still took
163 ms for 17 rows, so there the narrow kernels take a second tile instead.

Milliseconds, `muse_glimmer_draft_probe ... bench` at depth 2,048; "before" for 17
and 32 rows is `muse_glimmer_gpu_probe`, without the drafter's context:

| | INT4 before | INT4 | `UD-IQ4_XS` before | `UD-IQ4_XS` |
| --- | ---: | ---: | ---: | ---: |
| 16 rows | 70.0 | 70.1 | 81.5 | 81.4 |
| 17 rows | 158 | 84.3 | 248 | 99.6 |
| 32 rows | 159 | 86.1 | 250 | 115.5 |
| Draft, 1 session | 10.9 | 11.1 | 12.3 | 12.3 |
| Draft, 4 sessions | 44 (computed) | 18.1 | not measured | 36.7 |
| Draft, 8 sessions | 87 (computed) | 28.5 | not measured | 59.5 |

`tools/bench_batch.py` with DFlash2, greedy, tok/s of all requests together, from
sending them to the last reply; 128 tokens each (INT4) or 96 (`UD-IQ4_XS`), one
run per arm, 0.2.0 → E25. Every reply is the same in both builds and at every
width:

| At once | INT4 code | INT4 prose | `UD-IQ4_XS` code | `UD-IQ4_XS` prose |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 41.2 → 41.8 | 23.3 → 23.5 | 24.8 → 25.1 | 16.3 → 16.5 |
| 2 | 63.3 → 68.8 | 38.2 → 41.7 | | |
| 4 | 81.0 → 98.3 | 53.1 → 67.7 | 42.8 → 46.7 | 34.3 → 36.8 |
| 8 | failed → 122.6 | 78.6 | 57.6 | 51.3 |

For the last three only E25 was run.

**More than four at once failed.** The runner offered batches of eight but
multi-token steps of four. As requests came and went across four, Gufo's
scheduler changed between its two decode paths with a token pending, and
requests ended with HTTP 500 ("cannot decode a step with a pending token"), with
and without the drafter. Both limits are now eight. The scheduler still does this
for a runner whose limits differ.

## E26: occupancy of the two-tile GGUF kernels, and one draft head

December 22, 2026, on the pinned Gufo `6162ae2b` (E25 was measured on
`59699ad02`). After E25, 32 rows of `UD-IQ4_XS` cost 42% more than 16; INT4's
cost 23%.

**Blocks in flight.** A kernel trace put 24 of the 38 ms on `Q4_K`. Its two-tile
kernel used 215 VGPRs and 36.9 KB of LDS, and either lets three blocks onto a WGP
where four would fit; its staged rows were in scratch memory. The scales now
belong to a wave and one group (28.7 KB), the staged rows are plain variables,
and `amdgpu_num_vgpr(192)` caps the registers, which `__launch_bounds__` did not.
The sums are the same, to the bit.

| `UD-IQ4_XS`, ABBA | E25 | Scales and staging | And 192 VGPRs |
| --- | ---: | ---: | ---: |
| 1 row | 76.0 ms | 77.0 ms | 76.3 ms |
| 8 rows | 78.4 ms | 78.7 ms | 78.1 ms |
| 16 rows | 81.7 ms | 81.6 ms | 81.8 ms |
| 32 rows | 115.8 ms | 97.2 ms | 94.9 ms |

**Drafting was the larger part.** That alone left four requests at 46.8 tok/s: a
step spent 37 ms drafting. The GGUF path still ran the target's head once per
session. It now runs once for all, and 33 to 64 rows take two passes of the
narrow kernels instead of one of the prefill kernel:

| Draft for | 1 | 2 | 3 | 4 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| E25 | 12.3 ms | 18.9 ms | 31.7 ms | 36.7 ms | 59.5 ms |
| Faster two-tile kernels | 12.3 ms | 17.1 ms | 31.7 ms | 36.6 ms | 59.4 ms |
| One head | 12.3 ms | 13.8 ms | 30.4 ms | 32.5 ms | 46.7 ms |
| Two passes to 64 rows | 12.3 ms | 13.8 ms | 24.3 ms | 26.2 ms | 47.7 ms |

`tools/bench_batch.py`, `UD-IQ4_XS` with DFlash2, 96 tokens, two runs per arm on
the same Gufo, tok/s of all requests, 0.2.0 → E26. Replies are the same:

| At once | Code | Prose |
| ---: | ---: | ---: |
| 1 | 24.8, 24.8 → 25.1, 25.2 | 16.3, 16.3 → 16.5, 16.5 |
| 4 | 44.7, 44.7 → 49.3, 50.7 | 35.1, 34.6 → 38.2, 39.7 |
| 8 | 62.2, 62.6 | 52.3, 53.3 |

INT4 is as in E25. The four prompts, read one after another, take 2 of the 8
seconds of such a run.

## E27: weights decoded after they arrive, and 8-byte `Q4_K` headers

December 23, 2026, on the pinned Gufo `6162ae2b`. No result changes, to the bit.

**Deferred decoding.** The prefill kernels keep two steps in LDS and load a third
while they multiply. They also unpacked that third step at once: scales from FP16,
nibbles, `IQ3_S` grid entries. Whatever uses a loaded value waits for it, so the
products behind it waited too. The threads now keep the bytes as loaded and unpack
them when they store them, a step later. Headers are read once per 256 columns
instead of 8 times, and a payload's nibbles once for both halves.

**Uniform `Q4_K`.** All 108,802,304 `Q4_K` blocks of `UD-Q4_K_XL`, and all of the
GGUF drafter, have the same scale and the same minimum in their 8 sub-blocks: they
are exports of Meta's INT4 weights, which have one of each per 256 columns. The idea
of looking for this is from [libosmos](https://github.com/mrsirg97-rgb/libosmos).
Such a matrix is uploaded with the two products `d * scale` and `-dmin * min` in FP32,
which holds them exactly, instead of the 16-byte header: 136 bytes per block, not
144. FP16 would not do: it holds 91% of the scales and 4% of the minimums.
`UD-IQ4_XS` has no such matrix.

`muse_glimmer_draft_probe MODEL DRAFT trace 0`, mean of two runs per arm, ABBA
([output](artifacts/2026-12-23-loads/forwards.txt)):

| | INT4 | `UD-Q4_K_XL` | `UD-IQ4_XS` |
| --- | ---: | ---: | ---: |
| Prefill, 2,048 tokens | 2,627 → 2,595 ms | 4,644 → 4,015 ms | 4,710 → 4,173 ms |
| 1 row | 67.4 → 66.7 ms | 74.6 → 70.4 ms | 76.3 → 76.3 ms |
| 16 rows | 70.5 → 70.0 ms | 79.3 → 74.0 ms | 81.8 → 81.1 ms |
| 32 rows | 86.5 → 85.9 ms | 89.9 → 84.7 ms | 96.1 → 95.6 ms |
| Draft | 11.4 → 11.3 ms | 12.5 → 11.9 ms | 12.5 → 12.1 ms |

INT4 gains 1%: its kernels only converted a scale and an offset early. Runs of an arm
are within 1% of each other.

The logits of 1,024 tokens, read as a prompt and decoded 16 at a time, have the same
hash before and after with all three models, and no width changes a result
([output](artifacts/2026-12-23-loads/checks.txt)). Looking for uniform
matrices reads the weights twice more: uploading `UD-Q4_K_XL` takes 1.3 s instead of
0.9, and `UD-IQ4_XS` 1.1 s instead of 1.0.

## E28: the GGUF drafter's rotary pairs

December 23, 2026, on the pinned Gufo `6162ae2b`. The target accepted far fewer
drafts of the GGUF drafter than of the INT4 one: 32 of 209 against 71 of 74 on the
same extraction prompt.

Both files hold the same drafter. All 9,984,000 groups of codes and the 45
unquantized tensors are equal; the re-encoded scales differ by up to 0.23% and the
offsets by up to 0.023 steps. The query and key rows are in the same, half-split
order too. The loader took them for interleaved, as they are in the target's GGUF,
so all five layers rotated the wrong pairs of components. Replies were right, as the
target verifies every draft.

`check_serving.py drafting`, drafts accepted of those verified, greedy
([output](artifacts/2026-12-23-gguf-drafter/accepted.txt)):

| Reply | `UD-Q4_K_XL` | `UD-IQ4_XS` | INT4 |
| --- | ---: | ---: | ---: |
| Code | 264 of 970 → 342 of 754 | 239 of 959 → 342 of 760 | 336 of 829 |
| Maths | 247 of 1140 → 341 of 760 | 254 of 1049 → 344 of 739 | 339 of 796 |
| Prose | 105 of 950 → 217 of 1098 | 110 of 931 → 215 of 1106 | 198 of 1255 |
| Extraction | 32 of 209 → 71 of 74 | 29 of 178 → 71 of 75 | 71 of 74 |

`tools/bench_batch.py`, 128 tokens, tok/s of all requests, mean of two runs per arm,
ABBA; replies are the same ([output](artifacts/2026-12-23-gguf-drafter/served.txt)):

| At once | `UD-Q4_K_XL` code | `UD-Q4_K_XL` prose | `UD-IQ4_XS` code | `UD-IQ4_XS` prose |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 29.3 → 44.0 | 16.4 → 20.4 | 25.3 → 41.9 | 16.6 → 20.8 |
| 4 | 57.5 → 79.1 | 42.9 → 51.1 | 55.8 → 71.1 | 38.4 → 52.5 |

`muse_glimmer.drafter` now also drafts with the tiny drafter written as GGUF and
compares it with the CPU reference on the INT4 one. With the old pairs it fails:
scores are off by up to 2.28 instead of 0.04.
