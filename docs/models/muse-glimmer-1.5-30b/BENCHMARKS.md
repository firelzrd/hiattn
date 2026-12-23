# Muse Glimmer 1.5 30B benchmarks

AMD Ryzen AI MAX+ 395 (Radeon 8060S, `gfx1151`), 128 GB unified memory, Meta's
INT4 safetensors and INT4 DFlash2 drafter, Gufo main `59699ad02` (v0.43.0-34).
December 19, 2026,
one run each unless noted.

## Drafting, served

`tools/check_serving.py drafting`: 400 tokens per reply through `gufo serve llm`,
one prompt each, tok/s. Replies are identical with and without the drafter.
[Output](artifacts/2026-12-19-kernels/serving.txt), also of the kernels before E8
to E12.

| Reply | Plain | DFlash2, greedy | DFlash2, temperature 0.8 |
| --- | ---: | ---: | ---: |
| Code | 15.2 | 87.3 | 66.2 |
| Maths | 15.2 | 88.8 | 56.5 |
| Prose | 15.2 | 26.0 | 26.5 |

Code beside prose: 74.8 and 24.3 tok/s, against 14.9 each without drafting.

## Requests at once

`tools/bench_batch.py`, December 22, 2026 (E26, Gufo `6162ae2b`): tok/s of all requests together,
greedy, with DFlash2, prompts of about 170 tokens; INT4 one run,
`UD-IQ4_XS` the mean of two. Replies are the
same at every width. [Output](artifacts/2026-12-22-batch/)

| At once | INT4 code | INT4 prose | `UD-IQ4_XS` code | `UD-IQ4_XS` prose |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 41.7 | 23.5 | 25.2 | 16.5 |
| 4 | 98.2 | 67.7 | 50.0 | 39.0 |
| 8 | 125.0 | 80.9 | 62.4 | 52.8 |

The `UD-IQ4_XS` columns are from before E28, which fixed the GGUF drafter: one
request now decodes code at 41.9 tok/s and prose at 20.8, four at 71.1 and 52.5
(128 tokens each).

## Text model

`muse_glimmer_gpu_probe`, without drafting:

| Depth | Prefill, 2,048 tokens | Decode | 8 tokens at once |
| ---: | ---: | ---: | ---: |
| 0 | 748 tok/s | 15.36 tok/s | 66.2 ms |
| 16,384 | 653 tok/s | 14.89 tok/s | 69.4 ms |
| 32,768 | 600 tok/s | 14.59 tok/s | 71.9 ms |

Before E8, `gufo bench`, which adds sampling and the server, read 2,048 tokens
at 729 tok/s and decoded at 14.4 tok/s. `gufo bench` ignores `-d` for
extensions, so depths need the probe. While a long prompt is read, other
requests get a token about every 290 ms. A repeated 14,578-token prompt starts
from the cache in milliseconds instead of 21 seconds.

Milliseconds per forward with the drafter loaded (`muse_glimmer_draft_probe ...
bench`):

| Depth | 1 row | 4 rows | 8 rows | 12 rows | 16 rows | Draft |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | 66.9 | 67.6 | 68.4 | 69.4 | 70.4 | 11.4 |
| 34,816 | 69.5 | 71.0 | 73.1 | 75.9 | 78.8 | 11.5 |

Computing the drafter's context adds about 1 ms to a forward.

These are from before E14, which made forwards at 262,000 tokens 10% (1 row) to
17% (16 rows) faster; its table in [EXPERIMENTS.md](EXPERIMENTS.md) goes to
1,000,000 tokens.

## Long prompts, served

`tools/check_serving.py long`, with drafting, measured before E8. A question after the first reuses
the text from the prompt cache:

| Prompt | Read | First answer after | Later answers after |
| ---: | ---: | ---: | ---: |
| 64,016 tokens | 568 tok/s | 115 s | 2 to 6 s |
| 249,445 tokens | 369 tok/s | 11 min 17 s | 8 to 14 s |

Answers are short, and decode at 28 to 46 tok/s at 64,016 tokens and 20 to 44 at
249,445.

## GGUF models

`muse_glimmer_gpu_probe`, without drafting, December 21, 2026, on Unsloth's
`Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf` (15.67 GB, mixed `Q4_K`/`Q5_K`/`IQ3_S`/`Q6_K`/`IQ4_XS`)
and `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` (15.69 GB, `Q4_K`).

| Model | Depth | Prefill, 2,048 tokens | Decode | 8 tokens | 16 tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| `UD-IQ4_XS` | 0 | 450.9 tok/s | 73.8 ms (13.55 tok/s) | 76.1 ms | 78.7 ms |
| `UD-IQ4_XS` | 16,384 | 415.4 tok/s | 76.1 ms (13.14 tok/s) | 78.6 ms | 82.7 ms |
| `UD-IQ4_XS` | 32,768 | 381.9 tok/s | 76.7 ms (13.03 tok/s) | 80.0 ms | 85.1 ms |
| `UD-Q4_K_XL` | 0 | 438.9 tok/s | 74.2 ms (13.47 tok/s) | 76.1 ms | 78.7 ms |

E27, December 23, 2026, made prefill at depth 0 faster by 16% (`UD-Q4_K_XL`, 510
tok/s), 13% (`UD-IQ4_XS`, 491 tok/s) and 1% (INT4), and decoding with `UD-Q4_K_XL`
by 6% (70.4 ms). The table is from before it. Upload now takes 1.1 to 1.3 s.

Upload took 0.8 to 1.0 s. `UD-IQ4_XS` was faster than `UD-Q4_K_XL` and within
12% of Meta's INT4 safetensors (`65.1 ms`) while achieving lower perplexity
([QUALITY.md](QUALITY.md#gguf-models-ud-iq4_xs-and-ud-q4_k_xl)).

## llama.cpp

`e922afc6e` (ROCm) with Meta's INT4 GGUF and DFlash drafter, December 18, 2026.
Its prompts are not those of the table above.

| Depth | Prefill | Decode |
| ---: | ---: | ---: |
| 0 | 464 tok/s | 14.07 tok/s |
| 16,384 | 419 tok/s | 13.86 tok/s |
| 32,768 | 366 tok/s | 13.65 tok/s |

With the drafter: 39.7 to 49.6 tok/s for code, 49.0 for maths, 15 to 24 for
prose.

## Images

`muse_glimmer_vision_probe MODEL IMAGE time`, after the first image. That one
also uploads the weights, 0.7 s.

| Image | Resized | Tokens | Prepare | Encode |
| --- | --- | ---: | ---: | ---: |
| 512 × 384 | 532 × 392 | 266 | 4 ms | 148 ms |
| 1210 × 845 | 1204 × 840 | 1,290 | 19 ms | 777 ms |
| 1920 × 1080 | 1932 × 1092 | 2,691 | 44 ms | 1,911 ms |
| 4000 × 3000 | 2044 × 1540 | 4,015 | 220 ms | 3,418 ms |

## Startup

Before E8, with the files already in memory: 1.5 s; 8.2 s with `--cache-disk`, which hashes
the weights, and 9.0 s with the drafter as well.
Grouping the weights by rows has since added about 0.4 s.
