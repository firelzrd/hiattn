# Muse Glimmer 1.5 30B on vLLM, 2x RTX 3090: Meta's INT4 weights served exactly

**Status: working recipe (2026-12-18), tuned the same night.** Meta's Muse Glimmer 1.5 30B served by vLLM with tensor
parallelism on two RTX 3090 24 GB cards, using **Meta's own fractional_q4 INT4 checkpoint as shipped, no
re-quantization**. We wrote a small vLLM quantization plugin, `glimmer_q4` (Triton kernels), because none of vLLM's
4-bit paths can read Meta's fractional zero points. Default mode runs the recipe Meta trained with: INT4 weights and
per-token INT8 activations on the INT8 tensor cores. Vision, tool calling, reasoning and the DFlash-2 drafter all work.
`scripts/start.sh` has four tiers (below); the default is `fast`.

**Default tier (`fast`), one request at a time:** 553 tok/s on code, 524 on tool calls, 129 on prose (suite medians,
reasoning tokens included), first token in about 0.12 s for short prompts. **16 streams:** 854 tok/s aggregate on code
through the chat endpoint. **KV pool:** 1,683,882 tokens, 6.42 full 262,144-token requests. **Long prompts:** 103,053
tokens in 65.7 s, 205,842 tokens in 194.2 s. **27 of 28** suite prompts passed their checks.

**Fixed in the tuning pass:** the first release spent about 1 s of API-server CPU on every `/v1/chat/completions`
request before its first token, one request at a time, so 8 chat requests sent at once waited 8.6 s. The Muse parser
setup was being rebuilt for every request; with it cached, 8 chat requests at once get their first token in 0.51 s.
Details in section 2.

![Tiers: KV pool vs speed](charts/tiers.png)

Unofficial community recipe. Not affiliated with Meta or the vLLM project. No weights in this repo. Earlier
llama.cpp recipe for the same model and box: [Muse-Glimmer-1.5-30B-2x-RTX3090](https://github.com/tonyd2wild/Muse-Glimmer-1.5-30B-2x-RTX3090).

## HIA for long contexts (this branch)

This branch adds [HIA](https://github.com/firelzrd/hiattn), a training-free sparse attention. It is on by default in the `fast` tier.
At 1,039k tokens a generation step takes 27.1 ms instead of 67.8, and the prompt is read 2.8 times as fast. With
`HIA=0 ./scripts/start.sh` the server is the one described below, where all measurements are without HIA. See [docs/HIA.md](docs/HIA.md).

With it a part of the KV cache is in RAM, 9 GiB per GPU (`HIA_RAM`). When that is full, too, long conversations go down to 4 bits and then to summaries
instead of being lost as a whole, and whoever goes back in a conversation does not wait for the whole text again. A request can have its KV cache written to
files and read back by name. `WEIGHTS=q8` and `WEIGHTS=q6` run the weights of a GGUF file. The edition for everyday use, with trees of drafts and faster copies
between RAM and VRAM, is the branch [`hia-vllm-plus`](https://github.com/firelzrd/hiattn/tree/hia-vllm-plus).

## Pick your tier

`TIER=<name> ./scripts/start.sh`. A tier only sets defaults: any knob you set yourself (`KV`, `ATTN_BACKEND`, `UTIL`,
`CG_SIZES`, `PATCHES`) wins over it.

| | `fast` (default) | `max-context` | `prefill` | `original` (before) |
|---|---|---|---|---|
| KV cache | int8, per token and head | int4, per token and head | bf16 | bf16 |
| Attention backend | `TRITON_ATTN` | `TRITON_ATTN` | `FLASH_ATTN` (1) | vLLM's pick |
| `UTIL`, CUDA graph sizes | 0.96, trimmed | 0.96, trimmed | 0.96, trimmed | 0.92, vLLM default |
| KV pool, tokens | **1,683,882** | **3,133,785** | 1,032,204 | 745,307 |
| Full 262,144-token requests that fit | 6.42x | 11.95x | 3.94x | 2.84x |
| Code, C1 / C16, tok/s aggregate | 280 (2) / **854** | 304 (2) / 800 | 387 / 844 | 169 / 378 |
| Prose, C1 / C16, tok/s aggregate | 116 / 281 | 102 / 237 (2) | 152 / 306 | 124 / 194 |
| Chat, first token, 1 / 8 requests at once | 0.09 / 0.51 s | 0.10 / 0.58 s | 0.09 / 0.51 s | 1.24 / 8.57 s |
| Chat with tools, first token, 8 at once | 0.66 s | 2.02 s | 0.51 s | 7.80 s |
| 100K-token prompt, first token | 65.7 s | 68.9 s | **48.1 s** | 63.6 s |
| 200K-token prompt, first token | 194.2 s | 196.7 s | not measured | not measured |
| Prompt suite | 27/28 | 27/28 | 27/28 | 26/28 |
| Needles found | 6/6 (8K to 200K) | 6/6 (8K to 200K) | 4/4 (8K to 100K) | 4/4 (8K to 100K) |
| `docker run` to ready (one boot) | 79 s | 137 s | 137 s | 149 s |

All numbers 2026-12-18, one run each, same box and GPUs, through `/v1/chat/completions` (`bench/sweep.py --api chat`,
`bench/ttft_probe.py`, `bench/suite.py`). `original` is the first release as published (stock vLLM files, first-release
kernels); the other three ran the tuned code. Raw JSON: `results/tiers/` and, for `original`, `results/`. Section 1 has
every point.

1. The `prefill` run passed no `--attention-backend`, so vLLM picked one; that run's log does not record the pick. The
   first-release boot on the same image with bf16 KV logged `Using FlashAttention version 2`, so the pick was most
   likely FlashAttention. `TIER=prefill` now asks for `FLASH_ATTN` explicitly; that exact command line has not been
   benchmarked on its own.
2. Other clients were sending requests during that run (1,730, 487 and 308 tokens generated by others,
   `other_traffic_gen_tokens` in the JSON), which pulls the aggregate down.

**Which tier:**

- **`fast` (default): agents, tool calls, many chats at once.** 2.26x the first release's KV pool with the highest code
  throughput at 16 streams in these runs (854 tok/s, 0.71 s to first token; `prefill` 844) and tool requests that stay quick under load (8 at once:
  0.66 s to first token, vs 2.02 s on `max-context`). This is what we run in production.
- **`max-context`: many long conversations at once, or huge documents kept in the prefix cache.** 11.95 full-length
  requests fit and every needle up to 200K was found, but it is slower: C16 code 800 vs 854 tok/s, 8 tool requests at
  once 2.02 s vs 0.66 s, and code at one request at a time 338 vs 553 tok/s (suite median).
- **`prefill`: single long-document jobs.** bf16 KV fills fastest: a 100K-token prompt in 48.1 s (2,146 tok/s) vs 65.7 s
  (1,568 tok/s) on `fast`. Its pool is the smallest of the three tuned tiers (3.94 full-length requests). On short
  requests it measured close to `fast` (ahead on prose and on 8 tool requests at once, behind on code in the suite);
  with one run per point, the gap that matters is the KV pool vs long-prompt speed.
- **`original`:** the first release's flags with stock vLLM files, for comparison and rollback.

| | This recipe (`scripts/start.sh`, default tier `fast`) |
|---|---|
| GPUs | 2x RTX 3090 24 GB, tensor parallel 2, NVLink pair, 240 W limit |
| Weights | Meta `Muse-Glimmer-1.5-30B-INT4` (fractional_q4, group 256) as shipped, vision tower in bf16 |
| Drafter | Meta `Muse-Glimmer-1.5-30B-INT4-assistant` (DFlash-2), 15 draft tokens per step, bf16 KV |
| Activations | INT8 per token (Meta's trained recipe, default) or bf16 (`ACT=a16`) |
| KV cache | int8 per token and head, Triton attention backend (int4 or bf16 by tier) |
| KV pool | 1,683,882 tokens (6.42x a full 262,144-token request), up to 16 sequences; 745,307 to 3,133,785 by tier |
| Context | 262,144 tokens per request, up to 4 images per prompt |
| VRAM | up to 22.6 of 23.6 GiB per card (`UTIL=0.96`; `original`: 0.92) |
| Startup | 79 s from `docker run` to ready (`fast`, one boot); 137-149 s for the other tiers |

## 1. Results

All numbers from 2026-12-18, Meta's sampling (temperature 1.0, top_p 0.95, top_k 64), streaming, measured at the
client. Throughput counts every completion token including the model's reasoning, divided by the time from the first
to the last token. The tier runs come first; the rest of the section is the first release in full.

### Tier runs (tuned code; raw JSON in `results/tiers/`)

The first-release runs had the server to themselves; some tier runs did not. Where other clients generated tokens
during a measurement, the JSON says so (`other_traffic_gen_tokens`) and the cell is marked `*`.

**Concurrency sweep, chat endpoint** (`bench/sweep.py --api chat`; aggregate tok/s, median time to first token in
brackets; closed loop, 20 s per code point and 25 s per prose point, `prefill` 15 s and 20 s; no errors in any run):

| Workload | Streams | `fast` | `max-context` | `prefill` | `original` |
|---|---|---|---|---|---|
| code | C1 | 280 (0.15 s) * | 304 (0.16 s) * | 387 (0.15 s) | 169 (1.31 s) |
| code | C2 | 487 (0.20 s) | 201 (0.27 s) * | 479 (0.20 s) | 296 (1.48 s) |
| code | C4 | 733 (0.24 s) | 692 (0.25 s) | 764 (0.23 s) | 356 (2.59 s) |
| code | C8 | 732 (0.45 s) | 708 (0.52 s) | 712 (0.41 s) | 365 (7.02 s) |
| code | C16 | 854 (0.71 s) | 800 (0.80 s) | 844 (0.86 s) | 378 (12.30 s) |
| prose | C1 | 116 (0.14 s) | 102 (0.15 s) | 152 (0.14 s) | 124 (1.33 s) |
| prose | C2 | 151 (0.20 s) | 166 (0.21 s) | 190 (0.20 s) | 120 (2.25 s) |
| prose | C4 | 239 (0.24 s) | 260 (0.25 s) | 277 (0.23 s) | 173 (2.99 s) |
| prose | C8 | 246 (0.48 s) | 218 (0.50 s) | 238 (0.70 s) | 161 (8.05 s) |
| prose | C16 | 281 (1.33 s) | 237 (1.35 s) * | 306 (1.29 s) | 194 (15.38 s) |

With the chat-endpoint stall gone, chat numbers now match or beat what the first release reached only with token ids
(code C16: 651 tok/s, below), except two `max-context` cells that had other traffic.

**Long prompts** (`bench/suite.py`; time to first token, prompt processing rate in brackets):

| Prompt | `fast` | `max-context` | `prefill` | `original` |
|---|---|---|---|---|
| 8K fresh | 3.4 s (2,461 tok/s) | 3.7 s (2,288 tok/s) | 3.1 s (2,690 tok/s) | 5.3 s (1,590 tok/s) |
| 32K fresh | 15.4 s (2,163 tok/s) | 16.4 s (2,024 tok/s) | 13.0 s (2,556 tok/s) | 18.6 s (1,780 tok/s) |
| 100K fresh | 65.7 s (1,568 tok/s) | 68.9 s (1,496 tok/s) | 48.1 s (2,146 tok/s) | 63.6 s (1,621 tok/s) |
| 100K follow-up (cached prefix) | 66.65 s (0 cached) | 0.69 s (102,720 cached) | 0.39 s (102,912 cached) | 1.53 s (102,912 cached) |
| 200K fresh | 194.2 s (1,060 tok/s) | 196.7 s (1,048 tok/s) | not measured | not measured |
| 200K follow-up (cached prefix) | 1.16 s (205,632 cached) | 1.56 s (205,440 cached) | not measured | not measured |

Every needle was found in every run. The `fast` run's 100K follow-up missed the prefix cache (0 cached tokens; we have
not found out why yet), while its 200K follow-up hit it. The 200K runs had a little other traffic (43-345 tokens).

**Prompt suite, one request at a time** (`bench/suite.py`; pass, median throughput, median time to first token):

| Category | `fast` | `max-context` | `prefill` | `original` |
|---|---|---|---|---|
| Code | 3/3, 553 tok/s, 0.12 s | 3/3, 338 tok/s, 0.13 s | 3/3, 393 tok/s, 0.12 s | 3/3, 415 tok/s, 1.21 s |
| Tool call | 3/3, 524 tok/s, 0.30 s | 3/3, 417 tok/s, 0.43 s | 3/3, 476 tok/s, 0.29 s | 3/3, 495 tok/s, 1.26 s |
| Math | 3/3, 304 tok/s, 0.12 s | 3/3, 285 tok/s, 0.14 s | 3/3, 338 tok/s, 0.12 s | 3/3, 272 tok/s, 1.21 s |
| SQL | 3/3, 301 tok/s, 0.16 s | 3/3, 310 tok/s, 0.18 s | 3/3, 299 tok/s, 0.15 s | 3/3, 262 tok/s, 1.14 s |
| Image (vision) | 3/3, 338 tok/s, 0.50 s | 3/3, 282 tok/s, 0.54 s | 3/3, 311 tok/s, 0.52 s | 3/3, 280 tok/s, 1.71 s |
| JSON | 2/3, 231 tok/s, 0.14 s | 2/3, 216 tok/s, 0.16 s | 2/3, 258 tok/s, 0.13 s | 2/3, 201 tok/s, 1.34 s |
| Prose | 3/3, 129 tok/s, 0.12 s | 3/3, 125 tok/s, 0.14 s | 3/3, 170 tok/s, 0.12 s | 3/3, 109 tok/s, 1.21 s |
| Narrative | 3/3, 143 tok/s, 0.12 s | 3/3, 135 tok/s, 0.14 s | 3/3, 214 tok/s, 0.12 s | 2/3, 91 tok/s, 1.27 s |

The one miss in every tuned tier is the strict `json_schema` prompt (structured outputs are still not enforced, see
Known quirks). The 300-word story that hit `max_tokens` in the first release finished within 2,048 tokens in these runs;
that is sampling, not a fix. Single-request throughput follows the drafter, and acceptance moves between runs (code:
66% median on `fast`, 47% on `max-context` and `prefill`), so read small gaps with care.

**First token, short prompts** (`bench/ttft_probe.py`, median seconds; `original` = first release):

| Request | `fast` | `max-context` | `prefill` | `original` |
|---|---|---|---|---|
| token ids, 1 / 8 at once | 0.118 / 0.499 | 0.096 / 0.544 | 0.138 / 0.498 | 0.123 / 0.712 |
| chat, 1 / 8 at once | 0.092 / 0.509 | 0.098 / 0.578 | 0.089 / 0.506 | 1.243 / 8.568 |
| chat with tools, 1 / 8 at once | 0.257 / 0.663 | 0.273 / 2.020 | 0.252 / 0.506 | 1.435 / 7.801 |

### First release (`TIER=original`): everything below in this section

Measured before the tuning pass with the first release's code and flags. The server was otherwise idle during these
runs (checked from vLLM's `/metrics`). Raw JSON in `results/`.

![Throughput by concurrent requests](charts/concurrency_c1_c16.png)

![Prompt suite](charts/prompt_suite.png)

### Prompt suite, one request at a time (`bench/suite.py`)

Each answer is checked: code is run against tests, SQL is run on a SQLite database and its result compared with a
reference query, JSON must parse with the right values, tool calls must name the right tool and arguments, vision
answers must contain the right counts and totals, word and line counts for writing tasks. `reasoning_effort` `low`
(one math prompt `medium`), `max_tokens` 2,048 (4,096 for `medium`).

| Category | Pass | Time to first token, median | Throughput, median | Reasoning tokens, median | Completion tokens, median | Draft acceptance, median |
|---|---|---|---|---|---|---|
| Code | 3/3 | 1.21 s | 415 tok/s | 24 | 139 | 64% |
| Prose | 3/3 | 1.21 s | 109 tok/s | 242 | 877 | 13% |
| Math | 3/3 | 1.21 s | 272 tok/s | 147 | 261 | 41% |
| JSON | 2/3 | 1.34 s | 201 tok/s | 52 | 156 | 29% |
| Narrative | 2/3 | 1.27 s | 91 tok/s | 252 | 577 | 10% |
| SQL | 3/3 | 1.14 s | 262 tok/s | 95 | 147 | 40% |
| Tool call | 3/3 | 1.26 s | 495 tok/s | 11 | 94 | 68% |
| Image (vision) | 3/3 | 1.71 s | 280 tok/s | 196 | 294 | 47% |

<details><summary>Every prompt</summary>

| Prompt | Category | Check | TTFT | Throughput | Reasoning / completion tokens | Draft acc. |
|---|---|---|---|---|---|---|
| merge_intervals | Code | pass: runs, tests pass | 1.22 s | 381 tok/s | 14 / 115 | 57% |
| lru_cache | Code | pass: runs, tests pass | 1.21 s | 415 tok/s | 31 / 160 | 64% |
| roman_to_int | Code | pass: runs, tests pass | 1.18 s | 458 tok/s | 24 / 139 | 65% |
| tcp_350w | Prose | pass: 423 words | 1.18 s | 102 tok/s | 242 / 877 | 13% |
| product_150w | Prose | pass: 161 words | 1.27 s | 175 tok/s | 684 / 913 | 26% |
| three_bullets | Prose | pass: 3 bullets only | 1.21 s | 109 tok/s | 29 / 150 | 13% |
| count_3_or_5 | Math | pass: ANSWER 401 | 1.21 s | 273 tok/s | 147 / 261 | 43% |
| train_arrival | Math | pass: ANSWER 13:25 | 1.26 s | 272 tok/s | 71 / 136 | 41% |
| count_6_15_35 (medium) | Math | pass: ANSWER 881 | 1.21 s | 224 tok/s | 816 / 1064 | 36% |
| json_schema order | JSON | **FAIL**: not JSON: answered in markdown (json_schema was not enforced) | 2.15 s | 201 tok/s | 52 / 156 | 29% |
| json_object person | JSON | pass: parses, values right | 1.34 s | 355 tok/s | 46 / 69 | 50% |
| prompt-only JSON array | JSON | pass: parses: ['Jupiter', 'Saturn', 'Uranus'] | 1.25 s | 166 tok/s | 106 / 162 | 24% |
| story_300w | Narrative | **FAIL**: cut off at max_tokens (2048 tokens, 1704 of them reasoning) | 1.30 s | 161 tok/s | 1704 / 2048 | 24% |
| continue_200w | Narrative | pass: 310 words | 1.27 s | 78 tok/s | 200 / 577 | 8% |
| poem_4_lines | Narrative | pass: 4 lines | 1.24 s | 91 tok/s | 252 / 306 | 10% |
| revenue_by_city | SQL | pass: valid SQL, result matches | 1.29 s | 262 tok/s | 95 / 147 | 40% |
| repeat_buyers_2026 | SQL | pass: valid SQL, result matches | 1.13 s | 261 tok/s | 139 / 205 | 40% |
| top_product_units | SQL | pass: valid SQL, result matches | 1.14 s | 370 tok/s | 74 / 114 | 56% |
| single get_weather | Tool call | pass: [["get_weather", {"city": "Atlanta", "unit": "f"}]] | 1.28 s | 251 tok/s | 14 / 94 | 38% |
| pick calculator of 5 | Tool call | pass: [["calculator", {"expression": "48213 * 977"}]] | 1.23 s | 532 tok/s | 4 / 78 | 68% |
| parallel 3 cities | Tool call | pass: [["get_weather", {"city": "Atlanta"}], ["get_weather", {"city": "Chica | 1.26 s | 495 tok/s | 11 / 173 | 77% |
| count shapes | Image (vision) | pass: red circles=7, blue squares=4, green triangles=2 | 1.88 s | 220 tok/s | 196 / 220 | 35% |
| receipt to JSON | Image (vision) | pass: total 203.09, 4 items | 1.71 s | 280 tok/s | 204 / 380 | 47% |
| receipt math check | Image (vision) | pass: subtotal + tax numbers present | 1.28 s | 332 tok/s | 166 / 294 | 57% |

</details>

- **The two fails are real and worth knowing.** `response_format: json_schema` (strict) was **not enforced**: the model answered in markdown (the quirk checks below reproduce it). The 300-word story at `low` used 1,704 reasoning tokens and hit `max_tokens` 2,048 mid-story: budget 4,096+ for creative writing even at `low`.
- **Throughput follows the drafter.** DFlash-2 drafts 15 tokens per step. Code and tool calls accept about two thirds of them (median 64% / 68%) and run at 415-495 tok/s; prose and stories accept 10-13% and run at 91-109 tok/s.
- Time to first token is ~1.2 s for every short prompt. Prompt processing itself is fast (0.12 s for these); the rest is the chat-endpoint overhead described under the concurrency sweep.

### Long prompts: time to first token

![Long prompts](charts/long_context_ttft.png)

| Prompt | Prompt tokens | Time to first token | Prompt processing | Cached tokens reused | Needle |
|---|---|---|---|---|---|
| 8K fresh | 8,426 | 5.3 s | 1,590 tok/s | 0 | found (864307) |
| 32K fresh | 33,141 | 18.6 s | 1,780 tok/s | 0 | found (355180) |
| 100K fresh | 103,036 | 63.6 s | 1,621 tok/s | 0 | found (267105) |
| 100K follow-up (cached prefix) | 103,036 | 1.5 s | n/a (cached) | 102,912 | found (Willow) |

Each prompt is filler text with a "vault code" hidden a third of the way in and a unique tag at the very start, so no
cached prefix can be reused. The follow-up sends the same 100K document with a different question (the "meeting room"
hidden two thirds in): vLLM's prefix cache reuses 102,912 of its tokens. All needles were found.

### Concurrency sweep, C1 to C16 (`bench/sweep.py`)

Closed loop: N streams each send requests back to back for 20 s (code), 25 s (prose) or 15 s (tool); requests running
at the end finish. Every request has a unique tag at the start of its prompt, so no request reuses another's cache.
Aggregate = all completion tokens / wall time; per stream = median over requests.

**Engine path** (prompts rendered with the chat template and sent as token ids to `/v1/completions`, `--api completions`):

| Workload | Streams | Requests | Aggregate | Per stream, median | Per stream, min | TTFT median | TTFT p90 | Draft acc. | Errors |
|---|---|---|---|---|---|---|---|---|---|
| code | C1 | 10 | **275** tok/s | 315 tok/s | 246 | 0.15 s | 0.17 s | 49% | 0 |
| code | C2 | 19 | **441** tok/s | 263 tok/s | 201 | 0.20 s | 0.29 s | 57% | 0 |
| code | C4 | 23 | **534** tok/s | 154 tok/s | 120 | 0.26 s | 0.48 s | 57% | 0 |
| code | C8 | 28 | **593** tok/s | 89 tok/s | 70 | 0.52 s | 0.89 s | 57% | 0 |
| code | C16 | 32 | **651** tok/s | 53 tok/s | 38 | 0.80 s | 1.64 s | 54% | 0 |
| prose | C1 | 4 | **91** tok/s | 93 tok/s | 87 | 0.16 s | 0.16 s | 11% | 0 |
| prose | C2 | 6 | **133** tok/s | 72 tok/s | 69 | 0.20 s | 0.26 s | 12% | 0 |
| prose | C4 | 8 | **167** tok/s | 43 tok/s | 41 | 0.26 s | 0.48 s | 12% | 0 |
| prose | C8 | 10 | **180** tok/s | 27 tok/s | 23 | 0.84 s | 0.84 s | 11% | 0 |
| prose | C16 | 16 | **240** tok/s | 16 tok/s | 15 | 1.53 s | 1.53 s | 13% | 0 |

**Chat endpoint** (`/v1/chat/completions`, what OpenAI clients use today):

| Workload | Streams | Requests | Aggregate | Per stream, median | Per stream, min | TTFT median | TTFT p90 | Draft acc. | Errors |
|---|---|---|---|---|---|---|---|---|---|
| code | C1 | 6 | **169** tok/s | 291 tok/s | 234 | 1.31 s | 1.35 s | 46% | 0 |
| code | C2 | 12 | **296** tok/s | 301 tok/s | 195 | 1.48 s | 2.29 s | 54% | 0 |
| code | C4 | 15 | **356** tok/s | 211 tok/s | 124 | 2.59 s | 4.56 s | 56% | 0 |
| code | C8 | 20 | **365** tok/s | 120 tok/s | 80 | 7.02 s | 9.06 s | 52% | 0 |
| code | C16 | 23 | **378** tok/s | 79 tok/s | 50 | 12.30 s | 18.29 s | 54% | 0 |
| prose | C1 | 3 | **124** tok/s | 126 tok/s | 93 | 1.33 s | 1.35 s | 21% | 0 |
| prose | C2 | 6 | **120** tok/s | 76 tok/s | 73 | 2.25 s | 2.44 s | 12% | 0 |
| prose | C4 | 8 | **173** tok/s | 47 tok/s | 43 | 2.99 s | 4.71 s | 15% | 0 |
| prose | C8 | 8 | **161** tok/s | 29 tok/s | 27 | 8.05 s | 9.31 s | 12% | 0 |
| prose | C16 | 16 | **194** tok/s | 17 tok/s | 15 | 15.38 s | 18.50 s | 13% | 0 |
| tool | C1 | 10 | **58** tok/s | 340 tok/s | 258 | 1.27 s | 1.36 s | 50% | 0 |
| tool | C2 | 14 | **80** tok/s | 122 tok/s | 112 | 1.49 s | 2.24 s | 48% | 0 |
| tool | C4 | 16 | **77** tok/s | 159 tok/s | 67 | 4.12 s | 4.87 s | 52% | 0 |
| tool | C8 | 16 | **79** tok/s | 200 tok/s | 48 | 8.59 s | 8.76 s | 53% | 0 |
| tool | C16 | 23 | **76** tok/s | 58 tok/s | 34 | 14.16 s | 20.36 s | 48% | 0 |

**Reading it:**

- **The engine scales on code:** 275 tok/s aggregate at C1 to 651 at C16, with time to first token 0.8 s at C16 and no errors. Per stream drops as streams are added: the two GPUs are shared, and every step verifies 16 tokens per sequence (15 drafted + 1).
- **Prose is the slow case at every concurrency:** 91 tok/s at C1, 240 aggregate at C16, about a third of code. The drafter rarely guesses prose (acceptance 11-13%), so most of the 15 drafted tokens per step are verified and thrown away. For prose-heavy traffic a smaller `SPEC_K` may do better; we have not measured that yet.
- **The chat endpoint was the bottleneck under load.** A single chat request waits 1.24 s for its first chunk (1.44 s with a tool definition); the same prompt as token ids to `/v1/completions` waits 0.12 s. Send 8 at once and all 8 chat requests wait 8.2-8.7 s, while 8 token-id requests start in 0.13-0.71 s (`bench/ttft_probe.py`, `results/ttft_probe.json`). So each chat request costs about 1 s of API-server CPU, done one request at a time while other streams wait. That is why chat time to first token grows by about 1 s per stream (C16 code: 12.3 s median) and why tool calls, which are short, stay at ~79 tok/s aggregate from C2 to C16. Rendering the chat template alone takes 2 ms (`/tokenize`), so the cost is elsewhere in the chat request path. **Fixed in the tuning pass:** the cost was the Muse parser setup being rebuilt for every chat request (section 2,
"Chat-endpoint parser cache"); the tier runs above show chat matching the token-id path.

![Chat endpoint vs token ids](charts/chat_vs_token_ids.png)

### Same box, earlier llama.cpp recipe (engine comparison)

![vLLM vs llama.cpp](charts/engine_vllm_vs_llamacpp.png)

| Single request, same prompts and sampling | vLLM + glimmer_q4 | llama.cpp Q4_K |
|---|---|---|
| Prompt processing, 46K-token prompt | **1,774 tok/s** (26.0 s to first token) | 1,689 tok/s |
| Code (LRU cache + tests, `low`) | **243.5 tok/s** | 231 tok/s |
| Tool call (`low`) | **342.9 tok/s** | 259 tok/s |

vLLM numbers from `bench/vbench.py` (`results/window/`), which runs the llama.cpp recipe's `bench.py` workloads, right
after the switch. Both engines used Meta's DFlash-2 drafter. Under concurrency the two are not directly comparable
(llama.cpp: 8 slots sharing a 1M-token pool with 4-bit global KV; vLLM: 16 sequences, bf16 KV).

## 2. How it works

### The problem: a fractional zero point

Meta ships the 30B language model quantization-aware trained to INT4 in a format called **fractional_q4**
(`packed_quant_config.json` in the model repo). Per linear layer:

| tensor | dtype | shape |
|---|---|---|
| `weight_packed` | uint8, two 4-bit codes per byte (low nibble = even column) | `[N, K/2]` |
| `weight_scale` | fp16, one per 256 columns | `[N, K/256]` |
| `weight_offset` | fp16, one per 256 columns, **a fractional zero point** | `[N, K/256]` |

and the trained bf16 weight is, computed in fp32 and rounded once:

```
W = bf16( (q + offset) * scale )      q in 0..15
```

Meta's notes say every module dequantizes this way bit for bit to the trained bf16 values. The catch is `offset`: it
is `fp16(low / scale)`, a non-integer (for example -7.43). vLLM's 4-bit paths (GPTQ, AWQ and their Marlin kernels)
store integer zero points or a symmetric grid. Rounding the offsets to integers changes every weight, and converting
to another 4-bit grid throws away the exactness the model was trained for. Meta's `config.json` even names
`fractional_q4` on purpose so loaders stop instead of misreading the packed tensors.

### glimmer_q4: our vLLM plugin

`overlay/glimmer_q4/` is a vLLM general plugin (entry point in `overlay/glimmer_q4-0.1.dist-info`) that registers the
quantization method `glimmer_q4` and one custom op. It is mounted into the stock vLLM image. The plugin does not
modify vLLM; the tuning pass added three small patched vLLM files, mounted separately (below).

- **Load:** the checkpoint bytes are read as they are. Each layer is re-ordered once (a pure bit permutation into
  K-contiguous 128-column chunks, so each kernel step reads one 64-byte run per row). Round trip checked
  bit-identical. Codes stay 4-bit in VRAM: weights, vision tower and drafter take about 10.5 GiB per card.
- **A16 path (W4A16, `ACT=a16`):** the Triton kernel rebuilds each weight with Meta's formula in fp32, in the same
  order (an add, then a multiply, no FMA), rounds once to bf16 (round to nearest even, `cvt.rn.bf16` in the PTX) and
  feeds the tensor cores. The weight the matmul sees is **bit-identical to Meta's trained bf16 weight**; fp32
  accumulation.
- **A8 path (default, `ACT=a8`): Meta's trained recipe.** Meta trained with INT8 activations ("INT4w / INT8a" in
  `qat_quantization_spec.json`): `scale = fp16(max(amax / 127, 2^-24))` per token, round to nearest even, clamp to
  +-127. We quantize exactly that way, run the int8 x uint4 dot per 256-group on the INT8 tensor cores in int32
  (exact), then apply the group in fp32: `y = sa * sum_g s_g * (sum_k a_k q_k + off_g * sum_k a_k)`, which is
  `(q + offset) * scale` on the fractional grid. Under tensor parallelism the row-parallel layers (`o_proj`,
  `down_proj`) only see half of each row, so their per-token `amax` is all-gathered across the two GPUs and the INT8
  scale is the full-row scale the model was trained with (`GLOBAL_AMAX=1`).
- **lm_head** runs through the same kernels; the **input embedding** is an exact row gather plus Meta's formula.
- **Vision tower** (post-training quantized by Meta: int4 affine and int8 symmetric, group 32) is dequantized once to
  bf16 by `convert.py` with Meta's formulas, bit-identical, and served unquantized.
- **DFlash-2 drafter** (Meta's INT4 assistant, also fractional_q4) runs through the same plugin in A16 mode and shares
  the target's embedding and lm_head.
- **KV cache** depends on the tier: int8 per token and head (`fast`, default), int4 per token and head
  (`max-context`) or bf16 (`prefill`, `original`). The pinned vLLM image has `int8_per_token_head` and
  `int4_per_token_head` KV formats (one scale per token and KV head); we run both with the Triton attention backend.
  Meta's recipe trained a 4-bit KV cache on the 13 global layers. vLLM's int4 format is not necessarily the same
  4-bit format, and `--kv-cache-dtype` applies it to all 52 layers, so our evidence that it holds up is measured, not
  by construction: 27/28 suite prompts and every needle up to 200K tokens on both int8 and int4. The drafter keeps a
  bf16 KV cache in every tier. `KV=fp8` also exists; we have not measured it on this build.

`convert.py` does the one-time prep: it **hard-links** Meta's language-model and drafter shards unchanged (zero extra
disk), writes the dequantized vision tower as one new bf16 shard (+3.8 GB), points `config.json` at `glimmer_q4`, and
validates everything.

The model file `overlay/muse_glimmer.py` is from vLLM [PR #75696](https://github.com/vllm-project/vllm/pull/75696)
(head `9a768a0`, still open when we built), plus a backport of three small processor helpers the pinned image lacks.
The Muse tool and reasoning parsers ship in the image.

### A8 or A16?

| | `ACT=a8` (default) | `ACT=a16` |
|---|---|---|
| Activations | INT8 per token, Meta's formula (what the model was trained with) | bf16 |
| Weights | Meta's fractional grid, fp32 group math | bit-identical to Meta's trained bf16 weights |
| Linear-layer prefill (kernel microbench, one card) | **2,761 tok/s** (first release: 2,425) | 1,795 tok/s (first release: 1,777) |
| Use it for | serving (trained setup, faster prefill) | a bf16-activation reference, debugging |

`ACT=auto` uses A8 for batches of at least `A8_MIN_M` tokens (prefill) and A16 below that.

### Exactness checks

| Check | Result |
|---|---|
| `convert.py` validation, target | 418 language-model modules: max abs diff **0** vs Meta's formula, shard bytes identical (hard links), repack round trip OK; 300 vision modules **bit-identical**; every other tensor byte-identical |
| `convert.py` validation, drafter | 36 modules: max abs diff **0** |
| `tests/test_kernels_cpu.py` (Triton interpreter, real checkpoint rows) | in-kernel dequant **bit-exact** on 14 tensor windows (every layer type, embedding, lm_head, drafter `fc`); A16 GEMM relative error 2-6e-7 vs fp64 (fp32 summation order only); INT8 activation quant **bit-exact** incl. zero rows and fp16 max; A8 GEMM 1-3e-7 vs the fp64 reference |
| `tests/test_vllm_layers_cpu.py` | simulated TP2 ranks 0 and 1 loaded through vLLM's own weight loaders (qkv, output gate, o_proj, gate_up, down, lm_head, embedding, drafter): **every shard bit-exact** |
| `tests/test_model_meta_cpu.py` | full model built with the right quant method on every layer; all 1,604 parameters load from the 2,272 checkpoint tensors; drafter loaded by vLLM's DFlash loader |
| `tests/aot_sm86.py` | every production tile config compiles for sm_86 without register spills, fits shared memory, uses `cp.async` and only `cvt.rn.bf16` |
| `tests/gpu_kernel_check.py` on a real RTX 3090 | A16: **0 mismatches** vs Meta's reference (q_proj L0, o_proj L3, down_proj L51, lm_head); INT8 activation quant **exact**; A8 matches the fp64 reference to bf16 output rounding (max rel 3.9e-3 = 2^-8) |

One fix during bring-up: the A8 row-parallel `amax` all-gather has to gather on dim 0; dim -1 returned a transposed
view that tripped a torch.compile stride guard at boot.

The CPU tests and `tests/aot_sm86.py` were run on the first-release kernels. After the tuning pass only
`tests/gpu_kernel_check.py` has been re-run (same result, see item 4 below); `tests/aot_sm86.py` has been updated for the
new kernel signatures but not re-run yet.

### Tuning pass (2026-12-18): what changed and why

Five changes. Two are in our plugin and flags; three are small patches to vLLM files from the pinned image, kept as
full files in `overlay/` (mounted read-only over the image's copies when `PATCHES=1`) and as unified diffs in
`patches/` (apply with `patch -p1` inside `/usr/local/lib/python3.14/dist-packages`).

**1. KV page planning fix (`overlay/kv_cache_planning.py`): this is what makes int8 and int4 KV worth it.** Muse
Glimmer mixes 13 global-attention layers and 39 sliding-window layers, so vLLM keeps several KV layer groups. vLLM
gives every group's pages the same physical size, the largest page in the model, and a group with smaller pages
normally stores more tokens per page to fill it. With bf16 KV that divides evenly (vLLM's startup log: `kv cache group
sizes (256, 256, 256, 256, 64)`, tokens per block in each group). int8 and int4 per-token-head pages also hold their
scales, so they no longer divide the largest page evenly. For that case stock vLLM kept 64 tokens per page and padded
every page up to the largest size: about 87% of the int8 KV memory was padding, and the int8 pool came out at
**272,443 tokens**, about a quarter of bf16's 1,032,204 with the same `UTIL` and graph sizes. The fix grows the block
size by the whole-number ratio in that case too (448 tokens per block for int8, 960 for int4, capped so a
sliding-window block never exceeds the 2,048-token window) and pads only what is left over. int8 pool: **1,683,882
tokens** (6.42x a full request); int4: **3,133,785** (11.95x).

**2. Chat-endpoint parser cache (`overlay/streaming_parser_engine.py`).** For every chat request the API server built
the Muse tool and reasoning parser setup from scratch (special-token terminals, the drop table, the lexer shape, the
tool terminals). That took 173.55 ms and ran twice per request on the API server, one request at a time, so concurrent
requests queued behind each other. The setup depends only on the parser config and the tokenizer, so it is now cached
per (config, tokenizer): 0.034 ms. Chat first token, 8 requests at once: 8.57 s before, 0.51 s after.

**3. Prompt-logprob chunk (`overlay/prompt_logprob.py`).** `CHUNK_SIZE` 1024 to 128 rows: a smaller workspace for
prompt logprobs with Muse's 202,048-token vocab. Together with item 5, vLLM's reserve for transient activations went
from 3.63 GiB (1.77 GiB used at peak) to 2.47 GiB (1.37 GiB at peak) per card, which goes to the KV pool instead. We
did not measure the two changes separately.

**4. glimmer_q4 kernels (`overlay/glimmer_q4/`).** The INT8 activation quantizer now also writes the int32 sum of each
256-column group once, so the A8 GEMM stops recomputing it for every output tile (the sums are exact integers either
way); the A8 GEMM streams one 128-column chunk at a time to hold fewer registers; the tile picks for 17 to 128 tokens
per batch were retuned; and an optional Split-K path exists but is off by default because it slowed small batches
(`GLIMMER_Q4_SPLIT_K=n` turns it on). Kernel microbench on one 3090 (`scripts/kernel_check.sh`): linear-only prefill
with A8 went from 2,425 to **2,761 tok/s (+13.9%)**. The old picks had a step between 32 and 40 tokens per batch (A16
qkv: 56 us at M=32, 132 us at M=40); at M=40 and 64 the A16 GEMM is now 1.4-2.5x faster on the attention and MLP
projections, and the A8 GEMM 0.8-1.4x depending on the projection (`results/tiers/gpu_kernel_check_tuning.log` vs
`results/window/gpu_kernel_check.log`). That check ran about 10 s before the last kernel edit, which switched Split-K
off by default, so its small-batch rows may include Split-K; every server run used the final file. The bit-exactness
part of the check was unchanged: A16 0 mismatches, activation quant exact, A8 max rel 3.9e-3.

**5. Trimmed CUDA graphs.** The tuned tiers capture CUDA graphs only for batch sizes
`[1,2,4,8,16,24,32,48,64,96,128,192,256]` (`CG_SIZES`). 256 is the largest decode batch here: 16 sequences x 16 tokens
per step (15 drafted + 1). Capture went from 16 s and 1.42 GiB per card to 5-6 s and 0.54 GiB, and the freed memory
goes to the KV pool. `UTIL` went from 0.92 to 0.96 at the same time.

**Why `fast` (int8) is the default over `max-context` (int4):** higher code throughput at C4, C8 and C16 (854 vs 800
tok/s at C16), higher prose at C16 (281 vs 237), 8 tool requests at once 0.66 s vs 2.02 s to first token, faster suite
code (553 vs 338 tok/s) and tool calls (524 vs 417), and a slightly faster 100K prompt (65.7 vs 68.9 s), while still
holding 2.26x the first release's KV pool.

## 3. Run it on 2x RTX 3090

Needs: Linux, NVIDIA driver with CUDA 13 support (tested 580.196.07), docker with the NVIDIA container toolkit, two
24 GB GPUs (an NVLink pair helps; without NVLink NCCL goes through host memory), ~21 GB of disk for the model (Meta's 15 GB + 1.7 GB, plus the 3.8 GB bf16 vision shard; the converted dirs
are hard links, so keep them on the same filesystem as the download).

```bash
git clone --single-branch -b hia-vllm https://github.com/firelzrd/hiattn
cd hiattn
export MODELS=$HOME/models/muse-glimmer-1.5

# 1. Meta's checkpoints (15 GB + 1.7 GB)
hf download meta-models/Muse-Glimmer-1.5-30B-INT4 --local-dir $MODELS/INT4
hf download meta-models/Muse-Glimmer-1.5-30B-INT4-assistant --local-dir $MODELS/INT4-assistant

# 2. one-time conversion, CPU only, ~20 s, validates against Meta's formulas (exits non-zero on any difference)
./scripts/convert.sh                 # -> $MODELS/VLLM-glimmerq4 and $MODELS/VLLM-glimmerq4-assistant

# 3. optional: prove the kernels on one of your GPUs (~1 min, ~1.5 GB VRAM, also warms the Triton cache)
GPU=0 ./scripts/kernel_check.sh

# 4. serve on GPUs 0 and 1, port 8021 (default tier: fast)
GPUS=0,1 ./scripts/start.sh
python3 -I bench/suite.py --url http://localhost:8021 --only code,tool,image   # quick check

# other tiers, or see the exact docker command without running anything
TIER=max-context GPUS=0,1 ./scripts/start.sh
DRYRUN=1 TIER=prefill ./scripts/start.sh
```

Image (pinned by digest, public on Docker Hub): `vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286`
(vLLM `0.1.dev26393+gf247de72b`, PyTorch 2.14.0+cu132, Triton 3.8.0, transformers 5.24.1, Python 3.14). The plugin,
the model file and the three patched vLLM files are mounted into it; the paths in `scripts/start.sh` assume this
image's Python 3.14 layout, and the patched files only fit this image's vLLM build.

What `start.sh` runs with `HIA=0`, the other defaults (`TIER=fast`):

```bash
P=/usr/local/lib/python3.14/dist-packages
docker run -d --name muse-glimmer-vllm --restart no \
  --gpus '"device=0,1"' --ipc=host -p 8021:8000 \
  -e CUDA_VISIBLE_DEVICES=0,1 -e CUDA_DEVICE_ORDER=PCI_BUS_ID -e NCCL_P2P_LEVEL=NVL \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 -e DO_NOT_TRACK=1 \
  -e GLIMMER_Q4_ACT=a8 -e GLIMMER_Q4_A8_MIN_M=128 -e GLIMMER_Q4_GLOBAL_AMAX=1 \
  -v $MODELS/VLLM-glimmerq4:/models/model:ro \
  -v $MODELS/VLLM-glimmerq4-assistant:/models/assistant:ro \
  -v $PWD/overlay/glimmer_q4:$P/glimmer_q4:ro \
  -v $PWD/overlay/glimmer_q4-0.1.dist-info:$P/glimmer_q4-0.1.dist-info:ro \
  -v $PWD/overlay/muse_glimmer.py:$P/vllm/model_executor/models/muse_glimmer.py:ro \
  -v $PWD/overlay/streaming_parser_engine.py:$P/vllm/parser/engine/streaming_parser_engine.py:ro \
  -v $PWD/overlay/prompt_logprob.py:$P/vllm/v1/worker/gpu/sample/prompt_logprob.py:ro \
  -v $PWD/overlay/kv_cache_planning.py:$P/vllm/v1/core/kv_cache_planning.py:ro \
  -v $PWD/cache/dotcache:/root/.cache -v $PWD/cache/triton:/root/.triton \
  vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286 \
  /models/model --served-model-name muse-glimmer-1.5-30b \
  --tensor-parallel-size 2 --max-model-len 262144 --gpu-memory-utilization 0.96 \
  --max-num-seqs 16 --max-num-batched-tokens 8192 \
  --limit-mm-per-prompt '{"image":4,"video":0}' \
  --enable-auto-tool-choice --tool-call-parser muse --reasoning-parser muse \
  --speculative-config '{"method":"dflash","model":"/models/assistant","num_speculative_tokens":15,"kv_cache_dtype":"bfloat16"}' \
  --kv-cache-dtype int8_per_token_head --attention-backend TRITON_ATTN \
  --compilation-config '{"cudagraph_capture_sizes":[1,2,4,8,16,24,32,48,64,96,128,192,256]}'
```

`max-context` swaps in `--kv-cache-dtype int4_per_token_head`. `prefill` drops `--kv-cache-dtype` (bf16), uses
`--attention-backend FLASH_ATTN` and drops `"kv_cache_dtype"` from the drafter config. `original` also drops
`--attention-backend`, `--compilation-config` and the three patched-file mounts, and sets
`--gpu-memory-utilization 0.92`. `DRYRUN=1` prints the full command for any combination.

### Knobs (env for `scripts/start.sh`)

| Env | Default | What |
|---|---|---|
| `ACT` | `a8` | `a8` = Meta's INT8 activations, `a16` = bf16 activations (bit-exact weights), `auto` = a8 for big batches only |
| `A8_MIN_M` | 128 | `auto` mode: tokens per batch from which a8 is used |
| `GLOBAL_AMAX` | 1 | all-gather the per-token amax on row-parallel layers (trained full-row INT8 scale) |
| `SPEC_K` | 15 | DFlash-2 draft tokens per step (Meta's value); `0` = no drafter. See the prose note in section 1 |
| `TIER` | `fast` | preset for the four knobs below: `fast`, `max-context`, `prefill`, `original` (see "Pick your tier"); a knob you set yourself wins |
| `KV` | by tier | `int8_per_token_head` (`fast`), `int4_per_token_head` (`max-context`), `auto` = bf16 (`prefill`, `original`); `fp8` also accepted, not measured. The drafter keeps bf16 KV |
| `ATTN_BACKEND` | by tier | `TRITON_ATTN` (`fast`, `max-context`; what we run int8/int4 KV with), `FLASH_ATTN` (`prefill`), `auto` or empty = vLLM picks (`original`) |
| `UTIL` | by tier | `--gpu-memory-utilization`: 0.96, `original` 0.92; 0.92 with HIA |
| `CG_SIZES` | by tier | CUDA graph capture sizes as a JSON list: `[1,2,4,8,16,24,32,48,64,96,128,192,256]`, empty = vLLM's default list (`original`) |
| `PATCHES` | by tier | `1` = mount the three patched vLLM files (parser cache, prompt-logprob chunk, KV page planning), `0` = stock vLLM files (`original`) |
| `MAXLEN` | 262144 | max tokens per request |
| `MAX_SEQS` / `MAX_BATCHED` | 16 / 8192 | concurrent sequences / tokens per scheduler step |
| `EAGER` | 0 | `1` = no torch.compile or CUDA graphs (debug only, much slower) |
| `GPUS`, `PORT`, `NAME`, `MODELS`, `RESTART`, `IMAGE` | `0,1`, 8021, `muse-glimmer-vllm`, `$HOME/models/muse-glimmer-1.5`, `no`, digest above | placement and docker options |
| `DRYRUN` | 0 | `1` = print the resolved docker command and exit (no docker, no GPU checks) |
| `GLIMMER_Q4_A8_CFG_SMALL` / `_LARGE`, `GLIMMER_Q4_A16_CFG_SMALL` / `_LARGE`, `GLIMMER_Q4_SPLIT_K` | unset | passed into the container only when set: kernel tile override `BM,BN,warps,stages` for batches of up to / over 128 tokens, Split-K factor (off by default). For experiments |

If it does not boot, isolate with `SPEC_K=0` (drafter), `ACT=a16` (INT8 path), `EAGER=1` (compile and graphs),
`PATCHES=0` (stock vLLM files; int8/int4 KV then gets the small 64-token-page pool) or `TIER=original`.

### Rollback

`TIER=original ./scripts/start.sh` goes back to the first release's flags and stock vLLM files (the glimmer_q4 kernels
stay the tuned ones; check out the first commit for the exact first-release code). `scripts/stop.sh` stops and removes
only the vLLM container. If another server owned the port before (we switched from a llama.cpp container that we
stopped but kept), `PREV=<that container> ./scripts/rollback.sh` stops vLLM, runs `docker start` on it and waits for
its `/health`. Nothing in the model directories changes: the converted dirs are hard links plus one extra file, and
Meta's originals are untouched.

## 4. Using it

OpenAI-compatible at `http://<host>:8021/v1`, model `muse-glimmer-1.5-30b`. The answer is in `message.content`, the
model's reasoning in `message.reasoning` (streaming: `delta.reasoning`).

```bash
curl http://localhost:8021/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "muse-glimmer-1.5-30b",
  "messages": [{"role": "user", "content": "How many primes are there below 100?"}],
  "reasoning_effort": "low", "max_tokens": 2048}'
```

### Known quirks (checked on the first release, `bench/quirks.py`, `results/quirks.json`)

- **Reasoning is always on.** `reasoning_effort` takes `low`, `medium`, `high` or `xhigh` (lowercase). `none`, `minimal` and `max` return HTTP 400 ("Unsupported reasoning_effort"), and `"LOW"` returns HTTP 400. Use `low` for chat, extraction and tool routing.
- **Reasoning counts against `max_tokens`.** If it runs out while reasoning, `content` comes back empty with `finish_reason: "length"`. 64 tokens was enough for a one-line arithmetic answer at `low` (42 reasoning tokens), but the 300-word story at `low` used 1,704 and was cut off at 2,048. Use 2,048+ at `low`, 4,096+ at `medium`, more for long writing, and check `finish_reason`.
- **Structured outputs are not enforced on this build.** `response_format` with a strict `json_schema`, `json_object` and vLLM's `structured_outputs` all return HTTP 200 with whatever the model wrote: JSON with keys that do not match the schema, JSON inside code fences, or (once, in the suite) markdown. Asking for "only a JSON object, no code fences" in the prompt worked every time; validate on the client.
- **`tool_choice` is not enforced.** `"none"` returned no tool call, but the content was a preamble ("Checking the current weather in Atlanta for you.") instead of an answer; `"required"` on small talk returned plain text. To stop tool calls, leave `tools` out of the request.
- **Chat-endpoint overhead is fixed** by the parser cache (`PATCHES=1`, every tier except `original`). With stock vLLM
  files (`TIER=original` or `PATCHES=0`) each chat request costs about 1 s of API-server CPU, one request at a time
  (section 1).
- Video input is off in this recipe (`--limit-mm-per-prompt '{"image":4,"video":0}'`): up to 4 images per prompt.

More prompting notes with numbers (reasoning effort, system prompts, vision, tools) are in the llama.cpp recipe's
[PROMPTING.md](https://github.com/tonyd2wild/Muse-Glimmer-1.5-30B-2x-RTX3090/blob/main/PROMPTING.md); they are about
the model and chat template, so most carry over.

## 5. Hardware and software (as tested)

| Item | Value |
|---|---|
| GPUs | 2x RTX 3090 24 GB, NVLink pair (`NV4`), 240 W limit each. The box has 4x 3090; the other pair served a different model the whole time |
| CPU / RAM | Ryzen 9 5900X / 32 GB |
| OS / driver | Ubuntu 24.04, NVIDIA 580.196.07 |
| Engine | vLLM `0.1.dev26393+gf247de72b` from the image digest above, plus this repo's plugin, model file and (except `TIER=original`) three patched vLLM files |
| Model | Muse Glimmer 1.5 30B: 52 layers (13 global attention + 39 sliding-window 2048), hidden 6656, 2 KV heads, vocab 202,048 |

## 6. Repo layout

| Path | What |
|---|---|
| `overlay/glimmer_q4/` | the vLLM plugin: `kernels.py` (Triton GEMMs, activation quant, repack), `quant.py` (vLLM glue) |
| `overlay/glimmer_q4-0.1.dist-info/` | entry point so vLLM loads the plugin in every process |
| `overlay/muse_glimmer.py` | model file from vLLM PR #75696 plus a small backport |
| `overlay/streaming_parser_engine.py`, `overlay/prompt_logprob.py`, `overlay/kv_cache_planning.py` | patched copies of three vLLM files from the pinned image (parser cache, prompt-logprob chunk, KV page planning), mounted when `PATCHES=1` |
| `patches/` | unified diffs of those three files against the image's originals (`patch -p1` from `dist-packages`) |
| `convert.py`, `scripts/convert.sh` | one-time conversion + validation |
| `scripts/start.sh`, `stop.sh`, `rollback.sh` | serve (with `TIER`), stop, roll back |
| `scripts/kernel_check.sh`, `tests/gpu_kernel_check.py` | GPU bit-exactness check + microbench on one card |
| `scripts/run_cpu_tests.sh`, `tests/` | the CPU proofs in the table above (run inside the image, no GPU) |
| `bench/suite.py`, `bench/sweep.py`, `bench/quirks.py`, `bench/ttft_probe.py`, `bench/vbench.py`, `bench/charts.py` | prompt suite, C1-C16 sweep (chat or token ids), request-option checks, chat vs token-id first-token probe, batch bench, charts |
| `results/` | raw JSON of the first-release runs; `results/window/` = logs from the first GPU run |
| `results/tiers/` | tier runs: `<tier>_suite.json`, `<tier>_sweep_chat.json`, `<tier>_ttft_probe.json`, `<tier>_suite_200k.json` (`fast`, `max-context`), `max-context_suite_quick.json` (a 10-prompt gate run before the full suite), `gpu_kernel_check_tuning.log` (kernel check during the tuning pass) |
| `charts/` | the PNGs above; `tiers.png` from `python3 bench/charts.py --only tiers` |
| `assets/` | generated test images (receipt, shapes) |

## 7. Credits and license

- **Model:** Muse Glimmer 1.5 by Meta, Apache 2.0:
  [meta-models/Muse-Glimmer-1.5-30B-INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) and
  [meta-models/Muse-Glimmer-1.5-30B-INT4-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant).
  The format notes above follow Meta's `packed_quant_config.json` and `qat_quantization_spec.json`.
- **Engine:** [vLLM](https://github.com/vllm-project/vllm), Apache 2.0, by the vLLM project and contributors.
- **Model file:** vLLM [PR #75696](https://github.com/vllm-project/vllm/pull/75696) by Ruan Silva
  ([ruanslv](https://github.com/ruanslv)); kept with its original Apache 2.0 header in `overlay/muse_glimmer.py`.
- **Patched vLLM files:** `overlay/streaming_parser_engine.py`, `overlay/prompt_logprob.py` and
  `overlay/kv_cache_planning.py` are vLLM code (Apache 2.0, vLLM project and contributors) with their original headers
  kept and a note on what we changed; diffs in `patches/`.
- **Tuning pass 2026-12-18** (KV planning fix, int8/int4 per-token-head KV tiers, parser cache, kernel tile fixes).
- **This repo** (plugin, kernels, converter, scripts, bench, tests): Apache 2.0, see `LICENSE` and `NOTICE`.
  Unofficial community recipe, not affiliated with or endorsed by Meta or the vLLM project.
