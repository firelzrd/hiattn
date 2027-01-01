# Inkling-2-Mini

Back to the [README](../../README.md). Settings for every model: [common settings](../advanced.md#common-settings).

**Inkling-2-Mini**, run from Thinking Machines' official checkpoint
[thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (NVFP4 / MXFP8 experts as
shipped) plus two small files of mine ([bpx03/Inkling-2-Mini-QEngine](https://huggingface.co/bpx03/Inkling-2-Mini-QEngine):
INT8 dense attention weights and a trained DSpark drafter): a looped sparse mixture-of-experts model (26.4B
parameters, 3.4B active) on one 24 GB card or two with GPU P2P (contexts that VRAM
has no room for continue in host RAM: see [Long contexts](#long-contexts-indexed-attention-hia)), with
exact DSpark drafts and up to 8 conversations decoded together. RTX 3090-class cards (compute capability 8.6) only.

**Weights**: the official checkpoint's NVFP4 / MXFP8 experts as they are; dense attention weights GPTQ INT8, one scale per 128 inputs (`--dense-weights g15`: the original bf16 weights, lossless). Headline speed and quality: the [headline numbers](../benchmarks.md#headline-numbers).

## How it runs

Thinking Machines' Inkling 2 Mini: 24 layers of which layers 6-17 run three times per token (48 layer applications), a
sparse mixture of experts (26.4B parameters, 3.4B active per token) with NVFP4 experts in layers 0-19 and MXFP8 in
20-23, sliding-window attention (1,024 tokens) on 40 of the 48 applications and full attention on 8, and its own chat
format. QEngine runs the text part with its own engine (`src/models/inkling`): on one 24 GB card, or split over two cards
with tensor parallelism. Same server and API as the other models, with the limits below.

**Model files.** The official checkpoint, read as it is (I tested revision `b85c3cfa`, about 19 GB), plus two files of
mine next to it in the same directory (about 1.3 GB):

    hf download thinkingmachines/Inkling-2-Mini --revision b85c3cfa --local-dir models/Inkling-2-Mini
    hf download bpx03/Inkling-2-Mini-QEngine dense8.safetensors mtp_qe.safetensors --local-dir models/Inkling-2-Mini
    server/run.sh 8080 --model models/Inkling-2-Mini                    # one card (GPU 0)
    QE_DEVICES=0,1 server/run.sh 8080 --model models/Inkling-2-Mini     # two cards, needs GPU P2P

- `dense8.safetensors` (0.65 GB): the dense attention weights in INT8 with one scale per 128 inputs, rounded with GPTQ
  (error feedback against activations of public text), so decode reads fewer bytes. Without it the engine uses the
  original bf16 weights (`g15`, see the table below) and says so at start.
- `mtp_qe.safetensors` (0.64 GB): the model's DSpark drafter, fine-tuned by me on the model's own outputs (same shapes,
  less over-confident, with its own stop policy). Without it the engine uses the official `mtp.safetensors` of the
  checkpoint (`INK_DRAFTER_FILE=mtp.safetensors` picks the official one when both are there). Drafts never change the
  text: every drafted token is checked against the model's own choice.

The server recognises the model from `config.json` (`model_type` `inkling2_loop`) and loads the Inkling engine
(`build_srv/libqinkling.so`, built by `OUT=build_srv src/models/inkling/build.sh` from the repository root; a relative `OUT`
is taken from the directory you run it in; the Docker image has it). Without that
library the start stops and says how to build it. The chat template is the model's own `chat_template.jinja`. The
server is ready about 9 s (one card) or 15 s (2 cards) after start with the files in the page cache.

**What it needs**

- **One or two NVIDIA cards with 24 GB, compute capability 8.6** (RTX 3090 / 3090 Ti; the engine is built for sm_86
  only). One card by default; `QE_DEVICES=a,b` (or `--devices`) splits it over two cards, which needs GPU P2P between
  them: without peer access the start stops with that reason. Three cards work (an uneven head split) but are not part
  of the 1.6 checks.
- **Host RAM** for the conversation archive (below) and for the K/V of long contexts that VRAM has no room for; the
  model itself stays in VRAM.
- Linux and an NVIDIA driver with CUDA 13.1 support, as for the other models.

**What works**

- The same server and API as the other models: OpenAI `POST /v1/chat/completions` (streaming or not), Anthropic
  `POST /v1/messages` and `count_tokens`, `GET /v1/models`, `GET /health`.
- **Thinking**: the template's `reasoning_effort` (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, or a
  number from 0 to 0.99); thinking off (`enable_thinking: false`) is effort 0; without one the model's default 0.9.
  The reasoning comes back in `reasoning_content` (OpenAI) or thinking blocks (Anthropic).
- **Tool calls** in the OpenAI and Anthropic formats (the model's `content_invoke_tool_json` messages).
- **DSpark drafts** for greedy and plain-temperature replies: the drafter proposes up to 7 tokens, one multi-row step
  checks them, and the text is exactly the text without drafts.
- **Several conversations at once**: up to 8 (`INK_SLOTS`, 1-16; when they don't fit the server serves fewer and says
  so). On one card the slots are dynamic (since 2.1): a slot's fixed state (~0.34 GB) is taken from the K/V pool only
  while the slot is used and goes back when the pool needs the room, so the max costs no context. They share one K/V
  pool, and one conversation may use all of it: what fits in VRAM is about 538K tokens on 2 cards and
  115K on one card with the default weights, and longer ones continue in host RAM. Replies decode together in one step,
  and a reply's tokens are the same as when it runs alone.
- **Prompt cache**: a follow-up turn reuses its conversation's K/V; idle conversations move to host RAM
  (`QE_KV_ARCHIVE_GB`, default 128 GiB, never closer than `QE_KV_ARCHIVE_MARGIN_GB` = 8 GiB to `MemAvailable`) and
  come back with a copy, also in the background after every finished reply (`INK_BG_REARM`); with `--park 1`
  (off by default) replies beyond the seats are parked in host memory.
- **Sampling**: `temperature` (default 1.0, from the model's `generation_config.json`), `top_p`, `top_k`, `min_p`,
  `seed`, presence / frequency penalties. Temperature with `top_k` up to 64, `top_p` and `min_p` is sampled on the
  GPU with drafts on, at about the greedy speed: the engine finds the exact top logits, keeps the same set as the
  usual rule (top_k, then min_p, then the smallest top_p prefix) and draws from it with seeded noise, so drafts never
  change the text and a seed gives the same reply alone or in a batch. Without `top_k` the kept set has to end
  inside the 64 most likely tokens; a token where it doesn't (`top_p` near 1 on very flat text) is picked on the CPU
  with the same rule and seed, and a conversation where that happens often runs without drafts. `top_k` above 64
  and presence / frequency penalties are picked on the CPU without drafts. `INK_SAMP_DEV=0` puts all filters on the
  CPU.

**Known limits**

- Text only: an image part is answered with `[image omitted: this server runs without vision]` in its place.
- No structured output and no logprobs (HTTP 400); `tool_choice` `required` / named are not supported (`none` works:
  the reply ends at its first call); the thinking budget is ignored.
- Without GPU P2P only one card.
- One card at the default max of 8 conversations: 122,848 tokens per conversation, a little below 2.0's one-card
  default of 2 fixed slots (125,920); `INK_DYN_SLOTS=0` gives 2.0's fixed slots back. With all 8 slots in use at once
  the shared pool holds 57,344 tokens (2.0 at 8 slots: 62,464). Dynamic slots are one card only: on two cards every
  slot is reserved at start, as in 2.0.

## Thinking off, dense weights and slots

Inkling-2-Mini with thinking off runs at reasoning effort `none`, and the model still writes a short thought (one or two
sentences) before most replies; the server returns it as reasoning (`reasoning_content` / a thinking block), never
mixed into the answer.

Inkling-2-Mini lets you pick the form of its dense attention weights (`--dense-weights`, or `INK_DENSE8=1` / `0`;
the flag wins) on any card count:

| form | what it is | decode step, 2 cards / one card | quality (set-2 KL vs the FP32 reference, decode form; BF16 bar 0.00592) | context per conversation, 2 cards / one card |
|---|---|---|---|---|
| `int8` (default) | GPTQ INT8, one scale per 128 inputs, from `dense8.safetensors` next to the checkpoint: faster, small quality loss | ~4.9 / ~7.1 ms | 0.00539 (one card 0.00538) | ~565K / ~126K |
| `g15` | original weights (lossless, bit-exact to the checkpoint, stored in a 12-bit form) | ~5.5 / ~8.0 ms | 0.00495 | ~544K / ~117K |

`int8` is the default on any card count. Prefill runs at about the same speed in both forms (`int8` within 1 %).
Without `dense8.safetensors` the default is `g15`, and the server logs one line about it. If you ask for `int8` and `dense8.safetensors` is missing, it falls back to RTN INT8 at load (lower quality,
KL 0.00589), and the server says so at start. A start-up line names the active form, the served context and the
switch, e.g. `inkling: dense attention weights int8 (...) on 2 cards, context per conversation 565216 tokens; switch:
--dense-weights g15 (INK_DENSE8=0) = original weights, lossless`.

Inkling-2-Mini serves up to 8 conversation slots. On one card each slot's fixed state (~0.34 GB) comes out of the K/V
pool, so since 2.1 the slots are dynamic there: the start reserves one slot's state, and a new conversation backs
another slot from the pool's top rows only when the pool keeps every resident conversation (or every idle one is busy
or likely to come back); otherwise it takes the slot of an idle conversation, which moves to the host-RAM archive. An
empty slot's state goes back to the pool when a longer prompt needs the room. Measured on one RTX 3090 (December 9,
2026): 122,848 tokens per conversation at the max of 8 with the drafter on (2.0: 62,432 at 8 slots, 125,920 at its
one-card default of 2); a 118K-token prompt right after 8 parallel chats ran; with all 8 slots in use the shared pool
holds 57,344 tokens (2.0 at 8 slots: 62,464). The pool moves in steps of 8,192 tokens, so the context per conversation
can be up to 8,191 tokens below what the free memory would hold. `INK_DYN_SLOTS=0` gives 2.0's fixed slots (2 on one
card). On two cards, and on a card where the slots' state cannot be taken from the pool on use (no VMM support or
`INK_SLOT_LAZY=0`), Inkling-2-Mini runs 2.0's fixed slots and slot choice exactly (one card then starts from 2 slots
unless `INK_SLOTS` is set).
`INK_SLOTS=N` (1-16) sets the count. When the requested slots don't fit, the server serves fewer
and says so in a start-up line (`requested 16 slots, serving 8`).

After every finished reply Inkling-2-Mini copies the idle conversation to host RAM in the background (`INK_BG_REARM=0`
= off-switch). A 109K-token conversation then comes back in about 0.3 s instead of a 12.7 s prefill, and a new long
prompt that needs its room does not wait for the copy.

Each conversation also keeps up to 5 places to go back to (`INK_PLACES`): the ends of earlier prompts and, inside a long
prompt, 1 to 3 places before its end. A changed message or another reply then prefills from the last place before the
change, not the whole text. A place takes about 180 MB of host RAM. When RAM runs short, places go first (one per
conversation stays, from which another reply to its last message starts), then the
archived copies of conversations whose text a slot still holds (at least half of it), then the conversation used longest ago. While a conversation
comes back from the archive, the archive may exceed `QE_KV_ARCHIVE_GB` by that conversation's size, and use up to half of
`QE_KV_ARCHIVE_MARGIN_GB`.

## Long contexts: indexed attention (HIA)

HIA (Hierarchical Indexed Attention, [paper and llama.cpp version](https://github.com/firelzrd/hiattn)) is on by default for
the 8 full-attention applications and the drafter's global layer. Each token reads only the parts of the K/V cache
that an index of summaries picks, and summaries stand in for the rest in the same softmax. Replies in long
contexts are therefore close to those of full attention, not identical. `INK_HIA=0` turns it off; the output and speed are
then those of QEngine without HIA.

- The load takes about 5 s longer: steps and prompts are timed with and without the index, and the index is used from
  the depth where it is faster (`INK_HIA_MIN`, `INK_HIA_PPMIN` set it by hand).
- The index takes about 0.25 GB per card and 3% of the K/V memory. The context lengths on this page were measured without
  it. With it they are 5 to 7% shorter: 114,656 in place of 122,848 tokens per conversation on one card, 537,568 in
  place of 565,216 on two. Longer ones continue in host RAM (next point).
- The rows of a verify step share one choice. With the drafter, the rows of a step come from a table of step times
  (`INK_POLTAB`, kept in `~/.cache/qengine`), so the same input gives the same text once its depth is in the table.
- K/V that VRAM has no room for go to host RAM by themselves (`INK_HIA_RAM=0`: never). With 62 GB of host RAM a
  conversation can then have 466,912 tokens on one card instead of 114,656, and the model's whole 1,048,576 on two.
  While everything fits nothing goes to RAM, and a long context gives the same replies either way. Idle conversations go to the
  archive first, and a new prompt waits (or a running reply pauses) as long as VRAM cannot hold both: running from
  RAM is for a conversation that is too long for VRAM by itself, and only short ones join it.
- With K/V in RAM a step is slower. `HIATTN_POOL_BITS` chooses between exact copies and more of them (table below).
- Settings: the `INK_HIA*` and `HIATTN_*` rows of [advanced settings](../advanced.md).

K/V in host RAM, 257,621 tokens on one RTX 3090 (RAM over PCIe 3.0 x16), codes and loss with the same copies on two
cards with 2.6 GB of K/V in VRAM:

| `HIATTN_POOL_BITS` | decode with drafts | codes found (of 40) | loss |
|---|---|---|---|
| `16` (default) | 150 tok/s, 27.6 ms per step | 40 | 0.1993, as with all K/V in VRAM |
| `8` | 178 tok/s, 22.7 ms per step | 39 | 0.2002 |
| `4` | 201 tok/s, 23.4 ms per step | 37 | 0.2034 to 0.2053 |

Measured on 2 x RTX 3090 (one conversation, decode tok/s with / without drafts, two runs each):

| context | QEngine | with HIA | prompt time | codes found (of 40) |
|---|---:|---:|---:|---|
| 250K | 137.7 / 93.0 | 241.5 / 155.1 | 38-40 s -> 29.5 s | 40 / 40 |
| 520K | 105.0 / 59.1 | 295.6 / 150.0 | 123.6 s -> 65.0 s | 40 / 40 |

Four conversations of about 125K: 220 -> 316 tok/s in total with drafts.

## Docker

- Inkling-2-Mini: mount the model directory with `dense8.safetensors` and `mtp_qe.safetensors` in it, e.g.
  `-v /path/to/Inkling-2-Mini:/app/models/inkling:ro -e QE_MODEL=/app/models/inkling`. It runs on one card (the first
  of `--gpus`) unless `QE_GPUS` / `QE_DEVICES` name the cards (`-e QE_GPUS=0,1`: two cards, needs GPU P2P; compose
  passes both from your shell and leaves them empty otherwise, so it also runs on one card). The image
  carries the Inkling engine for sm_86 only.

## Settings

The [common settings](../advanced.md#common-settings) apply (`--max-ctx`, `--reasoning-effort`, `--temperature`, `--top-p`, `--served-name`,
`--host`, `--port`, `--metrics-port`, `--presence-penalty`, `--frequency-penalty`, `--park`); `--vision`,
`--disk-cache` and `--thinking-budget` do not; activation steering (`QE_STEER*`, hidden size 2304, layers 0..47 = layer
visits; see [Activation steering](../advanced.md#activation-steering)) does, with your own vectors (none is included for
this model). The engine's other switches are in
[docs/advanced.md](../advanced.md#inkling-2-mini).

| setting | default | what it does |
|---|---|---|
| `--model <dir>` (Docker `QE_MODEL`) | – | the `thinkingmachines/Inkling-2-Mini` directory (with `dense8.safetensors` and `mtp_qe.safetensors` next to it) |
| `QE_DEVICES` / `--devices` | `0` (one card) | the cards; two (`0,1`) split the model with tensor parallelism (needs GPU P2P). Docker: `QE_GPUS` / `QE_DEVICES`, else one card |
| `--max-ctx` | the model's 1,048,576 | context per conversation, served up to what the K/V pool holds (one start-up `context` line) |
| `--dense-weights` / `INK_DENSE8` | `int8` when `dense8.safetensors` is there, else `g15` | `g15` (`INK_DENSE8=0`) = the original weights, lossless; `int8` (`INK_DENSE8=1`) without the file = RTN INT8 at load (lower quality, logged); the flag wins |
| `QE_MAX_SEQS` (or `INK_SLOTS`) | `8` | conversations decoded at once (1-16); `QE_MAX_SEQS` takes any number up to the automatic one (8, fewer when memory is short), above it the automatic number is used, and `INK_SLOTS` sets an exact value ([One name on every model](../advanced.md#one-name-on-every-model)) |
| `INK_DYN_SLOTS` | `1` | one card: dynamic slots (a slot's state is taken from the K/V pool only while it is used); `0` = 2.0's fixed slots, 2 on one card by default (`FLASH_DYN_SLOTS=0` also turns it off) |
| `INK_DRAFTER` | `1` | `0`: no drafter (plain decoding, about 1 GB more K/V room) |
| `INK_DRAFTER_FILE` | `mtp_qe.safetensors` when present, else `mtp.safetensors` | drafter weights: a file name in the model directory or a path |
| `QE_KV_ARCHIVE_GB` / `QE_KV_ARCHIVE_MARGIN_GB` | `128` / `8` | host RAM for idle conversations / what it leaves free below `MemAvailable` (both may be exceeded for a moment, see above) |
| `INK_BG_REARM` | `1` | after every finished reply the idle conversation is copied to host RAM in the background; `0` = off-switch |
| `INK_ADMIT_REPLY_ROWS` | `2048` | rows a new prompt leaves free for the running replies to grow |
| `INK_ARCHIVE_SYNC_ROWS` | all | an evicted conversation goes to host RAM whatever its size; a number bounds the copy |

## Benchmarks

**Development build** (November 25, 2026; GPU 0, and GPUs 0 + 2 with P2P; defaults: INT8 dense weights, trained
drafter; engine tool, greedy):

| Inkling-2-Mini, RTX 3090 | 2 cards | 1 card |
|---|---:|---:|
| plain decode step at 512 tokens of context, no drafts (ms; tok/s) | 4.99; 200 | 7.10; 141 |
| single-stream decode with drafts, mix of 9 prompt types (prose, code, JSON, tables, edits, math; 128 tokens each, harmonic mean, tok/s) | 320 | 214 |
| prefill, 2K / 8K / 120K-token prompt, engine tool (tok/s) | 10,804 / 12,369 / 9,202 | – |
| context per conversation, default slots (tokens) | 565,216 (8 slots) | 122,848 (max 8, dynamic slots; December 9, 2026) |
| ready after start, server, files in the page cache (s; release candidate, November 26) | 15 | 9 |

Club-3090 tools (1.6.0 release build, November 26, 2026, server defaults; the club sampler `top_p` 0.95 / `top_k`
20 runs on the device with drafts): single-stream decode narrative / code 230 / 330 tok/s on 2 cards, 162 / 223 on one
card; prefill 10K / 90K 9,430 / 8,860 tok/s (first token 1.07 / 10.2 s) on 2 cards, 6,186 / 4,945 (1.57 / 17.6 s) on
one card; 213 / 362 / 431 tok/s total at 1 / 4 / 8 streams on 2 cards (8 slots), 147 at 1 stream on one card (2 slots).

Quality: next-token KL against an fp32 reference of the model on a 25K-token text set: 0.00539 with the
INT8 dense weights through the decode path (0.00544 through the prefill path; one card 0.00538 / 0.00558), 0.00495
with `--dense-weights g15`; the official bf16 forward measures 0.00592 on the same set. Top-1 agreement 97.6 %.
