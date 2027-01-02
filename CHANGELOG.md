# Changelog

Notable user-facing changes are recorded here. Versions follow `version` in
[extension.json](extension.json).

## Unreleased

### Features

* **windows:** the extension builds and runs on Windows. Loading Meta's INT4
  with the drafter takes 16.9 GiB of memory there at its peak instead of 29.1,
  as pages copied to the GPU are released.

* **memory:** on integrated GPUs the global layers' keys and values of all
  sessions take memory as texts grow, up to what is free. After that, the text
  least likely to be read again is kept as summaries only
  ([docs/HIA.md](docs/HIA.md#a-budget-for-the-kv-cache)).
  `MUSE_GLIMMER_KV_BUDGET=GIB` sets the limit, also on discrete GPUs, where it
  is off by default; `0` turns it off.

* **attention:** HIA for long contexts, on by default; `MUSE_GLIMMER_HIA=0` and
  `MUSE_GLIMMER_HIA_PROMPT=0` turn it off ([docs/HIA.md](docs/HIA.md)). It makes
  decoding and prompts faster and is an approximation: replies differ from full
  attention. The length from which it is used is measured when the model is
  loaded.

### Bug fixes

* **serving:** more than four requests decoding together no longer fail with
  "cannot decode a step with a pending token".
* **tools:** a call the model writes as `bash.bash`, using the tool's name as
  its namespace, reaches the client as `bash`. It was dropped before, which
  ended the turn without a tool call.
* **gguf:** the GGUF drafter's drafts are accepted as often as the INT4 one's. It
  rotated its queries and keys wrongly, which made drafts worse but no reply wrong.
  One request decodes code 50% faster with `UD-Q4_K_XL` and 66% faster with
  `UD-IQ4_XS`, prose 24% and 25%.
* **vision:** images are seen correctly with an mmproj GGUF (`--mmproj`). Its
  queries and keys are interleaved per head, and were read as if they were not,
  so the model described something else. Meta's INT4 directory was not affected.

### Performance

* **serving:** requests that decode together verify up to 32 tokens in a forward
  instead of 16 and draft in one pass. Four at once with DFlash2: 21% (code) and
  23% to 28% (prose) more tokens per second with Meta's INT4, 12% with
  `UD-IQ4_XS`.
* **prefill:** a prompt's last rows no longer cost a whole block of 128: 17 rows
  take 80 ms instead of 158 with Meta's INT4.
* **gguf:** prompts are read 16% faster with `UD-Q4_K_XL` and 13% faster with
  `UD-IQ4_XS`, and `UD-Q4_K_XL` decodes 6% faster. Results are the same, to the bit.

## 0.2.0 (2026-12-21)

Built on Gufo `v0.44.0` (`6162ae2`, API 0.3.122); needs extension API 0.3.116
or later.

### Features

* **gguf:** support loading Muse Glimmer 1.5 30B GGUF checkpoints (including
  Unsloth `UD-IQ4_XS` and `UD-Q4_K_XL`, and Meta's `Q4_K` GGUF) across text
  (`F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, `IQ4_NL`, `IQ3_S`, `Q4_K`, `Q5_K`,
  `Q6_K`, `IQ4_XS`), GGUF DFlash2 drafting (`--dflash-model`), and GGUF vision
  (`--mmproj`).

### Performance

* **gguf:** software-pipelined Q8_1 INT8-WMMA decode and tiled prefill kernels
  for `Q4_K`, `Q5_K`, `IQ3_S`, and `Q6_K`, upload-time 16-byte header/payload
  splitting for `Q4_K`/`Q5_K`, fused `AddNormQuantize` / `SwiGluQ8` activation
  quantization, and dual-stream overlap for mixed-quant attention projections.
  Reaches 13.55 tok/s decode and 450.9 tok/s prefill on `UD-IQ4_XS` with
  bit-identical 1..16 batch invariance.

## 0.1.1 (2026-12-20)

Built on Gufo main `107c2c2f` (v0.43.0-77, API 0.3.122); needs extension API
0.3.116 or later.

### Features

* **speculative:** prompt lookup speculation before DFlash2 (and when running
  without a drafter), accelerating edits and verbatim-copy workloads (up to
  +601% without a drafter, +8–12% with DFlash2 on file edits) with identical
  replies.

### Performance

* **memory:** store the 13 global layers' KV cache as packed 4-bit codes with
  binary16 scale and offset (320 B vs. 1,024 B per position per layer). Cuts
  session KV memory from 3.74 to 1.34 GB at 262k context (14.0 to 4.7 GB at 1M)
  and speeds up 1-row global attention at 32k by 39.5%, with bit-identical
  outputs. Bumps the global prompt-cache layout to version 2
  (`muse-glimmer-session-v2`); older disk cache entries are ignored and
  repopulated.
* **attention:** long prompts decode faster: at 262,000 tokens a forward takes
  10% less time for one token and 17% less for 16, as drafting uses. With
  `--context 1048576`, short prompts are no longer 3% slower. Replies to prompts
  beyond 8,192 tokens can be worded differently than in 0.1.0.
* **attention:** share K/V tiles through LDS across rows in prefill
  (`WholeKernel`, -13.7% at 32k) and multi-row decode/verify
  (`PartialSharedKernel`, -20 to -23% at 32k).
* **drafting & fusions:** split `TopCandidates`, fused `ConvolveQuantize` /
  `ConvolveResidualNorm`, fused `MergeQuantizeKernel`, paired `FuseDraft` K/V
  projections, single-copy `KeepVerified`, and padded prefill `GemmKernel` LDS.
  Cuts draft time from 11.4 to 10.9 ms and decode kernel dispatches from 602 to
  548.

## 0.1.0 (2026-12-20)

First release. Built on Gufo main `107c2c2f` (v0.43.0-77, API 0.3.122); needs
extension API 0.3.116 or later. No Gufo release has 0.3.116 yet, so build Gufo
from main.

### Features

* **model:** serve Muse Glimmer 1.5 30B from Meta's packed INT4 safetensors,
  with the INT8 activation and INT4 KV rounding it was trained with.
* **serving:** chat, reasoning effort and budgets, tool calls, JSON schemas, up
  to eight requests decoding together, and prompt reuse from memory and disk.
* **drafting:** DFlash2, with the same replies as without.
* **vision:** image input, with the encoder from the model's directory.
* **cli:** `gufo prompt` and `gufo chat` run, with `--reasoning-effort` and
  `--speculative`. On Gufo `59699ad02` the effort option had no effect on
  `prompt`; it does at `107c2c2f`.
* **models:** the download commands name the Hugging Face revisions: `a40eef96`
  for the target and `1966a87a` for the drafter.

### Fixes

* **serving:** a request with a JSON schema now carries the chat template's
  line about the schema in the system message, in place of Gufo's own
  instruction. This changes the prompt, and so the reply, of such requests;
  others are unaffected.

### Performance

* **drafting:** a draft takes 11 ms instead of 27, and checking 16 tokens 70 ms
  instead of 140: 87 tok/s for code, from 53.
* **prefill:** about 4% faster.
* **vision:** images encode about 20% faster.
