# HIA in vLLM for Muse Glimmer 1.5

HIA (Hierarchical Indexed Attention) makes long contexts faster without training or converting the model. It works on the 13
of the 52 layers that attend to the whole text; the others see a window of 2,048 tokens and stay as they are. The method, the
paper and the versions for other engines: [github.com/firelzrd/hiattn](https://github.com/firelzrd/hiattn).

## Use

```sh
./scripts/start.sh                                                      # contexts up to 524,288 tokens
HIA_SLOTS=1 MAXLEN=1048576 MAX_SEQS=4 UTIL=0.80 ./scripts/start.sh         # up to 1,048,576
HIA=0 ./scripts/start.sh                                                # without HIA
```

HIA is on by default. It needs the `fast` tier (int8 KV cache, `TRITON_ATTN`), the pinned vLLM image and two GPUs as in the README. The first
start builds the kernels with the `nvcc` of the image (`scripts/build_hia.sh`), for RTX 30 and newer.

| Variable | Default | Meaning |
|---|---|---|
| `HIA` | `1`, `0` in the other tiers | `1`: on. `0`: off. `full`: only the rewritten attention kernels, reading everything; HIA is compared with this |
| `HIA_SLOTS` | `4` | requests that can use HIA while generating at the same time; further ones use full attention |
| `VLLM_HIA_TG` | `auto,768,4096,8` | generation: tokens from which it is used (`auto`: measured at the start, below), chunks opened, clusters read, steps between two choices |
| `VLLM_HIA_PP_MIN` | `auto` | tokens from which prompts use it (`auto`: measured at the start, below); `0`: never |
| `VLLM_HIA_PP_READ` | `640,2048` | prompts: chunks opened, clusters read, for every piece of 128 tokens |
| `HIA_RAM` | `9` | GiB of RAM per GPU for the KV cache of the 13 layers, used when the VRAM is full (below); only with `HIA=1` |
| `HIA_RAM_KEEP` | `320` | blocks of VRAM that these layers leave to the others |
| `HIA_RAM_POOL` | 128 + 128 per slot | blocks of VRAM for copies of what was read lately from RAM |
| `HIA_RAM_SHORT` | `64` | with `HIA_RAM`: long conversations give up precision step by step when memory is short (below); so many blocks of RAM are kept unused; `0`: off, they are lost as a whole |
| `HIA_RAM_MODE` | | with `HIA_RAM_SHORT`: the order of the steps, `quality`, `balanced`, `speed` or `uma` (below); empty: `uma` if CPU and GPU share one memory, else `quality` |
| `VLLM_HIA_RAM_PARK` | `128` | with `HIA_RAM`: blocks of VRAM to keep unused by moving what waiting conversations have there to RAM; `0`: nothing moves, it is lost (to change it, set it in the container) |
| `VLLM_HIA_PP_TURNS` | `8` | with `HIA_RAM`: steps for the other requests after every 8,192 tokens of a prompt; `0`: as in vLLM (to change it, set it in the container) |
| `WEIGHTS` | `int4` | `int4`: Meta's. `q8` and `q6`: of a GGUF file (below) |
| `IMAGES` | `4`, `0` with `WEIGHTS=q8` or `q6` | images per request; `0` does not load the vision tower and leaves 2 GiB more for the KV cache |
| `UTIL` | `0.92` with `HIA=1` | HIA takes memory that vLLM does not plan for: leave room. On our machine 0.92 held with Q8, Q6, INT4, and INT4 with images, three times each: four conversations of 260,000 tokens, eight short chats and, with images, 16 large ones at once; 498 MiB per GPU were left at least. With Q8, 0.93 ran out of memory once |

`auto` times one layer with full attention and with HIA at two lengths and uses HIA from where it is faster. It takes about 6 s for each of the two,
and the result is kept for the next start (`cache/dotcache/hia-calibration.json`). On our RTX 3090s: generation from 54,272 to 56,320 tokens,
prompts from 44,032 to 47,104. By hand we had chosen 61,440 and 57,344; the results below were measured with those.

### Q8 weights

The same server runs the Q8_0 weights of a GGUF file with `WEIGHTS=q8`. All files are in
[Muse-Glimmer-1.5-30B-Q8-HIA](https://huggingface.co/firelzrd/Muse-Glimmer-1.5-30B-Q8-HIA). The codes and scales are copied, not quantized again; the drafter stays
INT4. The converter runs on the host (Python with `numpy`, `torch`, `gguf` and `safetensors`). It needs the converted INT4
checkpoint and writes a new directory, which must not exist yet and must be on the same filesystem (hard links).

```sh
export MODELS=$HOME/models/muse-glimmer-1.5
python3 convert_q8.py muse-glimmer-1.5-30b-Q8_0.gguf $MODELS/VLLM-glimmerq4 $MODELS/VLLM-glimmerq8
WEIGHTS=q8 ./scripts/start.sh
```

The Q8 weights take about 5 GiB more per GPU than INT4, so that long contexts need `IMAGES=0` or `HIA_RAM` (below).

### Q6 weights

`WEIGHTS=q6` takes the Q6_K weights of a GGUF file. The same script converts them, again without another quantization:

```sh
python3 convert_q8.py Muse-Glimmer-1.5-30B-Q6_K.gguf $MODELS/VLLM-glimmerq4 $MODELS/VLLM-glimmerq6
WEIGHTS=q6 ./scripts/start.sh             # text only
WEIGHTS=q6 IMAGES=4 ./scripts/start.sh    # with images, which leaves less VRAM for the KV cache
```

Against Q8 they take 2.8 GiB less per GPU, which goes to the KV cache: 2,704 blocks of 448 tokens in place of 1,632 with the default
settings. Two RTX 3090s, one request, tokens per second, measured:

| | Q6 | Q8 |
|---|---|---|
| Code | 100 | 108 |
| English prose | 80 | 78 |
| Japanese prose | 62 | 69 |
| After 61,000 tokens | 49 | 52 |
| Seconds to read these 61,000 | 24.3 | 25.1 |

The quality was compared in llama.cpp with the same GGUF file. Q6_K chose the same next token as Q8_0 at 97 to 98% of the places of Japanese
text, code and a text of 32,000 tokens; the perplexity was 0.3 to 0.8% higher. Of 43 hard programming problems Q6_K solved 29, Q8_0
31 and INT4 24.

## How it works

- The older cells of the KV cache form chunks of 64. Each chunk has 16 means of alike keys, kept as int8 with a scale, and
  one mean key and value.
- Every 8 steps each layer ranks the chunks by the queries of the step before, opens the best 768, and chooses the 4,096
  clusters of 8 cells that weigh most. They are copied, together with the means of all chunks, into a table of the request.
- The kernels in the captured CUDA graph read that table and the cells after the last whole block of 448. A mean stands for
  the cells of its chunk that are not read, in the same softmax.
- Prompts choose for every piece of 128 tokens. The rows read are gathered for FlashAttention.

## KV cache in RAM

With `HIA_RAM=3` the KV cache is larger than the VRAM. Its blocks from a certain number on are host memory, mapped into the
same address range, so that vLLM and the kernels use them like the others. Only the 13 layers with global attention get these
blocks, once the VRAM is used up except for `HIA_RAM_KEEP` blocks; the other layers read all of their cells in every step.

- Generation reads RAM only when a choice is made, every 8 steps, and for the cells after the last whole block.
- A conversation goes on from one place only, the end of its last prompt, and needs all layers there. Its sliding windows are
  only about 20 blocks, but without them the prompt is read again from the start, whatever is left of the 13 layers. So what a
  request leaves in the cache is one unit: when the conversation goes on, its last unit is given away first; when a unit loses a
  block, the rest goes too; and among the units the one left longest ago goes first. What a request has left behind its sliding
  windows goes before all of them, except at the end of a beginning that several conversations share.
- What waiting conversations have in VRAM moves to RAM: a few blocks before each step while fewer than `VLLM_HIA_RAM_PARK` are
  unused, and otherwise at the moment another request is given the block. When a conversation goes on, its sliding windows return
  to VRAM, since every step reads all of them. The values stay the same bit for bit.
- How much RAM: in a replay of one day with up to four agents at once, `HIA_RAM=6` read almost nothing again; with twice the agents nothing was
  read again from 6, and with three times almost nothing from 9 (on two GPUs that is 18 GiB of RAM).
- Below the length at which generation uses HIA, every step reads all cells. Such requests get VRAM as long as blocks there
  hold nothing worth keeping and 2/5 of `HIA_RAM_KEEP` are left; longer ones leave all of `HIA_RAM_KEEP` to the other layers.
- What such a request has in RAM is copied once to blocks that the pool below lends, at most 256 of 448 tokens each, and read
  there. The values are the same (`tests/gpu_hia_ram.py`). What does not fit is read from RAM in every step.
- While a long prompt is read, the others get 8 steps after every 8,192 tokens, and new requests a quarter of each piece.
  Measured with Q8_0 and trees of drafts, a prompt of 90k: a short message sent meanwhile is answered after 4.8 s in place of
  20, two generating requests take 2.5 steps/s each in place of 0.55, and the prompt takes 28.2 s in place of 25.3.
- Measured with Q8_0: 4 conversations of 30k to 40k tokens, a prompt of 200k, then the next turn of all 4 at the same time.
  They read 110098 tokens again and were done after 49.0 s before, 1234 tokens and 2.7 s now, with the same replies. With 8
  conversations of 20k to 45k the VRAM is too small for all: about 20k tokens of each are then in RAM, more than the copies can hold
  (simulated, `tests/test_hia_order_cpu.py`).
- The chunks opened lately stay in a pool in VRAM, so that a choice copies only what is new from RAM. The results are the
  same, bit for bit, as without the pool (`tests/gpu_hia_ram.py`).
- One GPU kernel finds which of the opened chunks are missing, drops those left longest ago, and copies the new ones. As many small
  operations this kept the CPU busy: a choice of all 13 layers took 18 ms per request at 250k tokens, and takes 7 ms now.
- Full attention can read this memory too, but it reads all of it in every step: 402 ms per step at 119k tokens with all
  cells of these layers in RAM, against 36 ms in VRAM.

### When memory is short: parts of 4 bits

A long conversation is not lost as a whole when memory runs out (`HIA_RAM_SHORT=0` turns this off). Nothing changes while memory suffices. Then its
whole blocks are split: each of the 13 layers of a block has four parts, the upper and lower 4 bits of its values and of its keys, and each part
moves or is dropped on its own. The kernels read the parts where they are; the upper half alone is the code with 4 bits.

| `HIA_RAM_MODE` | VRAM short | RAM short | last |
|---|---|---|---|
| `quality` | lower halves to RAM, then upper ones | lower halves of what is in RAM as a whole are dropped | only summaries stay |
| `balanced` | lower halves to RAM, then upper ones, in the place of their lower ones | the same | the same |
| `speed` | lower halves are dropped, then upper ones go to RAM | the same | the same |
| `uma` | lower halves are dropped, nothing moves | the same | the same |

- What generation opened least goes first, counted per layer in powers of two; among equals, what was opened longest ago in that layer, or written, if it
  never was. Values go before keys, which follow one power of two later. Being read by a prompt counts once, however often.
- When the RAM is short, what is in VRAM keeps its precision: only parts whose upper half is in RAM too lose the lower one.
- Pruned: only the summaries of a part stay, an eighth of its 8 bits, which HIA uses for all it does not open. Its chunks are never opened again, and their cells count as
  unread. The first block of a text is never pruned, nor so many blocks of a conversation and layer that fewer than 1.25 times the chunks
  that a choice opens would be left. Only when nothing can be pruned any more is the conversation left longest ago given up.
- Running conversations are split too, except for their last blocks. Only HIA can read them then, so they have one of the `HIA_SLOTS`; others that
  need parts which are pruned wait for a slot. Without one, blocks with 4 or 8 bits are put together again.
- Sliding windows, the drafter, conversations too short for HIA and short beginnings that several conversations share are never split.
- Simulated without a GPU (`tests/test_short_cpu.py`, memory for 7 conversations of 130k): 16 of them, two rounds, no conversation was read again.
- Measured with Q8 in the branch `hia-vllm-plus`, 1488 blocks in VRAM and 1.5 GiB of RAM per GPU, 12 conversations of 61k that go on for five turns, the last one four at once: at most 513 tokens were read again,
  a reply took 1.1 to 1.7 s, 3.6 to 4.5 s with four at once, and all 240 codes were right in each of the four modes. With `HIA_RAM_SHORT=0` each was read again, and a reply took 25 s.
- With the default memory and nothing to shrink, replies were the same to the letter as with `HIA_RAM_SHORT=0`, at the same speed.
- There is a limit: what a choice may open stays, so a conversation of 61k cannot be pruned, only go down to 4 bits, and its windows, about 50 blocks, never
  shrink. With 0.5 GiB of RAM 6 conversations of 61k were lost as before (simulated). More RAM is better than more steps.

### Going back in a conversation: another reply, a changed message

Thirty-nine of the layers and the drafter only have the last 2,048 tokens. When a conversation goes on, these windows move on with it, and what
the global layers still have is of no use without them: whoever then changed an earlier message had the whole text read again. So the windows
are kept at some earlier places, too, in RAM as soon as a reply is done:

- at the ends of prompts, where nearly everyone goes back to: the last four, and before them so many that going back costs at most half the
  distance from there to the end again (base 1.5, `ENDS`);
- inside a long prompt 448, 896, 1,792, ... tokens before its end (base 2, `INNER`), for those who change the end of a long first message.

One place takes 47 to 57 blocks of 1.6 MiB per GPU at the end of a prompt (15 for the 39 layers, 32 for the drafter, whose cells are larger) and
15 inside one; neighbours share them. All places together get at most a quarter of the memory (`SHARE`); above that, those go first whose loss costs
least, as if the bases grew.

When memory is short they are given up before a conversation is, those of the conversations left longest ago first. All decisions are in one
file without any code of the server, `overlay/hia/hia_rules.py`: what gives way, in which order (lower halves, places that cost little, summaries for
old text, the other places, and only then a whole conversation), and what may take a place in RAM (a place to go back to never costs a
conversation, and nothing moves early if the next step needs the VRAM). `tests/test_rules_cpu.py` goes through every state.

Measured with Q8, `UTIL=0.92`, conversations of 61k loaded from files, each way in all conversations in turn: tokens read again (at most, per conversation) and time of a reply:

| | 10 conversations, `HIA_RAM=3` | 12, `HIA_RAM=1.5`, all the memory holds |
|---|---|---|
| goes on, another reply, last message changed | 460, 1.1 to 2.2 s | 460, 1.1 to 2.7 s |
| message before changed | 420, 1.2 to 1.6 s | 420, 1.1 to 1.9 s |
| last words of the long first message changed | 407, 1.3 to 1.8 s | 6 of 12 as a whole (25 s), the others 1.0 s and more |

In the branch `hia-vllm-plus`, with the default memory, four conversations of 247,000 tokens: each of these ways to go back read at most 224 tokens again and took 1.3 to 2.2 s, instead of 112 to 117 s
for the whole text. The same after a restart, with a conversation loaded from its files for a prompt whose last words had been changed.

## KV cache in files, by name

A request can ask that the KV cache of its prompt is written to files when it ends, and a later one, also after a restart of the server,
that it is put back:

```
"vllm_xargs": {"kv_save": "book"}      # in the body of a chat completion
"vllm_xargs": {"kv_load": "book"}      # the same prompt again, or one that goes on from it
```

Only what a request names is written, and there is nothing to switch on and no buffer that is held between. The files are in `cache/kv`
(or where this link leads), three per name.

- The prompt is found up to its last whole block of 448 tokens; the few tokens after it are read. `cached_tokens` in the usage tells how many.
- Some chat templates, that of this model too, begin with the date of the day. On another day the prompt differs from its first words on, and nothing of the files fits, unless the
  request sets the date it was saved with: `"chat_template_kwargs": {"current_date": "2026-12-31"}`. The clock of the container is UTC.
- What is not found is read as ever: a wrong name, other weights, no room or a full disk leave a line in the log, and the request is answered.
- Measured with Q8, the server restarted between: 192,392 tokens are loaded in 1.9 s, and a reply with 20 codes from the text is complete after 5.2 s,
  84 s without the files. The replies were the same as before the restart.
- Other requests wait while files are written or read: 5 s and 2 s for these 192,392 tokens, which take 1.6 GB.
- **Nothing deletes the files**, and saving under a name replaces what was there. They hold the KV cache of what was read, so treat them like the texts
  themselves. Whoever can send requests can also save and load by name; no name leads out of the directory.

## Results

Two RTX 3090s with NVLink, speculative decoding, measured. "Full" is `HIA=full`: the stock int8 kernel is much slower for
verify steps (84.7 ms at about 100k tokens; the rewritten one 27 to 29 ms), so it would not be a fair baseline.

The prompts of this section were read with `VLLM_HIA_PP_MIN=24576` and `VLLM_HIA_PP_READ=384,1024`, the defaults before "Settings for
prompts" below; the new ones read a little slower.

| Tokens | Step, full | Step, HIA | Prompt, full | Prompt, HIA |
|---|---|---|---|---|
| 100k (prompt: 120k) | 27.1 ms | 26.3 ms | 2,261 tokens/s | 2,601 tokens/s |
| 250k (prompt: 213k) | 34.4 ms | 25.7 ms | 1,910 tokens/s | 2,543 tokens/s |
| 500k | 44.4 ms | 25.9 ms | 1,291 tokens/s | 2,387 tokens/s |
| 1,039k | 67.8 ms | 27.1 ms | 800 tokens/s | 2,218 tokens/s |

Q8 weights, step while listing codes. HIA with `HIA_RAM=3`; full attention with everything in VRAM, which needs
`MAX_BATCHED=4096` and `UTIL=0.95` at 1,039k:

| Tokens | Step, full | Step, HIA |
|---|---|---|
| 130k | 35.2 ms | 33.4 ms |
| 261k | 41.1 ms | 33.5 ms |
| 523k | 52.8 ms | 34.4 ms |
| 785k | 64.2 ms | 38.8 ms |
| 1,039k | 75.7 ms | 40.7 ms |

| Section of the prompt | Full | HIA |
|---|---|---|
| 0 to 131k | 2,305 tokens/s | 2,603 tokens/s |
| 131k to 262k | 1,570 tokens/s | 2,433 tokens/s |
| 262k to 524k | 1,050 tokens/s | 2,260 tokens/s |
| 524k to 786k | 727 tokens/s | 2,023 tokens/s |
| 786k to 1,039k | 554 tokens/s | 1,782 tokens/s |

The whole prompt of 1,039k tokens took 1,211 s with full attention and 495 s with HIA. Codes 58 of 60 and 60 of 60, quotes 39 of 39 and 40 of 40.

INT4 and in general:

- Hidden codes: 60 of 60 at 250k and 500k in both. At 1,039k 58 with full attention, 60 with HIA; a difference this small is not a sign that HIA is better.
- Four requests about different texts of 108k tokens: 298 -> 321 tokens/s in total for lists of codes, 138 -> 159 for prose,
  all 80 codes right.
- Q8, four different texts of 107k tokens: 115.5 ms per step and 175 tokens/s in total for lists of codes with all cells of the 13
  layers in RAM, 104.4 ms and 195 tokens/s with the VRAM used first; 80 of 80 codes in both. Random starts: 530 of 530.
- Q8, a new text of 98k tokens read while two requests generate: 65.9 s, alone 61.0 s (full attention 67.9 s and 62.9 s).
  Measured before the Q8 kernel for large batches became 1.8 times as fast.
- INT4: the first question after a prompt was slower (35 to 38 ms per step at 1M) because the summaries were made then.
- The INT4 numbers are from before the summaries became int8. After that change the component tests gave the same errors.
- Memory of the summaries at 1,039k tokens: 569 MiB per request and GPU. The tables take about 10 MB per slot and layer at 262,144 tokens.

### Settings for prompts

Q8 weights, measured. A text grew by 20,480 tokens per request; the time of each part against full attention (three rounds, which
differed by less than 1%):

| Place in the prompt | `384,1024` | `640,2048` | `768,3072` |
|---|---|---|---|
| 41k to 61k | -4.4% | +0.8% | +2.6% |
| 61k to 82k | -10.2% | -5.2% | -0.8% |
| 102k to 123k | -20.4% | -16.1% | -12.4% |
| 225k to 246k | -38.4% | -35.5% | -32.8% |

HIA pays from about 40k, 54k and 67k tokens on. The old start of 24,576 made prompts slower up to about 40k.

How far the answers move was measured with codes hidden in a text of 210k tokens, 24 questions about codes that are there and 24
about codes that are not, answered at once without reasoning (`logp`: of the right code, mean):

| Prompt | Right, of 24 codes | `logp` | Prompt speed |
|---|---|---|---|
| Full attention | 24 | -0.08 | 1,920 tokens/s |
| `384,1024` from 40,960 | 15 | -3.74 | 2,405 tokens/s |
| `640,2048` from 57,344 | 20 | -1.39 | 2,299 tokens/s |
| `1024,4096` from 69,632 | 20 | -1.17 | 2,143 tokens/s |
| All chunks opened, all clusters read | 24 | -0.09 | 1,364 tokens/s |

- With reasoning, as in normal use, five texts of 88k to 228k tokens, 120 questions: full attention 115 right, `640,2048` from 57,344
  115, the old defaults 112.
- Reading everything through HIA gives the answers of full attention, so what is left comes from the choice. It is shared by
  128 tokens: chosen for every 16 tokens, the same amount gave 24 of 24, but at 1,113 tokens/s.
- 32 instead of 16 of the 128 tokens as voters, from 77,824 on, against the defaults, five texts of 100k to 227k, 240 questions without
  reasoning: 110 against 105 of 120 codes, but the divergence from full attention was not reliably smaller (0.030 less, 95% interval
  -0.003 to 0.064), and prompts are read 2 to 5% slower. Not adopted.
- 32 means per chunk, or exact scores for every chunk, were no better than 16 means.
- Not measured beyond 228k tokens.

## Limits

- Only for this model and recipe: 16 query heads per KV head on each GPU, 128 dimensions per head, int8 per token and head.
- Requests beyond `HIA_SLOTS` generate with full attention. Long requests get the slots before short ones, whatever came first.
  Before, short chats that came first pushed long ones out: four conversations of 260,000 tokens beside eight short chats wrote 3.2 to 3.6 tokens per
  second each, now 27.6 (Q8, measured). While a long prompt is read, the other requests get a few tokens per
  step of up to `MAX_BATCHED` prompt tokens: with Q8 they paused for up to 5.6 s.
- The output is an approximation, and depends on when a choice was made: the same request can give another text.
- The settings were chosen on this model and two RTX 3090s. Only the lengths from which HIA is used are measured at the start.
- Questions answered without reasoning about details of a very long prompt suffer most; `VLLM_HIA_PP_MIN=0` reads prompts exactly.

## Tests

`bench/hia/`: `many.py` (requests at once), `stress.py` (random starts, different texts; finds mix-ups),
`overlap.py` (a new text is read while two requests generate) and `long.py` (up to
1M). They ask for codes hidden in a long text of your own, for example a few books joined. They switch the settings of the
running server through files:

```sh
mkdir -p ctl; echo "0 1 1 1" > ctl/tokens; echo "57344 640 2048" > ctl/prompts
HIA_CTL=ctl ./scripts/start.sh
python3 bench/hia/many.py 8021 book.txt ctl/tokens 109000 "0,1,1,1;61440,768,4096,8" 4 apart
python3 bench/hia/stress.py 8021 book.txt ctl/tokens "61440,768,4096,8" 66000 8 5
```
