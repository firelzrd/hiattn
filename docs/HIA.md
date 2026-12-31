# HIA: faster long contexts

HIA (Hierarchical Indexed Attention) lets the 13 global layers read only a part
of a long KV cache exactly. Summaries stand in for the rest in the same softmax.
The sliding-window layers do not change. The method, the paper and the versions
for other engines: [github.com/firelzrd/hiattn](https://github.com/firelzrd/hiattn).

## Use

It is on, with the settings measured below. `0` turns it off, for decoding and
for prompts:

```sh
MUSE_GLIMMER_HIA=0 MUSE_GLIMMER_HIA_PROMPT=0 \
  gufo serve llm --model /path/to/INT4 --dflash-model /path/to/INT4-assistant --context 262144
```

| Variable | Default | Meaning |
| --- | --- | --- |
| `MUSE_GLIMMER_HIA=MIN,OPEN,TILES,EVERY` | `auto,768,2048,8` | Decoding: used from `MIN` tokens; opens `OPEN` chunks of 64 keys, reads the best `TILES` tiles of 16 keys, and chooses again every `EVERY` steps |
| `MUSE_GLIMMER_HIA_PROMPT=MIN,OPEN,TILES` | `auto,384,512` | Prompts: the same, with a choice for every piece of 128 tokens |

With `auto`, HIA starts at the length from which it is faster on this machine.
That is measured when the model is loaded: one layer is timed over random keys
at 65,536 and 196,608 tokens with full attention and with HIA, and the start is
where the two lines cross. A pass has 16 rows for decoding and 2,048 for a
prompt. The start is never below 64 x (`OPEN` + 1), as a shorter text has no
chunks to leave out: 49,216 for decoding and 24,640 for prompts with the
defaults. If HIA is not faster at any length up to 1,048,576 tokens, it stays
off. Nothing is measured when `MIN` is a number, or when `--context` is not
above the least start.

`TILES` can be at most four times `OPEN`. HIA needs Meta's INT4 weights with
their packed KV cache; with GGUF weights full attention is used.

## How it works

- A chunk of 64 keys has 16 means of alike keys, kept as a tile of packed keys,
  and one mean key and value.
- A choosing step ranks the chunks with its own queries, scores the tiles of the
  best ones, and keeps the numbers of the tiles that weigh most. Nothing is
  copied: the kernels read the tiles where they are.
- A mean stands for the keys of its chunk that are not read.

## Results

Radeon 8060S (Strix Halo), DFlash2 drafting, 241k tokens, measured.

| | Full attention | HIA |
| --- | ---: | ---: |
| Decode step, mean of eight quoting tasks | 108.7 ms | 85.3 ms |
| Prompt | 372 tok/s | 559 tok/s |
| Hidden codes found | 60/60 | 60/60 |
| Sentences quoted word for word | 76/80 | 78/80 |

Four sessions asking about one text of 109k tokens together: 98.4 -> 115.2 tok/s
in total for lists of codes, 57.4 -> 65.5 for prose. At 85k tokens a step is only
2 to 3 % shorter.

Where HIA starts with `auto` on that machine, from the times of one layer:

| | Full attention, 65,536 / 196,608 | HIA, 65,536 / 196,608 | Start |
| --- | ---: | ---: | ---: |
| Decoding, 16 rows | 0.73 / 2.46 ms | 0.52 / 0.60 ms | 49,216, sometimes 50,176 |
| Prompt, 2,048 rows | 84 / 246 ms | 22 / 31 ms | 24,640 |

The measurement took 2.8 s.

## Limits

- The measured start can differ a little from one start of the server to the
  next, and with it the replies near that length. Give `MIN` as a number to keep
  it the same.
- Replies are approximate, and "drafting never changes a reply" does not hold
  with HIA: a choice serves several steps, so a row depends on the step that
  chose. With both variables `0` the usual kernels run, but a prompt that an
  earlier start with HIA left in the disk cache is still used as it is.
- Tested on `gfx1151` only, and not above 241k tokens.
- `muse_glimmer.hia` tests the start length, not what the HIA kernels compute.
  They were checked through the server with the tasks above.
