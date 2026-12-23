# HIA: faster long contexts

HIA (Hierarchical Indexed Attention) lets the 13 global layers read only a part
of a long KV cache exactly. Summaries stand in for the rest in the same softmax.
The sliding-window layers do not change. The method, the paper and the versions
for other engines: [github.com/firelzrd/hiattn](https://github.com/firelzrd/hiattn).

## Use

It is off unless these environment variables are set. The settings measured:

```sh
MUSE_GLIMMER_HIA=49216,768,2048,8 MUSE_GLIMMER_HIA_PROMPT=24640,384,512 \
  gufo serve llm --model /path/to/INT4 --dflash-model /path/to/INT4-assistant --context 262144
```

| Variable | Meaning |
| --- | --- |
| `MUSE_GLIMMER_HIA=MIN,OPEN,TILES,EVERY` | Decoding: used from `MIN` tokens; opens `OPEN` chunks of 64 keys, reads the best `TILES` tiles of 16 keys, and chooses again every `EVERY` steps |
| `MUSE_GLIMMER_HIA_PROMPT=MIN,OPEN,TILES` | Prompts: the same, with a choice for every piece of 128 tokens |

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

Radeon 8060S (Strix Halo), DFlash2 drafting, 241k tokens, one run each.

| | Full attention | HIA |
| --- | ---: | ---: |
| Decode step, mean of eight quoting tasks | 108.7 ms | 85.3 ms |
| Prompt | 372 tok/s | 559 tok/s |
| Hidden codes found | 60/60 | 60/60 |
| Sentences quoted word for word | 76/80 | 78/80 |

Four sessions asking about one text of 109k tokens together: 98.4 -> 115.2 tok/s
in total for lists of codes, 57.4 -> 65.5 for prose. At 85k tokens a step is only
2 to 3 % shorter.

## Limits

- Replies are approximate, and "drafting never changes a reply" does not hold
  with HIA: a choice serves several steps, so a row depends on the step that
  chose. Without the variables the usual kernels run.
- Tested on `gfx1151` only, and not above 241k tokens.
- There is no unit test for the HIA kernels. They were checked through the
  server with the tasks above.
