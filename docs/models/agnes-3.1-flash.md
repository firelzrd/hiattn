# Agnes-3.1-Flash

Back to the [README](../../README.md). Settings for every model: [common settings](../advanced.md#common-settings).

Agnes-3.1-Flash (Sapiens AI) has the layer types and sizes of [Qwen4-35B-A3B](qwen4-35b-a3b.md) (256 experts, 8 per
token, Gated DeltaNet layers plus sparse-attention layers, one MTP head, a vision tower) with 48 layers. Layers 16-19 run
three times: layers 20-23 and 24-27 carry the same weights. QEngine keeps one copy of them, so the model needs the
expert memory of 40 layers, and every pass has its own KV cache and state. It runs on one 24 GB card or on two.

## Get the model

Download the converted checkpoint (50 GB), the `kf` one of the table below:

```bash
cmake --build build --target qflash_agnes
hf download firelzrd/Agnes-3.1-Flash-QEngine --local-dir models/Agnes-3.1-Flash-QEngine
server/run.sh 8080 --model models/Agnes-3.1-Flash-QEngine
```

Or convert the original 16-bit one yourself. Needs Python with the packages of `requirements-dev.txt`, no GPU, and about
50 GB of disk for the result.

```bash
SRC=models/Agnes-3.1-Flash OUT=models/Agnes-3.1-Flash-KF4-QEngine
mkdir -p $OUT
python3 tools/experts_rtn.py --src $SRC --out models/agnes-experts-kf
python3 tools/convert_ngram_int8.py --model $SRC --out $OUT/ngram_int8.safetensors
QE_NGRAM_EXTERNAL=1 python3 tools/convert_flash_next.py --src $SRC --dst $OUT --experts-gptq models/agnes-experts-kf \
  --keep-bf16 in_proj_qkv,in_proj_z,out_proj,ple.key_proj,ple.value_proj --mtp-int4
python3 tools/qengine_convert.py verify $OUT
server/run.sh 8080 --model $OUT
```

The expert files are linked, not copied: keep `models/agnes-experts-kf`, or copy `$OUT` with `cp -rL`.

`tools/experts_rtn.py --format` picks how the routed experts are stored. Both 4-bit forms have the same size and speed.
Next-token KL against the 16-bit model (four texts: Japanese, code, English and a long one; 3,377 scored tokens):

| routed experts | calibrated | KL | top-1 |
|---|---|---:|---:|
| `kf` (default) | no | 0.045 | 91.8 % |
| `int4` | no | 0.067 | 89.9 % |

## Speed

RTX 3090 cards (two: GPU P2P over NVLink), the `kf` checkpoint, one conversation, MTP drafts, measured January 2, 2027.
Decode: `flash_run_agnes`, 600 greedy tokens. Prompts: time to the end of a 76-token reply, on the server; tok/s are
the prompt's tokens over that time, so reading alone is a little faster.

| | 1 card | 2 cards | 2 cards, `--max-ctx 131072` (D3) |
|---|---:|---:|---:|
| decode, code / Japanese prose, tok/s | 303 / 181 | 392 / 220 | - |
| prompt of 12,131 tokens | - | 1.3 s, 9,300 tok/s | 1.1 s, 11,000 tok/s |
| prompt of about 114,600 tokens | 17.0 s, 6,700 tok/s | 10.9 s, 10,500 tok/s | 8.8 s, 13,000 tok/s |
| prompt of 235,903 tokens | - | 24.1 s, 9,800 tok/s | - |

Qwen4's [DFlash2 drafter](qwen4-35b-a3b.md#dflash2-drafter) works for this model too: the repeated block only moves the
layers that it reads. The server finds or downloads it as for Qwen4 and uses it by default, `FLASH_DFLASH=0` goes back to
the MTP head. It makes code and structured text up to 1.55 times as fast; prose changes little, and one of the stories
below got slower. `flash_run_agnes`, 500 greedy tokens, 32,768 context, tok/s:

| | 1 card: MTP | DFlash2 | 2 cards: MTP | DFlash2 |
|---|---:|---:|---:|---:|
| code (Rust) | 285 | 390 | 369 | 499 |
| JSON | 297 | 462 | 387 | 574 |
| English story | 210 | 199 | 267 | 268 |
| English explanation | 222 | 229 | 281 | 289 |
| Japanese explanation | 168 | 166 | 220 | 234 |
| Japanese story | 159 | 159 | 237 | 201 |

On the server (`--max-ctx 65536`, 500 greedy tokens without thinking, other prompts): code 311 -> 391 on one card and
396 -> 499 on two, JSON 336 -> 489 and 440 -> 532, Japanese prose unchanged (183, and 233 to 235).

On one card at the default 262,144 context about a third of the experts (5.4 GB) stay in host RAM; a smaller `--max-ctx`
brings them onto the card.

## Differences from Qwen4-35B-A3B

- Reasoning efforts: `low`, `high` (`medium` is the same) and `xhigh`, the default; `off` or `none` turns thinking off.
- With two 24 GB cards, [D3](qwen4-35b-a3b.md#d3-two-card-prefill-for-long-prompts) is on with
  `--max-ctx 131072`. At the default 262,144 its work area does not fit beside the KV pool: the server says so
  at start, prefills in plain TP2 and gives the memory to the pool.
- Not tried: three cards, cards below 24 GB, contexts above 262,144 tokens, Windows.

Image input (`--vision 1`) and the settings of the [Qwen4 page](qwen4-35b-a3b.md#settings) work the same way.
`FLASH_TWIN=0` keeps a copy of every layer (same output, more memory).
