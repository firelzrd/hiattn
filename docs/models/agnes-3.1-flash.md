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
Decode: `flash_run_agnes`, 600 greedy tokens. Prompts: time to the end of a 76-token reply, on the server.

| | 1 card | 2 cards | 2 cards, `--max-ctx 131072` (D3) |
|---|---:|---:|---:|
| decode, code / Japanese prose, tok/s | 303 / 181 | 392 / 220 | - |
| prompt of 12,131 tokens | - | 1.3 s | 1.1 s |
| prompt of about 114,600 tokens | 17.0 s | 10.9 s | 8.8 s |
| prompt of 235,903 tokens | - | 24.1 s | - |

On one card at the default 262,144 context about a third of the experts (5.4 GB) stay in host RAM; a smaller `--max-ctx`
brings them onto the card.

## Differences from Qwen4-35B-A3B

- Drafts come from the MTP head: the DFlash2 drafter belongs to Qwen4.
- Reasoning efforts: `low`, `high` (`medium` is the same) and `xhigh`, the default; `off` or `none` turns thinking off.
- With two 24 GB cards, [D3](qwen4-35b-a3b.md#d3-two-card-prefill-for-long-prompts) is on with
  `--max-ctx 131072`. At the default 262,144 its work area does not fit beside the KV pool: the server says so
  at start, prefills in plain TP2 and gives the memory to the pool.
- Not tried: three cards, cards below 24 GB, contexts above 262,144 tokens, Windows.

Image input (`--vision 1`) and the settings of the [Qwen4 page](qwen4-35b-a3b.md#settings) work the same way.
`FLASH_TWIN=0` keeps a copy of every layer (same output, more memory).
