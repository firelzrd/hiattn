# Muse Glimmer 1.5 for Gufo

Run Meta's **Muse Glimmer 1.5 30B** (dense, 1M context, vision, DFlash2
drafting) on a single AMD Strix Halo, from Meta's own INT4 weights.

This is a [Gufo](https://github.com/gufo-org/gufo) source extension: it builds
into Gufo's OpenAI-compatible server, with its own HIP kernels for `gfx1151`.

- **Meta's INT4 as released.** It reads the packed safetensors directly, without
  conversion, and applies the rounding the model was trained with.
- **Fast decoding.** Meta's DFlash2 drafter proposes up to 15 tokens at a time.
  Replies are identical to plain decoding, greedy or seeded, where HIA is not
  used.
- **A complete server.** Gufo's text API with reasoning, native tool calls, JSON
  schemas, image input, and RAM and disk prompt caching.

Served, 400 tokens per reply
([BENCHMARKS.md](docs/models/muse-glimmer-1.5-30b/BENCHMARKS.md)):

| Reply | Plain | DFlash2 |
| --- | ---: | ---: |
| Code | 15.2 tok/s | 87.3 tok/s |
| Maths | 15.2 tok/s | 88.8 tok/s |
| Prose | 15.2 tok/s | 26.0 tok/s |

Prompts are read at 748 tok/s.

**This branch adds [HIA](https://github.com/firelzrd/hiattn)**, a training-free
sparse attention for long contexts, on by default. At 241k tokens a decode step
takes 85 ms instead of 109, and prompts are read 1.5 times as fast. Replies to
long contexts can differ from those with full attention. `MUSE_GLIMMER_HIA=0`
and `MUSE_GLIMMER_HIA_PROMPT=0` turn it off; see [docs/HIA.md](docs/HIA.md).
Questions about HIA go to [that repository](https://github.com/firelzrd/hiattn/issues).

Maintainer of the extension: Francesco Moca ([@franzmoca](https://github.com/franzmoca)).
[Report bugs here](https://github.com/franzmoca/muse-glimmer-gufo-extension/issues).

## Models

| Repository | Size | |
| --- | ---: | --- |
| [Muse-Glimmer-1.5-30B-INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) | 14.95 GiB | Text model and vision encoder |
| [Muse-Glimmer-1.5-30B-INT4-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant) | 1.63 GiB | DFlash2 drafter, optional |

The download commands below pin the latest revision of each repository on
December 20, 2026. Meta's GGUF builds are not supported: their weights are not
equal to these files'
([measurement](https://github.com/mecattaf/muse-legacy-gufo-extension/blob/v0.5.0/docs/QAT.md#L31-L42), [MODEL.md](docs/models/muse-glimmer-1.5-30b/MODEL.md#model-files)).

## Quick start

Build Gufo with the extension. The `flake.lock` pins the Gufo revision it was
validated with (see [Gufo versions](#gufo-versions)):

```sh
git clone --single-branch -b hia-gufo https://github.com/firelzrd/hiattn muse-glimmer-gufo-extension
cd muse-glimmer-gufo-extension
nix build    # ./result/bin/gufo
```

Without Nix, with
[Gufo's prerequisites](https://github.com/gufo-org/gufo#build-from-source):

```sh
git clone https://github.com/gufo-org/gufo
cd gufo
cmake --preset release -DGUFO_EXTENSION_DIRS=/path/to/muse-glimmer-gufo-extension
cmake --build --preset release --parallel 4
```

Check out the Gufo revision in the table below first. A release is too old.

Download the models and serve them with drafting:

```sh
hf download meta-models/Muse-Glimmer-1.5-30B-INT4 \
  --revision a40eef960bfbb0afd41ced4ba1fc168f46d968bf --local-dir muse/INT4
hf download meta-models/Muse-Glimmer-1.5-30B-INT4-assistant \
  --revision 1966a87abdb368b106ae19d1382667ecf6d0b928 --local-dir muse/assistant
./result/bin/gufo serve llm --model muse/INT4 \
  --speculative dflash2 --dflash-model muse/assistant
```

`--model` is the directory, not a file. Without a drafter, the
server decodes one token at a time.

## Gufo versions

The extension needs Gufo's extension API 0.3.116 or later. No Gufo release
provides it yet: v0.43.0 has 0.3.111. Build Gufo from main until the next
release. Revisions are named as `git describe` gives them: `v0.43.0-77` is 77
commits after the v0.43.0 tag.

| Gufo | Commit | API | Date | Result |
| --- | --- | --- | --- | --- |
| main (v0.43.0-77) | `107c2c2f` | 0.3.122 | 2026-12-20 | Pinned in `flake.nix`. All `muse_glimmer.*` tests and the `chat`, `drafting`, `images`, `cache` and `errors` serving checks pass; so do `gufo prompt`, `chat` and `bench`. Built with CMake in Gufo's dev shell and with `nix build` |
| main (v0.43.0-34) | `59699ad02` | 0.3.116 | 2026-12-18 | Measured in [BENCHMARKS.md](docs/models/muse-glimmer-1.5-30b/BENCHMARKS.md) |
| v0.43.0 | `b4ffa663` | 0.3.111 | 2026-12-17 | Below the API floor. Not tried |

## Releases

Each release is tagged `vX.Y.Z` with its notes from
[CHANGELOG.md](CHANGELOG.md) on the
[releases page](https://github.com/franzmoca/muse-glimmer-gufo-extension/releases).
Its `flake.lock` pins the Gufo revision it was validated with, so a flake can
pin a release, and Renovate can raise the tag:

```nix
inputs.muse-glimmer.url = "github:franzmoca/muse-glimmer-gufo-extension/v0.1.0";
# packages: muse-glimmer.packages.x86_64-linux.default
```

Leave out `inputs.muse-glimmer.inputs.gufo.follows`: overriding Gufo builds a
pair the release was not checked with.

## Image input

Send images as `image_url` parts with a data URL. The encoder is part of the
model's directory, so leave `--mmproj` out. An image takes up to 4,096 tokens,
about one per 28 × 28 pixels, and larger ones are scaled down.

The first image loads the encoder, which then keeps about 4 GB of memory. A
1920 × 1080 image takes 2.3 seconds to encode. Video is not supported.

## Reasoning and tools

- Reasoning effort sets the template's reasoning strength: `low` 8, `medium`
  32, `high` 256, `xhigh` and the default 512.
- With thinking off the model answers directly, except when tools are offered:
  it then reasons at strength 8, because it has to choose between answering and
  calling.
- With tools, automatic choice and parallel calls allowed, calls are not
  constrained by a grammar. `tool_choice: required` and
  `parallel_tool_calls: false` are.

## Options

| Option | Default | |
| --- | --- | --- |
| `--context N` | 262,144 | Tokens a session holds, at most 1,048,576. The default takes 3.8 GB per session |
| `--speculative dflash2\|off` | `off` (`dflash2` with `--dflash-model`) | Draft with DFlash2 |
| `--dflash-model PATH` | | The drafter's directory |
| `--cache-disk PATH` | | Keep prompts on disk. Hashes the weights at startup, about 7 seconds with the files in memory |

## Documentation

- [MODEL.md](docs/models/muse-glimmer-1.5-30b/MODEL.md): the architecture, files,
  memory, code map, drafting, vision and correctness reference.
- [BENCHMARKS.md](docs/models/muse-glimmer-1.5-30b/BENCHMARKS.md): speed, and how
  it was measured.
- [QUALITY.md](docs/models/muse-glimmer-1.5-30b/QUALITY.md): accuracy against the
  references, transformers and llama.cpp.
- [EXPERIMENTS.md](docs/models/muse-glimmer-1.5-30b/EXPERIMENTS.md): what was
  tried, kept or not, with its numbers.
- [BACKLOG.md](docs/models/muse-glimmer-1.5-30b/BACKLOG.md): open work.

## License

MIT, see [LICENSE](LICENSE). The pre-tokenizer and its Unicode tables come from
Gufo's Inkling 2 support
([LICENSES/inkling2-gufo.txt](LICENSES/inkling2-gufo.txt)). The weights are
downloaded separately under Meta's terms (Apache 2.0, with a usage policy).
