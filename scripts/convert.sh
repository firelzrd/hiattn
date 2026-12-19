#!/usr/bin/env bash
# One-time conversion, CPU only, inside the pinned vLLM image (~20 s, ~8.5 GB peak RAM).
# Meta's language-model and drafter shards are HARD-LINKED unchanged (same filesystem as the source,
# zero extra disk); only the vision encoder is dequantized to one new bf16 shard (+3.8 GB).
# Each run validates the output against Meta's formulas and exits non-zero on any difference.
#
#   MODELS=$HOME/models/muse-glimmer-1.5 ./scripts/convert.sh
#   VALIDATE_ONLY=1 ./scripts/convert.sh      # re-check existing output, writes nothing
#   MEM=12g ./scripts/convert.sh               # optional docker memory cap
set -euo pipefail
D="$(cd "$(dirname "$0")/.." && pwd)"
MODELS="${MODELS:-$HOME/models/muse-glimmer-1.5}"
IMAGE="${IMAGE:-vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286}"
run() {
  docker run --rm --network none -e CUDA_VISIBLE_DEVICES= \
    --user "$(id -u):$(id -g)" -e HOME=/tmp ${MEM:+--memory "$MEM"} \
    -v "$MODELS":/models -v "$D/convert.py":/convert.py:ro \
    -v "$D/overlay/glimmer_q4":/plugin/glimmer_q4:ro -e PYTHONPATH=/plugin \
    --entrypoint python3 "$IMAGE" /convert.py "$@" ${VALIDATE_ONLY:+--validate-only}
}
run --src /models/INT4 --dst /models/VLLM-glimmerq4 --activation a8
run --assistant --src /models/INT4-assistant --dst /models/VLLM-glimmerq4-assistant --activation a16
