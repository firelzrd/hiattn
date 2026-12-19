#!/usr/bin/env bash
# GPU check of the glimmer_q4 kernels on ONE GPU, ~1-2 GB VRAM, ~1-2 min:
# bit-exactness against Meta's formula on the real GPU, then microbenchmarks.
# WARM_ONLY=1: correctness + Triton compile only (fills cache/triton for the server), no timed loops.
#
#   GPU=1 ./scripts/kernel_check.sh
set -euo pipefail
D="$(cd "$(dirname "$0")/.." && pwd)"
GPU="${GPU:-0}"
MODELS="${MODELS:-$HOME/models/muse-glimmer-1.5}"
IMAGE="${IMAGE:-vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286}"
mkdir -p "$D/results" "$D/cache/triton"
log="$D/results/kernel_check_$(date +%Y%m%d_%H%M%S).log"
docker run --rm --name glimmer-kernel-check --network none --memory 8g \
  --gpus "\"device=$GPU\"" -e CUDA_VISIBLE_DEVICES=0 -e WARM_ONLY="${WARM_ONLY:-0}" \
  -v "$MODELS/VLLM-glimmerq4":/models/VLLM-glimmerq4:ro \
  -v "$D/overlay":/overlay:ro -v "$D/tests":/tests:ro -v "$D/cache/triton":/root/.triton \
  --entrypoint python3 "$IMAGE" /tests/gpu_kernel_check.py 2>&1 | grep -v Warning | tee "$log"
grep -q GPU_KERNELS_OK "$log"
