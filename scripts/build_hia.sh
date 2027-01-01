#!/usr/bin/env bash
# Build the attention kernels of HIA (overlay/hia/gattn.cu) and the products with 6-bit weights (overlay/glimmer_q4/gemm6.cu) with the nvcc of the vLLM image. start.sh runs it when needed.
set -euo pipefail
D="$(cd "$(dirname "$0")/.." && pwd)"
IMAGE="${IMAGE:-vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286}"
mkdir -p "$D/cache/hia"
for f in ${1:-hia/gattn glimmer_q4/gemm6}; do
  docker run --rm --entrypoint nvcc -u "$(id -u):$(id -g)" -v "$D/overlay":/src:ro -v "$D/cache/hia":/out "$IMAGE" \
    -O3 -std=c++20 -arch="${HIA_ARCH:-sm_86}" -shared -Xcompiler -fPIC -o "/out/lib${f##*/}.so" "/src/$f.cu"
  echo "built $D/cache/hia/lib${f##*/}.so"
done
