#!/usr/bin/env bash
# Build the attention kernels of HIA (overlay/hia/gattn.cu) with the nvcc of the vLLM image. start.sh runs it when needed.
set -euo pipefail
D="$(cd "$(dirname "$0")/.." && pwd)"
IMAGE="${IMAGE:-vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286}"
mkdir -p "$D/cache/hia"
docker run --rm --entrypoint nvcc -u "$(id -u):$(id -g)" -v "$D/overlay/hia":/src:ro -v "$D/cache/hia":/out "$IMAGE" \
  -O3 -std=c++17 -arch="${HIA_ARCH:-sm_86}" -shared -Xcompiler -fPIC -o /out/libgattn.so /src/gattn.cu
echo "built $D/cache/hia/libgattn.so"
