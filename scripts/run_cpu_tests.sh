#!/usr/bin/env bash
# CPU-only proofs (no GPU needed), run inside the pinned vLLM image with the real checkpoints.
#
#   MODELS=$HOME/models/muse-glimmer-1.5 ./scripts/run_cpu_tests.sh                 # all
#   MODELS=... ./scripts/run_cpu_tests.sh test_kernels_cpu.py test_parsers_e2e_cpu.py  # some
#
# Needs both Meta dirs (INT4, INT4-assistant) and both converted dirs (VLLM-glimmerq4,
# VLLM-glimmerq4-assistant) under $MODELS. test_kernels_cpu.py and test_vllm_layers_cpu.py run the
# Triton kernels in the interpreter (TRITON_INTERPRET=1) and take a few minutes each.
set -euo pipefail
D="$(cd "$(dirname "$0")/.." && pwd)"
MODELS="${MODELS:-$HOME/models/muse-glimmer-1.5}"
IMAGE="${IMAGE:-vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286}"
P=/usr/local/lib/python3.14/dist-packages
TESTS=("$@")
if [ ${#TESTS[@]} -eq 0 ]; then
  TESTS=(test_kernels_cpu.py test_vllm_layers_cpu.py test_model_meta_cpu.py test_config_cpu.py
         test_parsers_cpu.py test_parsers_e2e_cpu.py aot_sm86.py)
fi
rc=0
for t in "${TESTS[@]}"; do
  echo "=== $t"
  docker run --rm --network none --memory "${MEM:-16g}" --cpus "${CPUS:-8}" \
    -e CUDA_VISIBLE_DEVICES= -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
    -v "$MODELS/INT4":/models/INT4:ro -v "$MODELS/INT4-assistant":/models/INT4-assistant:ro \
    -v "$MODELS/VLLM-glimmerq4":/models/VLLM-glimmerq4:ro \
    -v "$MODELS/VLLM-glimmerq4-assistant":/models/VLLM-glimmerq4-assistant:ro \
    -v "$MODELS/VLLM-glimmerq4":/models/model:ro -v "$MODELS/VLLM-glimmerq4-assistant":/models/assistant:ro \
    -v "$D/overlay":/overlay:ro -v "$D/tests":/tests:ro \
    -v "$D/overlay/glimmer_q4":"$P/glimmer_q4":ro \
    -v "$D/overlay/glimmer_q4-0.1.dist-info":"$P/glimmer_q4-0.1.dist-info":ro \
    -v "$D/overlay/muse_glimmer.py":"$P/vllm/model_executor/models/muse_glimmer.py":ro \
    --entrypoint python3 "$IMAGE" "/tests/$t" 2>&1 | grep -vE "Warning|warn\(" || rc=1
done
exit $rc
