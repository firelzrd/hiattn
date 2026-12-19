#!/usr/bin/env bash
# Muse Glimmer 1.5 30B on vLLM, tensor parallel over 2 GPUs, OpenAI API on $PORT.
# Serves Meta's fractional_q4 INT4 weights exactly through the glimmer_q4 plugin (see README).
#
#   MODELS=$HOME/models/muse-glimmer-1.5 GPUS=0,1 ./scripts/start.sh
#
# Env knobs (defaults in brackets):
#   GPUS [0,1]        two GPU indices or UUIDs (an NVLink pair if you have one)
#   PORT [8021]       host port
#   NAME [muse-glimmer-vllm]   container name
#   MODELS [$HOME/models/muse-glimmer-1.5]   parent of the converted dirs
#   ACT [a8]          a8 = Meta's trained INT8 activations | a16 = bf16 activations | auto
#   A8_MIN_M [128]    auto mode: use a8 only for batches with >= this many tokens
#   GLOBAL_AMAX [1]   row-parallel layers all-gather the per-token amax (trained full-row INT8 scale)
#   SPEC_K [15]       DFlash-2 draft tokens per step; 0 = no drafter
#   KV [auto]         auto = bf16 KV cache | fp8 halves KV memory
#   UTIL [0.92]       --gpu-memory-utilization
#   MAXLEN [262144]   max tokens per request
#   MAX_SEQS [16]     max concurrent sequences
#   MAX_BATCHED [8192]  max tokens per scheduler step (prefill chunk)
#   PARSER [muse]     tool + reasoning parser name
#   EAGER [0]         1 = no torch.compile / CUDA graphs (debug only, slow)
#   RESTART [no]      docker restart policy (unless-stopped to survive reboots)
#   TIMEOUT [900]     seconds to wait for /health
set -euo pipefail

D="$(cd "$(dirname "$0")/.." && pwd)"
NAME="${NAME:-muse-glimmer-vllm}"
PORT="${PORT:-8021}"
GPUS="${GPUS:-0,1}"
IMAGE="${IMAGE:-vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286}"
P=/usr/local/lib/python3.14/dist-packages
V=$P/vllm
MODELS="${MODELS:-$HOME/models/muse-glimmer-1.5}"
MODEL_DIR="${MODEL_DIR:-$MODELS/VLLM-glimmerq4}"
DRAFT_DIR="${DRAFT_DIR:-$MODELS/VLLM-glimmerq4-assistant}"

ACT="${ACT:-a8}"
A8_MIN_M="${A8_MIN_M:-128}"
GLOBAL_AMAX="${GLOBAL_AMAX:-1}"
SPEC_K="${SPEC_K:-15}"
KV="${KV:-auto}"
UTIL="${UTIL:-0.92}"
MAXLEN="${MAXLEN:-262144}"
MAX_SEQS="${MAX_SEQS:-16}"
MAX_BATCHED="${MAX_BATCHED:-8192}"
EAGER="${EAGER:-0}"
RESTART="${RESTART:-no}"
TIMEOUT="${TIMEOUT:-900}"
PARSER="${PARSER:-muse}"

test -f "$MODEL_DIR/model-vision-bf16.safetensors" || { echo "ERROR: $MODEL_DIR is not converted (run convert.py, see README)"; exit 1; }
IFS=, read -r -a GPU_LIST <<< "$GPUS"
for g in "${GPU_LIST[@]}"; do
  used=$(nvidia-smi --id="$g" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  if [ "${used:-0}" -gt 1000 ]; then echo "ERROR: GPU $g has ${used} MiB in use"; exit 1; fi
done

mkdir -p "$D/cache/dotcache" "$D/cache/triton"
if docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then docker rm -f "$NAME" >/dev/null; fi

KV_ARGS=()
DRAFT_KV=""
if [ "$KV" != "auto" ]; then KV_ARGS=(--kv-cache-dtype "$KV"); DRAFT_KV=',"kv_cache_dtype":"bfloat16"'; fi
SPEC_ARGS=()
if [ "$SPEC_K" != "0" ]; then
  SPEC_ARGS=(--speculative-config "{\"method\":\"dflash\",\"model\":\"/models/assistant\",\"num_speculative_tokens\":$SPEC_K$DRAFT_KV}")
fi
EAGER_ARGS=()
if [ "$EAGER" = "1" ]; then EAGER_ARGS=(--enforce-eager); fi

ARGS=(
  /models/model
  --served-model-name muse-glimmer-1.5-30b
  --tensor-parallel-size 2
  --max-model-len "$MAXLEN"
  --gpu-memory-utilization "$UTIL"
  --max-num-seqs "$MAX_SEQS"
  --max-num-batched-tokens "$MAX_BATCHED"
  --limit-mm-per-prompt '{"image":4,"video":0}'
  --enable-auto-tool-choice
  --tool-call-parser "$PARSER"
  --reasoning-parser "$PARSER"
  ${SPEC_ARGS[@]+"${SPEC_ARGS[@]}"}
  ${KV_ARGS[@]+"${KV_ARGS[@]}"}
  ${EAGER_ARGS[@]+"${EAGER_ARGS[@]}"}
)

# NCCL_P2P_LEVEL=NVL: peer-to-peer over NVLink only; without NVLink NCCL falls back to host memory.
docker run -d --name "$NAME" --restart "$RESTART" \
  --gpus "\"device=$GPUS\"" --ipc=host \
  -p "$PORT:8000" \
  -e CUDA_VISIBLE_DEVICES=0,1 -e CUDA_DEVICE_ORDER=PCI_BUS_ID -e NCCL_P2P_LEVEL=NVL \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 -e DO_NOT_TRACK=1 \
  -e GLIMMER_Q4_ACT="$ACT" -e GLIMMER_Q4_A8_MIN_M="$A8_MIN_M" -e GLIMMER_Q4_GLOBAL_AMAX="$GLOBAL_AMAX" \
  -v "$MODEL_DIR":/models/model:ro \
  -v "$DRAFT_DIR":/models/assistant:ro \
  -v "$D/overlay/glimmer_q4":"$P/glimmer_q4":ro \
  -v "$D/overlay/glimmer_q4-0.1.dist-info":"$P/glimmer_q4-0.1.dist-info":ro \
  -v "$D/overlay/muse_glimmer.py":"$V/model_executor/models/muse_glimmer.py":ro \
  -v "$D/cache/dotcache":/root/.cache \
  -v "$D/cache/triton":/root/.triton \
  --log-opt max-size=50m --log-opt max-file=3 \
  "$IMAGE" "${ARGS[@]}" >/dev/null

echo "$(date +%T) started $NAME (ACT=$ACT SPEC_K=$SPEC_K KV=$KV UTIL=$UTIL MAXLEN=$MAXLEN EAGER=$EAGER); waiting for :$PORT/health"
t0=$(date +%s)
while true; do
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    echo "$(date +%T) READY after $(( $(date +%s) - t0 ))s"
    docker logs "$NAME" 2>&1 | grep -iE "glimmer|kv cache size|concurrency|speculative|error" | tail -n 12 || true
    exit 0
  fi
  if ! docker ps --format '{{.Names}}' | grep -qx "$NAME"; then
    echo "$(date +%T) ERROR: $NAME exited"; docker logs --tail 80 "$NAME" 2>&1; exit 1
  fi
  el=$(( $(date +%s) - t0 ))
  if [ "$el" -gt "$TIMEOUT" ]; then
    echo "$(date +%T) ERROR: not healthy after ${TIMEOUT}s (container left running for inspection)"
    docker logs --tail 60 "$NAME" 2>&1; exit 1
  fi
  if [ $(( el % 30 )) -lt 3 ]; then echo "  ${el}s: $(docker logs --tail 1 "$NAME" 2>&1 | cut -c1-160)"; fi
  sleep 3
done
