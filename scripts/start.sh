#!/usr/bin/env bash
# Muse Glimmer 1.5 30B on vLLM, tensor parallel over 2 GPUs, OpenAI API on $PORT.
# Serves Meta's fractional_q4 INT4 weights, or the Q8_0 or Q6_K weights of a GGUF file, exactly through the glimmer_q4 plugin (see README).
#
#   MODELS=$HOME/models/muse-glimmer-1.5 GPUS=0,1 ./scripts/start.sh
#   TIER=max-context GPUS=0,1 ./scripts/start.sh
#   DRYRUN=1 TIER=prefill ./scripts/start.sh      # print the docker command, run nothing
#
# TIER picks a preset (README "Pick your tier"). It only sets defaults: any knob you set
# yourself (KV, ATTN_BACKEND, UTIL, CG_SIZES, PATCHES) wins over the tier.
#   fast         [default] KV=int8_per_token_head ATTN_BACKEND=TRITON_ATTN UTIL=0.96, trimmed graphs
#   max-context  KV=int4_per_token_head ATTN_BACKEND=TRITON_ATTN UTIL=0.96, trimmed graphs
#   prefill      KV=auto (bf16) ATTN_BACKEND=FLASH_ATTN UTIL=0.96, trimmed graphs
#   original     first-release flags: KV=auto (bf16), vLLM picks attention, UTIL=0.92,
#                vLLM's default graph sizes, PATCHES=0 (stock vLLM files)
#
# Env knobs (defaults in brackets; [tier] = set by TIER):
#   TIER [fast]       fast | max-context | prefill | original
#   GPUS [0,1]        two GPU indices or UUIDs (an NVLink pair if you have one)
#   PORT [8021]       host port
#   NAME [muse-glimmer-vllm]   container name
#   MODELS [$HOME/models/muse-glimmer-1.5]   parent of the converted dirs
#   WEIGHTS [int4]    int4 | q8 | q6: sets the defaults of MODEL_DIR and IMAGES
#   MODEL_DIR, DRAFT_DIR [$MODELS/VLLM-glimmerq4, VLLM-glimmerq8 or VLLM-glimmerq6, $MODELS/VLLM-glimmerq4-assistant]
#   IMAGE [pinned vllm/vllm-openai digest]
#   ACT [a8]          a8 = Meta's trained INT8 activations | a16 = bf16 activations | auto
#   A8_MIN_M [128]    auto mode: use a8 only for batches with >= this many tokens
#   GLOBAL_AMAX [1]   row-parallel layers all-gather the per-token amax (trained full-row INT8 scale)
#   SPEC_K [15]       DFlash-2 draft tokens per step; 0 = no drafter
#   KV [tier]         auto = bf16 | int8_per_token_head | int4_per_token_head | fp8 (not measured)
#                     (the drafter keeps a bf16 KV cache whatever this is)
#   ATTN_BACKEND [tier]  TRITON_ATTN (what we run int8/int4 KV with) | FLASH_ATTN | FLASHINFER |
#                     auto or empty = no --attention-backend, vLLM picks
#   UTIL [tier]       --gpu-memory-utilization
#   CG_SIZES [tier]   CUDA graph capture sizes, a JSON list; empty = vLLM's default list
#                     (trimmed list used by fast/max-context/prefill: [1,2,4,8,16,24,32,48,64,96,128,192,256])
#   PATCHES [tier]    1 = mount the three patched vLLM files from overlay/ (parser cache,
#                     prompt-logprob chunk, KV page planning), 0 = stock vLLM files
#   MAXLEN [524288]   max tokens per request; 262144 without HIA=1
#   MAX_SEQS [16]     max concurrent sequences
#   MAX_BATCHED [8192]  max tokens per scheduler step (prefill chunk)
#   PARSER [muse]     tool + reasoning parser name
#   EAGER [0]         1 = no torch.compile / CUDA graphs (debug only, slow)
#   RESTART [no]      docker restart policy (unless-stopped to survive reboots)
#   TIMEOUT [900]     seconds to wait for /health
#   DRYRUN [0]        1 = print the resolved docker command and exit (no docker, no GPU checks)
#   HIA [1]           1 = HIA for long contexts (docs/HIA.md); full = its rewritten attention kernels, but
#                     reading everything (the baseline HIA is compared with); 0 = as without HIA.
#                     Needs KV=int8_per_token_head and ATTN_BACKEND=TRITON_ATTN (the fast tier); 0 by default without them
#   HIA_SLOTS [4]     requests that can use HIA while generating at the same time
#   HIA_RAM [9]       GiB of RAM per GPU for the KV cache of the layers with global attention, used when the VRAM
#                     is full. The text that fits grows; without HIA, reading it would be very slow. 0 = none
#   HIA_RAM_KEEP [320]  blocks of VRAM that those layers leave to the others
#   HIA_RAM_SHORT [64]  blocks of RAM to keep unused by keeping long conversations in parts of 4 bits; 0 = off, conversations
#                    left longest ago are lost as a whole when the RAM is full
#   HIA_RAM_MODE []  what long conversations give up when memory is short, least read parts first; needs HIA_RAM_SHORT
#                    above 0 (docs/HIA.md). Empty: uma if CPU and GPU share one memory, else quality. quality: lower 4 bits go to RAM, then the upper ones, then lower ones are
#                    dropped there; balanced: lower ones to RAM, then upper ones in their place; speed: lower ones are
#                    dropped, then upper ones go to RAM; uma: they are dropped, nothing moves (one memory for both)
#   HIA_RAM_POOL []   blocks of VRAM for copies of what was read lately from RAM; empty = 128 + 128 per slot
#   IMAGES [4]        most images per request, 0 with WEIGHTS=q8 or q6; 0 = the vision tower is not loaded, which leaves 2 GiB more
#   HIA_CTL []        a directory with the files "tokens" and "prompts", which change the settings of a
#                     running server (for bench/hia)
# Passed into the container only when set (glimmer_q4 kernel overrides, for experiments):
#   GLIMMER_Q4_A8_CFG_SMALL, GLIMMER_Q4_A8_CFG_LARGE, GLIMMER_Q4_A16_CFG_SMALL,
#   GLIMMER_Q4_A16_CFG_LARGE   tile config "BM,BN,warps,stages" for M <= 128 / M > 128
#   GLIMMER_Q4_SPLIT_K         Split-K factor (default off)
set -euo pipefail

D="$(cd "$(dirname "$0")/.." && pwd)"
NAME="${NAME:-muse-glimmer-vllm}"
PORT="${PORT:-8021}"
GPUS="${GPUS:-0,1}"
IMAGE="${IMAGE:-vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286}"
P=/usr/local/lib/python3.14/dist-packages
V=$P/vllm
MODELS="${MODELS:-$HOME/models/muse-glimmer-1.5}"
DRAFT_DIR="${DRAFT_DIR:-$MODELS/VLLM-glimmerq4-assistant}"

TIER="${TIER:-fast}"
CG_TRIM='[1,2,4,8,16,24,32,48,64,96,128,192,256]'
case "$TIER" in
  fast)        T_KV=int8_per_token_head; T_ATTN=TRITON_ATTN; T_UTIL=0.96; T_CG="$CG_TRIM"; T_PATCHES=1 ;;
  max-context) T_KV=int4_per_token_head; T_ATTN=TRITON_ATTN; T_UTIL=0.96; T_CG="$CG_TRIM"; T_PATCHES=1 ;;
  prefill)     T_KV=auto;                T_ATTN=FLASH_ATTN;  T_UTIL=0.96; T_CG="$CG_TRIM"; T_PATCHES=1 ;;
  original)    T_KV=auto;                T_ATTN=auto;        T_UTIL=0.92; T_CG="";         T_PATCHES=0 ;;
  *) echo "ERROR: TIER=$TIER (use fast, max-context, prefill or original)"; exit 1 ;;
esac

WEIGHTS="${WEIGHTS:-int4}"
case "$WEIGHTS" in
  q8)   MODEL_DIR="${MODEL_DIR:-$MODELS/VLLM-glimmerq8}"; IMAGES="${IMAGES:-0}" ;;
  q6)   MODEL_DIR="${MODEL_DIR:-$MODELS/VLLM-glimmerq6}"; IMAGES="${IMAGES:-0}" ;;
  int4) MODEL_DIR="${MODEL_DIR:-$MODELS/VLLM-glimmerq4}"; IMAGES="${IMAGES:-4}" ;;
  *) echo "ERROR: WEIGHTS=$WEIGHTS (use q8, q6 or int4)"; exit 1 ;;
esac

ACT="${ACT:-a8}"
A8_MIN_M="${A8_MIN_M:-128}"
GLOBAL_AMAX="${GLOBAL_AMAX:-1}"
SPEC_K="${SPEC_K:-15}"
KV="${KV:-$T_KV}"
ATTN_BACKEND="${ATTN_BACKEND-$T_ATTN}"   # set but empty = vLLM picks
CG_SIZES="${CG_SIZES-$T_CG}"             # set but empty = vLLM's default sizes
PATCHES="${PATCHES:-$T_PATCHES}"
MAX_SEQS="${MAX_SEQS:-16}"
MAX_BATCHED="${MAX_BATCHED:-8192}"
EAGER="${EAGER:-0}"
RESTART="${RESTART:-no}"
TIMEOUT="${TIMEOUT:-900}"
PARSER="${PARSER:-muse}"
DRYRUN="${DRYRUN:-0}"
if [ "$ATTN_BACKEND" = "auto" ]; then ATTN_BACKEND=""; fi

# On where they work, unless set
T_HIA=0; T_RAM=0; T_MAXLEN=262144
if [ "$KV" = "int8_per_token_head" ] && [ "$ATTN_BACKEND" = "TRITON_ATTN" ]; then T_HIA=1; fi
HIA="${HIA:-$T_HIA}"
case "$HIA" in 0|1|full) ;; *) echo "ERROR: HIA=$HIA (use 0, 1 or full)"; exit 1 ;; esac
# HIA takes memory that vLLM does not plan for
if [ "$HIA" = "1" ]; then T_UTIL=0.92; T_RAM=9; T_MAXLEN=524288; fi
HIA_RAM="${HIA_RAM:-$T_RAM}"
UTIL="${UTIL:-$T_UTIL}"
MAXLEN="${MAXLEN:-$T_MAXLEN}"

KV_ARGS=()
DRAFT_KV=""
if [ "$KV" != "auto" ]; then KV_ARGS=(--kv-cache-dtype "$KV"); DRAFT_KV=',"kv_cache_dtype":"bfloat16"'; fi
SPEC_ARGS=()
if [ "$SPEC_K" != "0" ]; then
  SPEC_ARGS=(--speculative-config "{\"method\":\"dflash\",\"model\":\"/models/assistant\",\"num_speculative_tokens\":$SPEC_K$DRAFT_KV}")
fi
EAGER_ARGS=()
if [ "$EAGER" = "1" ]; then EAGER_ARGS=(--enforce-eager); fi
CG_ARGS=()
if [ -n "$CG_SIZES" ] && [ "$EAGER" != "1" ]; then
  CG_ARGS=(--compilation-config "{\"cudagraph_capture_sizes\":$CG_SIZES}")
fi
ATTN_ARGS=()
if [ -n "$ATTN_BACKEND" ]; then ATTN_ARGS=(--attention-backend "$ATTN_BACKEND"); fi

ARGS=(
  /models/model
  --served-model-name muse-glimmer-1.5-30b
  --tensor-parallel-size 2
  --max-model-len "$MAXLEN"
  --gpu-memory-utilization "$UTIL"
  --max-num-seqs "$MAX_SEQS"
  --max-num-batched-tokens "$MAX_BATCHED"
  --limit-mm-per-prompt "{\"image\":$IMAGES,\"video\":0}"
  --enable-auto-tool-choice
  --tool-call-parser "$PARSER"
  --reasoning-parser "$PARSER"
  ${SPEC_ARGS[@]+"${SPEC_ARGS[@]}"}
  ${KV_ARGS[@]+"${KV_ARGS[@]}"}
  ${ATTN_ARGS[@]+"${ATTN_ARGS[@]}"}
  ${CG_ARGS[@]+"${CG_ARGS[@]}"}
  ${EAGER_ARGS[@]+"${EAGER_ARGS[@]}"}
)

EXTRA_ENVS=()
for v in GLIMMER_Q4_A8_CFG_SMALL GLIMMER_Q4_A8_CFG_LARGE GLIMMER_Q4_A16_CFG_SMALL GLIMMER_Q4_A16_CFG_LARGE GLIMMER_Q4_SPLIT_K; do
  if [ -n "${!v:-}" ]; then EXTRA_ENVS+=(-e "$v=${!v}"); fi
done

# Patched vLLM files (diffs in patches/), mounted read-only over the image's copies.
PATCH_MOUNTS=()
if [ "$PATCHES" = "1" ]; then
  PATCH_MOUNTS=(
    -v "$D/overlay/streaming_parser_engine.py":"$V/parser/engine/streaming_parser_engine.py":ro
    -v "$D/overlay/prompt_logprob.py":"$V/v1/worker/gpu/sample/prompt_logprob.py":ro
    -v "$D/overlay/kv_cache_planning.py":"$V/v1/core/kv_cache_planning.py":ro
  )
fi

HIA_ARGS=()
START=()
if [ "$HIA" != "0" ]; then
  if [ "$KV" != "int8_per_token_head" ] || [ "$ATTN_BACKEND" != "TRITON_ATTN" ]; then
    echo "ERROR: HIA needs KV=int8_per_token_head and ATTN_BACKEND=TRITON_ATTN"; exit 1
  fi
  HIA_ARGS=(
    -v "$D/overlay/hia/gattn.py":"$V/v1/attention/ops/gattn.py":ro
    -v "$D/overlay/hia/hia.py":"$V/v1/attention/ops/hia.py":ro
    -v "$D/overlay/hia/hia_gen.py":"$V/v1/attention/ops/hia_gen.py":ro
    -v "$D/overlay/hia/hia_ram.py":"$V/v1/core/hia_ram.py":ro
    -v "$D/overlay/hia/hia_planes.py":"$V/v1/core/hia_planes.py":ro
    -v "$D/overlay/hia/hia_ladder.py":"$V/v1/core/hia_ladder.py":ro
    -v "$D/overlay/hia/hia_rules.py":"$V/v1/core/hia_rules.py":ro
    -v "$D/overlay/hia/hia_keep.py":"$V/v1/core/hia_keep.py":ro -v "$D/cache/kv":/kv -e VLLM_HIA_KEEP=/kv
    -v "$D/overlay/hia/triton_attn.py":"$V/v1/attention/backends/triton_attn.py":ro
    -v "$D/overlay/hia/model_runner.py":"$V/v1/worker/gpu/model_runner.py":ro
    -e VLLM_GATTN_LIB=/hialib/libgattn.so
  )
  ARGS+=(--enable-prompt-tokens-details)        # how much of a prompt was found in the cache
  if [ "$HIA" != "1" ] && [ "$HIA_RAM" != "0" ]; then echo "HIA_RAM needs HIA=1" >&2; exit 1; fi
  if [ "$HIA" = "1" ]; then
    HIA_ARGS+=(-e VLLM_HIA_PP_MIN="${VLLM_HIA_PP_MIN:-auto}" -e VLLM_HIA_PP_READ="${VLLM_HIA_PP_READ:-640,2048}"
               -e VLLM_HIA_TG="${VLLM_HIA_TG:-auto,768,4096,8}" -e VLLM_HIA_TG_SLOTS="${HIA_SLOTS:-4}"
               -v "$D/overlay/hia/calibrate.py":/hia/calibrate.py:ro --entrypoint python3)
    START=(/hia/calibrate.py)      # measures what is "auto", then runs vllm serve
    if [ "$HIA_RAM" != "0" ]; then
      HIA_ARGS+=(-e VLLM_HIA_RAM="$HIA_RAM" -e VLLM_HIA_RAM_KEEP="${HIA_RAM_KEEP:-320}" -e VLLM_HIA_RAM_POOL="${HIA_RAM_POOL:-}"
                 -e VLLM_HIA_RAM_SHORT="${HIA_RAM_SHORT:-64}" -e VLLM_HIA_RAM_MODE="${HIA_RAM_MODE:-}")
    fi
    if [ -n "${HIA_CTL:-}" ]; then
      HIA_ARGS+=(-v "$(cd "$HIA_CTL" && pwd)":/ctl:ro -e VLLM_HIA_TG_CTL=/ctl/tokens -e VLLM_HIA_CTL=/ctl/prompts)
    fi
  fi
fi

# NCCL_P2P_LEVEL=NVL: peer-to-peer over NVLink only; without NVLink NCCL falls back to host memory.
RUN=(
  docker run -d --name "$NAME" --restart "$RESTART"
  --gpus "\"device=$GPUS\"" --ipc=host
  -p "$PORT:8000"
  -e CUDA_VISIBLE_DEVICES=0,1 -e CUDA_DEVICE_ORDER=PCI_BUS_ID -e NCCL_P2P_LEVEL=NVL
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 -e DO_NOT_TRACK=1
  -e GLIMMER_Q4_ACT="$ACT" -e GLIMMER_Q4_A8_MIN_M="$A8_MIN_M" -e GLIMMER_Q4_GLOBAL_AMAX="$GLOBAL_AMAX"
  ${EXTRA_ENVS[@]+"${EXTRA_ENVS[@]}"}
  -v "$MODEL_DIR":/models/model:ro
  -v "$DRAFT_DIR":/models/assistant:ro
  -v "$D/overlay/glimmer_q4":"$P/glimmer_q4":ro
  -v "$D/overlay/glimmer_q4-0.1.dist-info":"$P/glimmer_q4-0.1.dist-info":ro
  -v "$D/overlay/muse_glimmer.py":"$V/model_executor/models/muse_glimmer.py":ro
  -v "$D/cache/hia":/hialib:ro -e GLIMMER_GEMM6_LIB=/hialib/libgemm6.so
  ${PATCH_MOUNTS[@]+"${PATCH_MOUNTS[@]}"}
  ${HIA_ARGS[@]+"${HIA_ARGS[@]}"}
  -v "$D/cache/dotcache":/root/.cache
  -v "$D/cache/triton":/root/.triton
  --log-opt max-size=50m --log-opt max-file=3
  "$IMAGE" ${START[@]+"${START[@]}"} "${ARGS[@]}"
)

SUMMARY="TIER=$TIER WEIGHTS=$WEIGHTS ACT=$ACT SPEC_K=$SPEC_K KV=$KV ATTN=${ATTN_BACKEND:-auto} UTIL=$UTIL CG=${CG_SIZES:-default} PATCHES=$PATCHES MAXLEN=$MAXLEN EAGER=$EAGER HIA=$HIA HIA_RAM=$HIA_RAM"
if [ "$DRYRUN" = "1" ]; then
  echo "# $SUMMARY"
  printf '%q ' "${RUN[@]}"; echo
  exit 0
fi

test -f "$MODEL_DIR/model-vision-bf16.safetensors" || { echo "ERROR: $MODEL_DIR is not converted (see README, and docs/HIA.md for WEIGHTS=q8 and q6)"; exit 1; }
free=$(awk '/^MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
if [ "$free" -lt $(( ${HIA_RAM%.*} * 2 + 8 )) ]; then echo "ERROR: ${free} GiB of RAM free, too little for HIA_RAM=$HIA_RAM on each of 2 GPUs and the server"; exit 1; fi
IFS=, read -r -a GPU_LIST <<< "$GPUS"
for g in "${GPU_LIST[@]}"; do
  used=$(nvidia-smi --id="$g" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  if [ "${used:-0}" -gt 1000 ]; then echo "ERROR: GPU $g has ${used} MiB in use"; exit 1; fi
done

mkdir -p "$D/cache/dotcache" "$D/cache/triton" "$D/cache/hia" "$D/cache/kv"
if [ "$HIA" != "0" ] && [ ! "$D/cache/hia/libgattn.so" -nt "$D/overlay/hia/gattn.cu" ]; then "$D/scripts/build_hia.sh" hia/gattn; fi
if [ "$WEIGHTS" = "q6" ] && [ ! "$D/cache/hia/libgemm6.so" -nt "$D/overlay/glimmer_q4/gemm6.cu" ]; then "$D/scripts/build_hia.sh" glimmer_q4/gemm6; fi
if docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then docker rm -f "$NAME" >/dev/null; fi

"${RUN[@]}" >/dev/null

echo "$(date +%T) started $NAME ($SUMMARY); waiting for :$PORT/health"
t0=$(date +%s)
while true; do
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    echo "$(date +%T) READY after $(( $(date +%s) - t0 ))s"
    docker logs "$NAME" 2>&1 | grep -iE "glimmer|kv cache|concurrency|speculative|dflash|memory|graph|compile|error|Using \[|attention \|" | tail -n 30 || true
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
