#!/usr/bin/env bash
# Stop and remove the vLLM Glimmer container (only this one).
set -u
NAME="${NAME:-muse-glimmer-vllm}"
docker stop -t 30 "$NAME" >/dev/null 2>&1 && echo "stopped $NAME" || echo "$NAME not running"
docker rm "$NAME" >/dev/null 2>&1 || true
