#!/usr/bin/env bash
# Roll back to whatever served the port before: stop vLLM, then `docker start` the previous
# container (left stopped, not removed, when you switched) and wait for its /health.
#
#   PREV=my-llamacpp-container ./scripts/rollback.sh
set -u
D="$(cd "$(dirname "$0")/.." && pwd)"
PORT="${PORT:-8021}"
PREV="${PREV:?set PREV to the container name that served :$PORT before}"
"$D/scripts/stop.sh"
sleep 3
docker start "$PREV" >/dev/null && echo "started $PREV"
for i in $(seq 1 120); do
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then echo "$PREV READY after $((i*3))s"; exit 0; fi
  sleep 3
done
echo "WARNING: $PREV not healthy after 360s"; docker logs --tail 40 "$PREV" 2>&1; exit 1
