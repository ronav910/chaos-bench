#!/usr/bin/env bash
# Runs the whole loop: an API, the proxy in front of it, an agent, then the report.
# Needs the proxy installed: pip install . from the repo root.
set -euo pipefail
cd "$(dirname "$0")"
API_PORT=${API_PORT:-8100}
PROXY_PORT=${PROXY_PORT:-9100}
PYTHON=${PYTHON:-python3}

rm -f faults.jsonl
sed "s/127.0.0.1:8100/127.0.0.1:$API_PORT/" faults.json > .faults.run.json
"$PYTHON" api.py "$API_PORT" &
API=$!
disown "$API"  # stop bash reporting it as killed at the end
chaosbench-proxy --config .faults.run.json --port "$PROXY_PORT" > proxy.out 2>&1 &
PROXY=$!
trap 'kill $API $PROXY 2>/dev/null || true; rm -f .faults.run.json' EXIT

# Wait until both ports accept connections. No HTTP request, so the proxy counts none.
for port in "$API_PORT" "$PROXY_PORT"; do
  for _ in $(seq 50); do
    (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null && break
    sleep 0.2
  done
done

echo "== The agent runs through the proxy"
claimed=$("$PYTHON" agent.py "http://127.0.0.1:$PROXY_PORT")
echo "agent claims: $claimed"

kill -TERM "$PROXY" && wait "$PROXY" || true
echo
echo "== The report"
chaosbench-report faults.jsonl --claimed "$claimed" --check-http "http://127.0.0.1:$API_PORT/check"
