#!/usr/bin/env bash
set -euo pipefail

shape=${1:?Missing shape}
concurrency=${2:?Missing concurrency}
directory="$(cd -- "$(dirname -- "$0")" && pwd)"
python=/home/user/Benchmark/.venv/bin/python
root="$(dirname "$directory")"
stamp="$(date -u +%Y%m%dT%H%M%S.%NZ)"
evidence="$root/runs/$stamp-$shape-C$concurrency-finite"
mkdir -p "$evidence"
printf '%s\n' "$evidence"
cd "$directory"
"$python" -c 'import json,sys,timed; print(json.dumps(timed.deployment(sys.argv[1]),indent=2))' "$shape" > "$evidence/deployment.json"
observations=()
metrics=(--metrics-url http://127.0.0.1:32301/metrics --metrics-url http://127.0.0.1:32302/metrics)
if [[ "$shape" == 2p4d || "$shape" == 3p2x2d ]]; then
    observations+=(--decode-secondary)
    metrics+=(--metrics-url http://127.0.0.1:32305/metrics)
fi
export AIPERF_HTTP_X_SMG_ROUTING_KEY_FROM_CORRELATION_ID=true
export CQ_B200_SSE_ID_LOG="$evidence/response-ids.jsonl"
shift 2
result=0
"$python" "$directory/observe.py" --evidence "$evidence" "${observations[@]}" \
    --worker-log-prefix "dsv41-agentx-$shape" -- \
    "$python" -u "$directory/finite_replay.py" run --output "$evidence/replay" \
    --url http://127.0.0.1:32300 --model deepseek-ai/DeepSeek-V4.1-Flash-1017 \
    --concurrency "$concurrency" --seed 42 --trace-idle-seconds 300 --system-idle-seconds 10 \
    "${metrics[@]}" "$@" || result=$?
if [[ -s "$evidence/replay/formal/profile_export.jsonl" ]]; then
    if ! "$python" "$directory/harvest.py" "$evidence" --finite --offline >"$evidence/harvest.log" 2>&1; then
        printf 'Finite replay stage evidence failed. Inspect %s\n' "$evidence/harvest.log" >&2
    fi
fi
exit "$result"
