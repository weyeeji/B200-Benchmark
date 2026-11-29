#!/usr/bin/env bash
set -euo pipefail

shape=${1:?Missing shape}
concurrency=${2:-16}
directory="$(cd -- "$(dirname -- "$0")" && pwd)"
python=/home/user/Benchmark/.venv/bin/python
root="$(dirname "$directory")"
stamp="$(date -u +%Y%m%dT%H%M%S.%NZ)"
evidence="$root/runs/$stamp-$shape-C$concurrency-P01-P02"
mkdir -p "$evidence"
printf '%s\n' "$evidence"
cd "$directory"
"$python" -c 'from pathlib import Path; import sys,timed; metadata=timed.deployment(sys.argv[1]); output=Path(sys.argv[2]); timed.benchmark.write_json(output/"deployment.json", metadata); timed.benchmark.write_json(output/"benchmark-deployment.json", timed.project_deployment(metadata))' "$shape" "$evidence"
observations=()
if [[ "$shape" == 2p4d || "$shape" == 3p2x2d ]]; then observations+=(--decode-secondary); fi
exec "$python" "$directory/observe.py" --evidence "$evidence" "${observations[@]}" -- \
    "$python" -u /home/user/Benchmark/benchmark.py run --experiments P01 P02 \
    --concurrency "$concurrency" --url http://127.0.0.1:32300 \
    --metrics-url http://127.0.0.1:32302/metrics --model deepseek-ai/DeepSeek-V4.1-Flash-1017 \
    --seed 42 --dataset-nonce dsv41-flash-1017-agentx-duration-study \
    --deployment-info "$evidence/benchmark-deployment.json"
