#!/usr/bin/env bash
set -euo pipefail

shape=${1:?Missing shape}
concurrency=${2:-64}
directory="$(cd -- "$(dirname -- "$0")" && pwd)"
experiment="$(dirname "$directory")"
python=/home/user/Benchmark/.venv/bin/python

evidence="$experiment/runs/$(date -u +%Y%m%dT%H%M%S.%NZ)-$shape-smoke"
mkdir -p "$evidence"
printf 'Smoke evidence %s\n' "$evidence"
"$python" -u "$directory/smoke.py" "$shape" > "$evidence/smoke.json" 2> "$evidence/smoke.log"
exec "$directory/run-timed.sh" "$shape" "$concurrency" 900
