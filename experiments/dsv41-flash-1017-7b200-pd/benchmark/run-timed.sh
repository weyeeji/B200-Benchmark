#!/usr/bin/env bash
set -euo pipefail

shape=${1:?Missing shape}
concurrency=${2:?Missing concurrency}
duration=${3:?Missing duration}
directory="$(cd -- "$(dirname -- "$0")" && pwd)"
experiment="$(dirname "$directory")"
project=/home/user/Benchmark
python="$project/.venv/bin/python"
stamp="$(date -u +%Y%m%dT%H%M%S.%NZ)"
evidence="$experiment/runs/$stamp-$shape-C$concurrency-${duration}s"
mkdir -p "$evidence"
printf '%s\n' "$evidence"
observations=()
if [[ "$shape" == 2p4d || "$shape" == 3p2x2d ]]; then observations+=(--decode-secondary); fi
case "${DSV41_P_CACHE_CONTROL_TAG:-l2}" in
    l2-write-through|l3-file-write-through)
        observations+=(--block-device dm-1 --block-device nvme1n1 --block-device nvme2n1
                       --block-device nvme3n1 --block-device nvme4n1)
        ;;
esac
exec "$python" "$directory/observe.py" --evidence "$evidence" "${observations[@]}" -- \
    "$python" -u "$directory/timed.py" run --shape "$shape" --concurrency "$concurrency" \
    --duration "$duration" --evidence "$evidence"
