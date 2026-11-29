#!/usr/bin/env bash
set -euo pipefail

shape=${1:?Missing serving shape}
kind=${2:?Missing smoke, fixed, prefix, or timed}
shift 2
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
project=$(cd -- "$root/../.." && pwd)
python="$project/.venv/bin/python"
scripts="$root/benchmark"
evidence="$root/runs/$(date -u +%Y%m%dT%H%M%S.%NZ)-$shape-$kind"
mkdir -p "$evidence"
printf '%s\n' "$evidence"
if [[ "$shape" == pd[67]-* ]]; then
    roles=(prefill decode router)
else
    roles=(engine)
fi
for role in "${roles[@]}"; do
    docker inspect --format '{{json .Config.Image}} {{json .Path}} {{json .Args}} {{json .HostConfig.DeviceRequests}} {{json .State.StartedAt}}' \
        "cq-glm53-$shape-$role" > "$evidence/deployment-$role.txt"
done

case "$kind" in
    smoke)
        args=("$python" -u "$scripts/fixed.py" --output "$evidence/fixed" --concurrency 1
            --experiment P01 --warmup 0 --max-requests 1)
        ;;
    fixed)
        args=("$python" -u "$scripts/fixed.py" --output "$evidence/fixed")
        ;;
    prefix)
        args=("$python" -u "$scripts/prefix_probe.py" --output "$evidence/prefix")
        ;;
    timed)
        args=("$python" -u "$scripts/timed.py" run --shape "$shape" --evidence "$evidence")
        ;;
    *) printf 'Unsupported workload: %s\n' "$kind" >&2; exit 2 ;;
esac
if [[ "$kind" != timed ]]; then
    if [[ "$shape" == pd[67]-* ]]; then args+=(--request-id-field request_id); else args+=(--request-id-field rid); fi
fi
exec "$python" -u "$scripts/collect.py" --shape "$shape" --evidence "$evidence" -- "${args[@]}" "$@"
