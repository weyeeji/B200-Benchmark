#!/usr/bin/env bash
set -euo pipefail

shape=${1:?Missing shape}
mode=${2:?Missing cache mode}
tokens=${3:-16384}
suffix=${4:-0}
store_subdir=${5:-}
directory="$(cd -- "$(dirname -- "$0")" && pwd)"
runs="$(dirname "$directory")/runs"
python=/home/user/Benchmark/.venv/bin/python

stamp="$(date -u +%Y%m%dT%H%M%S.%NZ)"
output="$runs/$stamp-$shape-$mode-prefix-lab"
mkdir -p "$output"
printf '%s\n' "$output"
storage=()
cold_pages=()
attribution=()
case "$mode" in
    l2)
        namespace="$("$python" -c 'import secrets; print(secrets.token_hex(8))')"
        printf '%s\n' "$namespace" > "$runs/cache-trial-namespace.txt"
        printf '%s\n' "$output/probe" > "$runs/cache-trial-l2-probe.txt"
        expected=cold
        ;;
    l3)
        namespace=$(<"$runs/cache-trial-namespace.txt")
        expected=l3
        cold_control=$(<"$runs/cache-trial-l2-probe.txt")
        attribution=(--gateway-aggregate-tier --isolated --cold-control-run "$cold_control")
        store="/mnt/data/deepseek-v41/cq-b200-agentx-l3/$shape"
        if [[ -n "$store_subdir" ]]; then
            [[ "$store_subdir" =~ ^proof-[0-9A-Za-z]{1,40}$ ]] || exit 2
            store="$store/$store_subdir"
            cold_pages+=(--require-block-read)
        fi
        storage=(--storage-dir "$store"
            --block-device dm-1 --block-device nvme1n1 --block-device nvme2n1
            --block-device nvme3n1 --block-device nvme4n1)
        if [[ -z "$(find "$store" -type f -name '*.bin' -print -quit)" ]]; then
            cold_pages+=(--drop-file-page-cache)
        fi
        ;;
    *) printf 'Unknown cache mode: %s\n' "$mode" >&2; exit 2 ;;
esac
"$python" "$directory/cache-pressure.py" seed --expect "$mode" --namespace "$namespace" \
    --tokens "$tokens" --output "$output/seed" "${storage[@]}"
"$python" "$directory/l3_control.py" "$shape" flush
"$python" "$directory/cache-pressure.py" probe --expect "$expected" --namespace "$namespace" \
    --tokens "$tokens" --probe-suffix-tokens "$suffix" --seed-run "$output/seed" --output "$output/probe" \
    "${storage[@]}" "${cold_pages[@]}" "${attribution[@]}"
