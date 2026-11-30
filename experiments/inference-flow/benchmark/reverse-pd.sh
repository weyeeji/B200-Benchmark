#!/usr/bin/env bash
set -euo pipefail

finite_dir=${1:?Pass the preceding DeepSeek finite run directory}
evidence=${2:?Pass a new campaign evidence directory}
project=$(cd -- "$(dirname -- "$0")/../../.." && pwd)
deepseek="$project/experiments/dsv41-flash-1017-7b200-pd"
glm="$project/experiments/glm-53-flash-7b200"
python="$project/.venv/bin/python"

test -d "$finite_dir/replay/formal"
mkdir -p "$evidence"
printf '%s\n' "$finite_dir" > "$evidence/preceding-finite.txt"
exec 9>"$project/experiments/inference-flow/runs/reverse-pd.lock"
flock -n 9

mark() {
    printf '%s %s\n' "$(date --iso-8601=seconds)" "$*" | tee -a "$evidence/progress.log"
}

startup() {
    local prefix=$1 model=$2 role
    for role in prefill decode; do
        docker logs --timestamps "$prefix-$role" 2>&1 | grep -Ei \
            'weight.*(mem|load)|KV cache|memory pool|cuda graph|max_total_num_tokens|max_running_requests|GPU KV|Mamba cache|transfer engine' \
            > "$evidence/$model-$role-startup.txt" || true
    done
    nvidia-smi --query-gpu=index,memory.used,memory.total,power.draw,clocks.sm --format=csv \
        > "$evidence/$model-startup-gpu.csv"
}

last_step() {
    rc=$?
    if ((rc != 0)); then
        mark "campaign_interrupted exit=$rc"
    fi
}
trap last_step EXIT

mark 'waiting_for_finite_observer'
deadline=$((SECONDS + 1800))
while [[ ! -s "$finite_dir/observer-status.json" ]]; do
    if ((SECONDS >= deadline)); then
        mark 'finite_observer_did_not_close'
        exit 3
    fi
    sleep 5
done
cp "$finite_dir/observer-status.json" "$evidence/preceding-finite-observer.json"

mark 'deepseek_switch_to_4p2d'
"$deepseek/deployment/launch.sh" 3p2x2d stop > "$evidence/deepseek-stop.log" 2>&1
DSV41_P_FRACTION=0.82 DSV41_D_RUNNING=64 DSV41_P_WRITE_POLICY=write_back \
    "$deepseek/deployment/launch.sh" 4p2d start > "$evidence/deepseek-launch.log" 2>&1
"$python" -u "$deepseek/benchmark/smoke.py" 4p2d --timeout 900 \
    > "$evidence/deepseek-smoke.json" 2> "$evidence/deepseek-smoke.log"
startup dsv41-agentx-4p2d deepseek

mark 'deepseek_agentx_c68_900s'
ds_exit=0
DSV41_P_CACHE_CONTROL_TAG=l2 "$deepseek/benchmark/run-timed.sh" 4p2d 68 900 \
    > "$evidence/deepseek-timed.log" 2>&1 || ds_exit=$?
ds_run=$(head -n 1 "$evidence/deepseek-timed.log")
printf '%s\n' "$ds_run" > "$evidence/deepseek-timed.txt"
mark "deepseek_measurement_exit=$ds_exit run=$ds_run"
"$python" "$deepseek/benchmark/summarize.py" "$ds_run" >> "$evidence/deepseek-timed.log" 2>&1 || \
    mark 'deepseek_summary_failed'
"$python" "$deepseek/benchmark/harvest.py" "$ds_run" >> "$evidence/deepseek-timed.log" 2>&1 || \
    mark 'deepseek_stage_pairing_failed'

mark 'glm_switch_to_4p2d'
"$deepseek/deployment/launch.sh" 4p2d stop >> "$evidence/deepseek-stop.log" 2>&1
GLM_PD_TRACE=1 "$glm/deployment/launch.sh" start pd6-p4d2 > "$evidence/glm-launch.log" 2>&1
"$glm/deployment/await-ready.sh" pd6-p4d2 1200 > "$evidence/glm-ready.log" 2>&1
"$glm/benchmark/run.sh" pd6-p4d2 smoke --nonce glm-same-prompt-v1 > "$evidence/glm-smoke.log" 2>&1
startup cq-glm53-pd6-p4d2 glm

mark 'glm_agentx_c8_900s'
glm_exit=0
"$glm/benchmark/run.sh" pd6-p4d2 timed --concurrency 8 > "$evidence/glm-timed.log" 2>&1 || glm_exit=$?
glm_run=$(head -n 1 "$evidence/glm-timed.log")
printf '%s\n' "$glm_run" > "$evidence/glm-timed.txt"
mark "glm_measurement_exit=$glm_exit run=$glm_run"

trace_dir=$(cat "$glm/runs/pd6-p4d2-trace-dir.txt")
touch "$trace_dir/armed"
if "$glm/benchmark/run.sh" pd6-p4d2 prefix --length 32768 --output-tokens 64 --nonce glm53-layer-reuse-v1 \
        > "$evidence/glm-prefix.log" 2>&1; then
    prefix_run=$(head -n 1 "$evidence/glm-prefix.log")
    readable_trace="$evidence/glm-prefix-readable"
    (umask 077; mkdir "$readable_trace" || exit
        for role in prefill decode; do
            docker exec "cq-glm53-pd6-p4d2-$role" cat "/logs/cqtrace/$role.jsonl" \
                > "$readable_trace/$role.jsonl" || exit
        done) && "$python" "$glm/benchmark/pd_trace_readout.py" "$readable_trace" "$prefix_run" \
        --output "$evidence/glm-prefix-stages.json" || mark 'glm_prefix_stage_pairing_failed'
else
    mark 'glm_prefix_probe_failed'
fi

"$python" "$glm/benchmark/readout.py" "$glm/runs" --output "$evidence/glm-run-index.json"
mark "campaign_finished deepseek_exit=$ds_exit glm_exit=$glm_exit"
