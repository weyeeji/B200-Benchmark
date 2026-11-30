#!/usr/bin/env bash
set -euo pipefail

action=${1:?Use start, stop, or status}
shape=${2:?Use pp7, tp4, tp4-mtp, pd6-l1, pd6-l3, pd6-p4d2, or pd7-l1}
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
prefix="cq-glm53-$shape"
weights=/mnt/data/models/GLM-5.3-Flash-modelscope
sgl=lmsysorg/sglang@sha256:f7876bef696ccf9cf75a2bf7ccb82970f5fac577f082fb8ca95c9a59d2160eb5
vllm=sha256:cf5b2fdd087eb4f6d261736967cc5cde974bd22ff4df50365f8fa419b6b4c484
router=sha256:9a536551b69413a67d253d09f6a84716c961fa067cc7e749a4907b51114eae72
model=GLM-5.3-Flash

case "$shape" in
    pp7|tp4|tp4-mtp) roles=(engine) ;;
    pd6-l1|pd6-l3|pd6-p4d2|pd7-l1) roles=(router decode prefill) ;;
    *) printf 'Unsupported shape: %s\n' "$shape" >&2; exit 2 ;;
esac

case "$action" in
    stop)
        for role in "${roles[@]}"; do
            if docker inspect "$prefix-$role" >/dev/null 2>&1; then
                docker stop --timeout 20 "$prefix-$role"
            fi
        done
        exit 0
        ;;
    status)
        docker ps -a --filter "label=cq-b200.glm53=$shape" --format '{{.Names}}\t{{.Status}}'
        exit 0
        ;;
    start) ;;
    *) printf 'Unsupported action: %s\n' "$action" >&2; exit 2 ;;
esac

test -s "$weights/model.safetensors.index.json"
mkdir -p "$root/runs" "$root/deployment/cache"
exec 9>"$root/deployment/.launch.lock"
flock -n 9
used=$(nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader)
if [[ -n "$used" ]]; then
    printf 'GPU compute processes already active:\n%s\n' "$used" >&2
    exit 1
fi
for role in "${roles[@]}"; do
    if docker inspect "$prefix-$role" >/dev/null 2>&1; then
        docker rm "$prefix-$role" >/dev/null
    fi
done

dock=(docker run --detach --pull never --network host --label "cq-b200.glm53=$shape" --ulimit nofile=65536:524288)
offline=(-e HF_HUB_OFFLINE=1 -e HF_DATASETS_OFFLINE=1 --mount "type=bind,src=$weights,dst=/weights,readonly")

if [[ "$shape" != pd[67]-* ]]; then
    gpus='device=3,4,5,6'
    parallel=(--tp-size 4 --pp-size 1)
    partition=()
    if [[ "$shape" == pp7 ]]; then
        gpus='device=0,1,2,3,4,5,6'
        parallel=(--tp-size 1 --pp-size 7 --disable-overlap-schedule)
        # Stage zero has three dense layers. Give every stage six routed MoE layers.
        partition=(-e SGLANG_PP_LAYER_PARTITION=9,6,6,6,6,6,6)
    fi
    speculation=()
    if [[ "$shape" == tp4-mtp ]]; then
        speculation=(--speculative-algorithm EAGLE --speculative-num-steps 5
            --speculative-eagle-topk 1 --speculative-num-draft-tokens 6 --enable-linear-replayssm-spec)
    fi
    mkdir -p "$root/deployment/cache/sglang"
    "${dock[@]}" --name "$prefix-engine" --gpus "\"$gpus\"" --ipc=host \
        "${offline[@]}" "${partition[@]}" -e SGLANG_JIT_DEEPGEMM_PRECOMPILE=0 \
        --mount "type=bind,src=$root/deployment/cache/sglang,dst=/root/.cache/sglang" \
        --entrypoint python3 "$sgl" -m sglang.launch_server \
        --model-path /weights --served-model-name "$model" --trust-remote-code \
        --host 127.0.0.1 --port 32500 --context-length 1048576 "${parallel[@]}" \
        --kv-cache-dtype fp8_e4m3 --mem-fraction-static "${GLM_MEM_FRACTION:-0.84}" \
        --chunked-prefill-size 8192 --max-running-requests 96 --cuda-graph-max-bs-decode 64 \
        --cuda-graph-backend-prefill "${GLM_PREFILL_GRAPH:-disabled}" \
        --enable-metrics --enable-metrics-for-all-schedulers --enable-request-time-stats-logging --enable-cache-report \
        --reasoning-parser auto --tool-call-parser auto "${speculation[@]}"
    exit 0
fi

start_worker() {
    local role=$1 port=$2 sideport=$3 devices=$4 tp=$5 utilization=$6 maxseqs=$7 connector=$8
    shift 8
    local cache=/mnt/data/models/.cqzs-benchmark-runs/glm53-vllm-cache/$role
    local mounts=(--mount "type=bind,src=$cache,dst=/root/.cache/vllm")
    local trace_env=() trace_flags=()
    mkdir -p "$cache"
    if [[ "$role" == prefill && "$shape" == pd6-l3 ]]; then
        local tier=/mnt/data/models/.cqzs-benchmark-runs/glm53-cq-b200-l3/$stamp
        mkdir -p "$tier"
        mounts+=(--mount "type=bind,src=$tier,dst=/kvssd")
    fi
    if [[ "${GLM_PD_TRACE:-0}" == 1 ]]; then
        local trace_dir="$root/runs/pd-trace-$shape-$stamp"
        mkdir -p "$trace_dir"
        printf '%s\n' "$trace_dir" > "$root/runs/$shape-trace-dir.txt"
        mounts+=(--mount "type=bind,src=$root/benchmark,dst=/opt/cqtrace,readonly"
            --mount "type=bind,src=$trace_dir,dst=/logs/cqtrace")
        trace_env=(-e PYTHONPATH=/opt/cqtrace -e "CQ_PD_TRACE_ROLE=$role"
            -e "CQ_PD_TRACE_PATH=/logs/cqtrace/$role.jsonl" -e CQ_PD_TRACE_LIMIT=8
            -e CQ_PD_TRACE_ARM_FILE=/logs/cqtrace/armed)
        trace_flags=(--scheduler-cls pd_trace.TraceScheduler)
    fi
    "${dock[@]}" --name "$prefix-$role" "${offline[@]}" "${mounts[@]}" \
        --gpus "\"device=$devices\"" --shm-size=192g --cap-add IPC_LOCK --ulimit memlock=-1:-1 \
        -e NCCL_CUMEM_ENABLE=1 -e VLLM_KV_CACHE_LAYOUT=BLHNC -e VLLM_SSM_CONV_STATE_LAYOUT=DS \
        -e VLLM_NIXL_SIDE_CHANNEL_HOST=127.0.0.1 -e "VLLM_NIXL_SIDE_CHANNEL_PORT=$sideport" \
        -e VLLM_HOST_IP=127.0.0.1 -e VLLM_DEEP_GEMM_WARMUP=skip -e VLLM_USE_RUST_FRONTEND=1 \
        -e UCX_NET_DEVICES=all -e UCX_TLS=cuda_ipc,cuda_copy,sm,tcp,self \
        -e VLLM_CACHE_ROOT=/root/.cache/vllm -e VLLM_ENGINE_READY_TIMEOUT_S=2400 "${trace_env[@]}" \
        --entrypoint vllm "$vllm" serve /weights --host 127.0.0.1 --port "$port" \
        --served-model-name "$model" --tokenizer-mode glm5_next --language-model-only --trust-remote-code \
        --tensor-parallel-size "$tp" --max-model-len 1048576 --kv-cache-dtype fp8 --block-size 4352 \
        --gpu-memory-utilization "$utilization" --max-num-batched-tokens 8704 --max-num-seqs "$maxseqs" \
        --enable-chunked-prefill --enable-prefix-caching --no-disable-hybrid-kv-cache-manager \
        --enable-prompt-tokens-details --enable-auto-tool-choice --tool-call-parser glm47 --reasoning-parser glm47 \
        --enable-request-id-headers --kv-transfer-config "$connector" "${trace_flags[@]}" "$@"
}

producer='{"kv_connector":"NixlConnector","kv_role":"kv_producer","kv_buffer_device":"cuda","kv_load_failure_policy":"fail"}'
consumer='{"kv_connector":"NixlConnector","kv_role":"kv_consumer","kv_buffer_device":"cuda","kv_load_failure_policy":"fail"}'
stamp=$(date -u +%Y%m%dT%H%M%S.%NZ)
p_extra=(--enforce-eager --kv-cache-memory-bytes 15032385536)
if [[ "$shape" == pd6-l3 ]]; then
    producer='{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_buffer_device":"cuda","kv_load_failure_policy":"fail","kv_connector_extra_config":{"connectors":[{"kv_connector":"NixlConnector","kv_role":"kv_producer","kv_buffer_device":"cuda","kv_load_failure_policy":"fail"},{"kv_connector":"OffloadingConnector","kv_role":"kv_both","kv_connector_extra_config":{"spec_name":"TieringOffloadingSpec","cpu_bytes_to_use":42949672960,"blocks_per_chunk":1,"eviction_policy":"lru","secondary_tiers":[{"type":"fs","root_dir":"/kvssd","n_read_threads":16,"n_write_threads":8}]}}]}}'
fi
p_devices='0,1'
p_tp=2
p_util=0.97
d_devices='3,4,5,6'
d_tp=4
d_util=0.90
d_sideport=32512
if [[ "$shape" == pd6-p4d2 ]]; then
    p_devices='3,4,5,6'
    p_tp=4
    d_devices='0,1'
    d_tp=2
    # The TP2 target weights use ~150.8 GiB per B200. Allow the normal KV
    # sizing pass to account for Decode activation and graph memory.
    d_util=0.97
elif [[ "$shape" == pd7-l1 ]]; then
    p_devices='0,1,2'
    p_tp=1
    p_util=0.95
    d_sideport=32514
    p_extra+=(--data-parallel-size 3 --data-parallel-size-local 3 --data-parallel-backend mp
        --data-parallel-address 127.0.0.1 --data-parallel-rpc-port 32570 --api-server-count 1
        --enable-expert-parallel --moe-backend "${GLM_PREFILL_MOE_BACKEND:-auto}")
fi
start_worker prefill 32501 32511 "$p_devices" "$p_tp" "$p_util" 32 "$producer" "${p_extra[@]}"
start_worker decode 32502 "$d_sideport" "$d_devices" "$d_tp" "$d_util" 64 "$consumer" \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' --max-cudagraph-capture-size 64
"${dock[@]}" --name "$prefix-router" -e CUDA_VISIBLE_DEVICES= --entrypoint vllm-router "$router" \
    --vllm-pd-disaggregation --prefill http://127.0.0.1:32501 --decode http://127.0.0.1:32502 \
    --kv-connector nixl --prefill-policy cache_aware --decode-policy round_robin \
    --host 127.0.0.1 --port 32500 --prometheus-port 32504 --prometheus-host 127.0.0.1 \
    --request-timeout-secs 630 --worker-startup-timeout-secs 1200 --disable-retries
