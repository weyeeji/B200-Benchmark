#!/usr/bin/env bash
set -euo pipefail

scenario=${1:?Missing deployment shape}
action=${2:?Missing deployment action}
directory="$(cd -- "$(dirname -- "$0")" && pwd)"
prior=/home/user/Benchmark/experiments/dsv41-flash-1017-4b200-pd/sglang
image=lmsysorg/sglang@sha256:f7876bef696ccf9cf75a2bf7ccb82970f5fac577f082fb8ca95c9a59d2160eb5
model=deepseek-ai/DeepSeek-V4.1-Flash-1017
weights=/mnt/data/models/DeepSeek-V4.1-Flash-1017-modelscope
prefix="dsv41-agentx-$scenario"
transport=${DSV41_PD_TRANSPORT:-nvlink}
prefill_port=32301
decode_port=32302
secondary_port=32305
bootstrap_port=32303
router_port=32300
router_metrics_port=32304
l3_trial=${DSV41_L3_TRIAL:-0}
l3_boot=${DSV41_L3_BOOT_FILE:-0}
l3_host="/mnt/data/deepseek-v41/cq-b200-agentx-l3/$scenario"
l3_key="$directory/../runs/.$scenario-hicache-admin"
l3_settings='{"file_storage_path":"/hicache-l3","max_size":"16Gi","min_free_space":"64Gi","prefetch_threshold":256,"prefetch_timeout_base":0.5,"prefetch_timeout_per_ki_token":0.02}'

case "$scenario" in
    2p4d) prefill_gpus=(0 1); decode_gpus=(3 4 5 6); prefill_numa=0; decode_numa=1 ;;
    3p4d|3p2x2d) prefill_gpus=(0 1 2); decode_gpus=(3 4 5 6); prefill_numa=0; decode_numa=1 ;;
    4p2d) prefill_gpus=(3 4 5 6); decode_gpus=(0 1); prefill_numa=1; decode_numa=0 ;;
    2p2d) prefill_gpus=(3 4); decode_gpus=(5 6); prefill_numa=1; decode_numa=1 ;;
    *) printf 'Unknown deployment: %s\n' "$scenario" >&2; exit 2 ;;
esac

replicated_decode=0
attention_dp_enabled=0
[[ "$scenario" != 2p4d && "$scenario" != 3p2x2d ]] || replicated_decode=1
[[ "$scenario" == 2p4d || "$scenario" == 2p2d ]] || attention_dp_enabled=1

case "$transport" in
    nvlink)
        transfer=(
            --env SGLANG_MOONCAKE_CUSTOM_MEM_POOL=INTRA_NODE_NVLINK
            --env MC_INTRANODE_NVLINK=true
            --env SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS=0
        )
        ;;
    tcp)
        transfer=(
            --env MOONCAKE_PROTOCOL=tcp --env MC_FORCE_TCP=1
            --env MC_TCP_MAX_QUEUED_TRANSFERS_PER_PEER=262144
            --env MC_TCP_MAX_PENDING_ADMISSIONS_PER_PEER=262144
        )
        ;;
    *) printf 'Unknown transport: %s\n' "$transport" >&2; exit 2 ;;
esac

common=(
    --detach --pull=never --init --network host --ipc host
    --ulimit nofile=65536:524288 --stop-timeout 120
    --log-opt max-size=150m --log-opt max-file=6
    --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1
    --label cq-b200.experiment=dsv41-flash-1017-7b200-pd
)

engine_command() {
    local name="$1" role="$1" port numa cpus fraction running graph tails gpu base=0
    local attention_dp=1 expert_parallel chunk=${DSV41_P_CHUNK:-16384}
    local -a assigned devices=() extra=() cache_options=()
    local -a entrypoint=(--entrypoint python3 "$image" -m sglang.launch_server)
    if [[ "$role" == prefill ]]; then
        port=$prefill_port
        numa=$prefill_numa
        assigned=("${prefill_gpus[@]}")
        if [[ "$scenario" == 3p4d || "$scenario" == 3p2x2d ]]; then
            # Large batched prefill needs a separate MoE workspace budget.
            fraction=${DSV41_P_FRACTION:-0.82}
        else
            fraction=${DSV41_P_FRACTION:-0.92}
        fi
        running=${DSV41_P_RUNNING:-64}
        graph=16
        tails=256
        extra=(
            --disaggregation-bootstrap-port "$bootstrap_port" --schedule-policy hrrn
            --enable-hierarchical-cache --hicache-ratio "${DSV41_P_HICACHE_RATIO:-1.5}"
            --hicache-write-policy "${DSV41_P_WRITE_POLICY:-write_back}" --hicache-io-backend kernel
            --hicache-mem-layout layer_first
        )
        if [[ "$l3_trial" == 1 ]]; then
            cache_options=(
                --mount "type=bind,src=$l3_host,dst=/hicache-l3"
                --mount "type=bind,src=$l3_key,dst=/run/cq-b200-hicache-key,readonly"
            )
            entrypoint=(--entrypoint bash "$image" -c
                'exec python3 -m sglang.launch_server "$@" --admin-api-key "$(cat /run/cq-b200-hicache-key)"' --)
        fi
        if [[ "$l3_boot" == 1 ]]; then
            extra+=(--hicache-storage-backend file
                     --hicache-storage-prefetch-policy "${DSV41_L3_BOOT_PREFETCH_POLICY:-timeout}"
                     --hicache-storage-backend-extra-config "$l3_settings")
        fi
    else
        role=decode
        port=$decode_port
        numa=$decode_numa
        assigned=("${decode_gpus[@]}")
        fraction=${DSV41_D_FRACTION:-0.91}
        running=${DSV41_D_RUNNING:-128}
        graph=${DSV41_D_GRAPH:-96}
        tails=0
        extra=(--decode-log-interval 20)
        if [[ "$replicated_decode" == 1 ]]; then
            if [[ "$scenario" == 2p4d ]]; then
                running=${DSV41_D_RUNNING:-96}
                graph=${DSV41_D_GRAPH:-64}
            else
                running=${DSV41_D_RUNNING:-64}
            fi
            if [[ "$name" == decode-secondary ]]; then
                assigned=(5 6)
                port=$secondary_port
            else
                assigned=(3 4)
            fi
        fi
    fi
    expert_parallel=${#assigned[@]}
    if [[ "$attention_dp_enabled" == 1 ]]; then
        attention_dp=${#assigned[@]}
        extra+=(--attn-dp-size "$attention_dp" --enable-dp-lm-head)
        # The DP workers derive six ZMQ sockets from this explicit rendezvous.
        # The API ports are adjacent, so the default derived ranges overlap.
        if [[ "$role" == prefill ]]; then
            extra+=(--dist-init-addr 127.0.0.1:32710 --load-balance-method total_requests)
        elif [[ "$name" == decode-secondary ]]; then
            extra+=(--dist-init-addr 127.0.0.1:32750)
        else
            extra+=(--dist-init-addr 127.0.0.1:32730)
        fi
        if [[ "$role" == prefill && ( "$scenario" == 3p4d || "$scenario" == 3p2x2d ) ]]; then
            expert_parallel=1
        fi
        chunk=$((chunk * attention_dp))
    fi
    case "$numa" in
        0) cpus=0-71,144-215 ;;
        1) cpus=72-143,216-287 ;;
    esac
    if [[ "$replicated_decode" == 1 && "$role" == decode ]]; then
        if [[ "$name" == decode-secondary ]]; then
            cpus=108-143,252-287
        else
            cpus=72-107,216-251
        fi
    fi
    if [[ "$transport" == nvlink ]]; then
        local -a visible
        mapfile -t visible < <(printf '%s\n' "${prefill_gpus[@]}" "${decode_gpus[@]}" | sort -n)
        for gpu in "${visible[@]}"; do
            devices+=(--device "nvidia.com/gpu=$gpu")
            [[ "$gpu" != "${assigned[0]}" ]] || base=$((${#devices[@]} / 2 - 1))
        done
        extra+=(--base-gpu-id "$base")
        if [[ "$role" == decode ]]; then
            devices+=(--pid "container:$prefix-prefill")
        fi
    else
        for gpu in "${assigned[@]}"; do
            devices+=(--device "nvidia.com/gpu=$gpu")
        done
    fi
    command=(
        docker run "${common[@]}" --name "$prefix-$name"
        --cpuset-cpus "$cpus" --cpuset-mems "$numa"
        "${devices[@]}" "${transfer[@]}" "${cache_options[@]}"
        --mount "type=bind,src=$weights,dst=/weights,readonly"
        --mount "type=bind,src=$directory/cache/$name,dst=/root/.cache/sglang"
        --mount "type=bind,src=$prior/overlay/mxfp4_flashinfer_trtllm_moe.py,dst=/sgl-workspace/sglang/python/sglang/srt/layers/quantization/mxfp4_flashinfer_trtllm_moe.py,readonly"
        --mount "type=bind,src=$prior/mooncake-recovery/sitepackages,dst=/opt/cq-b200/mooncake,readonly"
        --env PYTHONPATH=/opt/cq-b200/mooncake --env CUDA_DEVICE_ORDER=PCI_BUS_ID
        --env SGLANG_RAGGED_VERIFY_MODE=static
        --env SGLANG_ENABLE_METRICS_DEVICE_TIMER="${DSV41_STAGE_TIMING:-1}"
        --env SGLANG_SIMULATE_ACC_LEN=3.5 --env SGLANG_SIMULATE_ACC_METHOD=match-expected
        --env SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token --env SGLANG_SIMULATE_ACC_GREEDY=0
        --env SGLANG_DEFAULT_THINKING=1 --env SGLANG_DSV41_REASONING_EFFORT=high
        --env SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1 --env SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT=per_rank
        --env SGLANG_TIMEOUT_KEEP_ALIVE=900
        "${entrypoint[@]}"
        --host 127.0.0.1 --port "$port"
        --model-path /weights --served-model-name "$model" --trust-remote-code
        --language-model-only --context-length 1048576
        --tensor-parallel-size "${#assigned[@]}" --expert-parallel-size "$expert_parallel"
        --dsv4-attn-backend flashmla_mega --kv-cache-dtype fp8_e4m3
        --moe-a2a-backend none --moe-runner-backend flashinfer_mxfp4
        --speculative-moe-runner-backend flashinfer_mxfp4
        --chunked-prefill-size "$chunk" --max-prefill-tokens "${DSV41_P_CHUNK:-16384}"
        --cuda-graph-backend-prefill disabled --cuda-graph-max-bs-decode "$graph"
        --max-running-requests "$running" --mem-fraction-static "$fraction" --swa-prefix-tails "$tails"
        --speculative-algorithm DSPARK --speculative-dspark-block-size 5
        --reasoning-parser auto --tool-call-parser auto --enable-cache-report --enable-metrics
        --enable-request-time-stats-logging --watchdog-timeout 3600
        --disaggregation-mode "$role" --disaggregation-transfer-backend mooncake
        "${extra[@]}"
    )
}

decode_urls=(--decode "http://127.0.0.1:$decode_port")
router_options=()
if [[ "$replicated_decode" == 1 ]]; then
    decode_urls+=(--decode "http://127.0.0.1:$secondary_port")
    if [[ "$scenario" == 2p4d ]]; then decode_urls+=(--decode-policy round_robin); fi
fi
if [[ "$attention_dp_enabled" == 1 ]]; then
    router_options+=(--dp-aware)
fi
router=(
    docker run "${common[@]}" --name "$prefix-router"
    --mount "type=bind,src=$weights,dst=/weights,readonly"
    --entrypoint /opt/sglang/bin/sglang-router "$image" launch
    --host 127.0.0.1 --port "$router_port"
    --prometheus-host 127.0.0.1 --prometheus-port "$router_metrics_port"
    --pd-disaggregation --prefill "http://127.0.0.1:$prefill_port" "$bootstrap_port"
    "${decode_urls[@]}" --policy cache_aware "${router_options[@]}"
    --worker-startup-timeout-secs 3600 --connect-timeout-secs 900
    --request-timeout-secs 14400 --disable-retries --request-id-headers x-request-id
)

start_engine() {
    local role="$1" library seed_role="${1%-secondary}"
    test -r "$weights/config.json"
    test -r "$weights/model.safetensors.index.json"
    test -r "$prior/overlay/mxfp4_flashinfer_trtllm_moe.py"
    test -d "$prior/mooncake-recovery/sitepackages"
    if [[ "$role" == prefill && "$l3_trial" == 1 ]]; then
        install -d -m 750 "$l3_host"
        if [[ ! -s "$l3_key" ]]; then
            (umask 077; python3 -c 'import secrets; print(secrets.token_hex(32))' > "$l3_key")
        fi
    fi
    mkdir -p "$directory/cache/$role"
    for library in deep_gemm tilelang; do
        if [[ ! -d "$directory/cache/$role/$library" && -d "$prior/cache/$seed_role/$library" ]]; then
            cp -a --reflink=auto "$prior/cache/$seed_role/$library" "$directory/cache/$role/"
        fi
    done
    engine_command "$role"
    "${command[@]}"
}

check_resources() {
    local selected owners listeners
    selected=$(IFS=,; printf '%s,' "${prefill_gpus[@]}"; printf '%s' "${decode_gpus[*]}")
    owners=$(nvidia-smi -i "$selected" --query-compute-apps=pid --format=csv,noheader,nounits)
    if [[ -n "$owners" ]]; then
        printf 'GPUs %s still have active compute processes. Check nvidia-smi before starting %s.\n' "$selected" "$scenario" >&2
        return 1
    fi
    listeners=$(ss -H -ltn "( sport = :$prefill_port or sport = :$decode_port or sport = :$secondary_port or sport = :$bootstrap_port or sport = :$router_port or sport = :$router_metrics_port )")
    if [[ -n "$listeners" ]]; then
        printf 'Experiment ports are still occupied. Check the listeners before starting %s.\n' "$scenario" >&2
        return 1
    fi
}

case "$action" in
    prefill|decode|decode-secondary) start_engine "$action" ;;
    router) "${router[@]}" ;;
    start)
        check_resources
        start_engine prefill
        start_engine decode
        if [[ "$replicated_decode" == 1 ]]; then start_engine decode-secondary; fi
        "${router[@]}"
        ;;
    resume)
        check_resources
        docker start "$prefix-prefill"
        docker start "$prefix-decode"
        if [[ "$replicated_decode" == 1 ]]; then docker start "$prefix-decode-secondary"; fi
        if docker inspect "$prefix-router" >/dev/null 2>&1; then
            docker rename "$prefix-router" "$prefix-router-previous-$(date -u +%Y%m%dT%H%M%SZ)"
        fi
        "${router[@]}"
        ;;
    stop)
        for role in router decode-secondary decode prefill; do
            if [[ "$(docker inspect -f '{{.State.Running}}' "$prefix-$role" 2>/dev/null || true)" == true ]]; then
                docker stop --timeout 120 "$prefix-$role"
            fi
        done
        ;;
    print)
        roles=(prefill decode)
        if [[ "$replicated_decode" == 1 ]]; then roles+=(decode-secondary); fi
        for role in "${roles[@]}"; do
            engine_command "$role"
            printf '%q ' "${command[@]}"; printf '\n'
        done
        printf '%q ' "${router[@]}"; printf '\n'
        ;;
    *) printf 'Unknown action: %s\n' "$action" >&2; exit 2 ;;
esac
