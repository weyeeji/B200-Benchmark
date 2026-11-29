# GLM 七卡 P/D 候选

环境沿用部署脚本的固定 vLLM 0.34.0 和 NIXL CUDA IPC。Prefill 用 GPU 0–2，attention TP1，DP3，MoE EP3。每个 rank 持有 96 个路由专家。Decode 维持 GPU 3–6 的 TP4。首先在固定输入上验证该拓扑，再尝试 MegaMoE。

```bash
# 给现有 P/D 分支增加 pd7-l1 形态，并保留原有角色和端口设置。
p_devices='0,1'
p_tp=2
p_util=0.97
d_sideport=32512
if [[ "$shape" == pd7-l1 ]]; then
    p_devices='0,1,2'
    p_tp=1
    p_util=0.95
    d_sideport=32514
    p_extra+=(
        --data-parallel-size 3 --data-parallel-size-local 3
        --data-parallel-backend mp --data-parallel-address 127.0.0.1
        --data-parallel-rpc-port 32570 --api-server-count 1
        --enable-expert-parallel --moe-backend "${GLM_PREFILL_MOE_BACKEND:-auto}"
    )
fi
start_worker prefill 32501 32511 "$p_devices" "$p_tp" "$p_util" 32 "$producer" "${p_extra[@]}"
start_worker decode 32502 "$d_sideport" '3,4,5,6' 4 0.90 64 "$consumer" \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' --max-cudagraph-capture-size 64
```

- 启停分支需识别 `pd7-l1`，并把聚合模式匹配从 `pd6-*` 改为 `pd[67]-*`。网关仍接 P 的 32501 和 D 的 32502。P 的 NIXL side channel 使用 32511–32513，D 使用 32514。
- 固定镜像的 `v1/engine/core.py` 为 DP rank 的 NIXL engine ID 加 `_dp{rank}`，`nixl/base_scheduler.py` 为 side port 加 data-parallel index。P 把实际 engine ID 和端口写入 `nixl/pull_scheduler.py` 返回给 D 的 KV 元数据。先用同一 P HTTP 入口。网关的缓存感知只能选择 P HTTP 入口，入口内部仍需观察 DP rank 亲和性。
- 首测保留默认 `allgather_reducescatter` 和原生 block-FP8，关闭 MTP。独立实验可设 `GLM_PREFILL_MOE_BACKEND=deep_gemm_mega_moe`，固定镜像接受该枚举。该后端融合 EP 分发、专家计算及合并，并把 P 的专家权重从 128×128 block-FP8 重新量化到 MXFP8。非 2 的整数次幂的原始缩放值会经过舍入。若启动或一致性验证失败，回到 `auto` 重新采集。
- 固定镜像的 MegaMoE 通过 PyTorch symmetric memory 做进程间 rendezvous，CUDA 内核使用 NVLink barrier。可见的 kernel 约束包括 `288 % 3 == 0` 和 NVLink rank 上限，未发现要求 rank 数为 2 的幂。镜像含 CCCL/CUB 和 NVSHMEM 文件。完整 JIT 和 EP3 集合通信仍需启动验证。
- 与聚合 TP4 和既有六卡 P/D 对照相同输入、贪心设置和短输出。先做 C1，再用并发请求检查三种 P rank engine ID、实际传输的 KV 块、TP1→TP4 的 3 读 Mamba 状态路径。随后检查长输入和固定 8K／128K 复用样例。比较 token 数、终止原因和输出一致性。MegaMoE 混合路径需单独记录首次分歧和 JIT 开销。
- NIXL 的兼容性哈希覆盖 attention backend、FP8 KV 和 MTP 等，当前未哈希 MoE backend。双方若启用 MTP，必须核对实际相容的 MTP 参数及草稿 KV。MegaMoE 与原生 FP8 的数值差异需用逐 token 对照识别。
