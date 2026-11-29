# B200 单卡 profiling 练习

用同一个小程序观察两种负载。BF16 矩阵乘法用 cuBLAS、FP32 累加和输出。流式拷贝由 SM 上的 `cq_copy_u128` kernel 读取和写入显存。每个用例先预热三次，再用 CUDA Event 同步计时，最后检查首尾结果。默认单卡分配约 640 MiB 数据缓冲，另有 CUDA context 和 cuBLAS 工作区。

## 启动独立容器

通过 `ssh cqzs` 进入 gxeng。以下命令使用本项目 DeepSeek 镜像里已经存在的工具。选一张已空闲的卡再做练习。AgentX 全量回放占用七张卡时，可先阅读报告和已有 trace。

```bash
LAB=/home/user/Benchmark/experiments/inference-flow/benchmark
IMAGE=sha256:f7876bef696ccf9cf75a2bf7ccb82970f5fac577f082fb8ca95c9a59d2160eb5
OUT=$(mktemp -d "$HOME/b200-prof-smoke.XXXXXXXX")
nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv
read -r -p '输入可供本次练习使用的 GPU UUID: ' GPU_UUID
nvidia-smi -i "$GPU_UUID" --query-compute-apps=pid,process_name,used_memory --format=csv
```

确认选定 GPU 后，在同一 shell 定义命令。主机路径 `OUT` 保留报表与日志。程序检查可见 CUDA 设备恰好一个，容器内的 `cuda:0` 对应上一步选的 UUID。

```bash
run_lab() {
  docker run --rm --network none --gpus "device=$GPU_UUID" \
    --user "$(id -u):$(id -g)" --env HOME=/out \
    -v "$LAB:/lab:ro" -v "$OUT:/out" --entrypoint /bin/bash \
    "$IMAGE" -c 'exec "$@"' bash "$@"
}

run_lab nvcc -std=c++17 -arch=sm_100 -O3 -lineinfo \
  /lab/profiling_smoke.cu -lcublas -ldl -o /out/profiling_smoke
run_lab /out/profiling_smoke --iterations 100 | tee "$OUT/baseline.log"
```

练习输出中的 `effective_tflops = 2N³ / 秒 / 10¹²`。默认 `N=4096`，每次矩阵乘法约 137.44 GFLOP。`effective_tbps = 2 × 缓冲区字节 / 秒 / 10¹²`，一次运行读 256 MiB、写 256 MiB，按算法合计 512 MiB。两者都是用 CUDA Event 时间算出的有效速率。HBM 实际读写量、Tensor 指令利用率和缓存命中另从性能计数器读取。还可以把 `--copy-mib 256` 改为 `--copy-mib 4` 看工作集进入 L2 时，算法带宽为什么可能超过 HBM 规格。

## Nsight Systems 时间线

前面的基线用于计速度。下面只采预热后的范围。`--capture` 在程序里调用 `cudaProfilerStart/Stop`，`--sample=none --cpuctxsw=none` 关闭 CPU 采样和调度切换收集。

```bash
run_lab nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop -o /out/smoke \
  /out/profiling_smoke --iterations 10 --capture
run_lab nsys stats --report cuda_gpu_kern_sum:base,nvtx_pushpop_sum /out/smoke.nsys-rep
```

用 Nsight Systems 打开 `smoke.nsys-rep`。先定位 `cq_bf16_gemm` 和 `cq_streaming_copy`。展开 CUDA HW 的 GPU kernel 行，核对每段有几次 launch、相邻 launch 的空隙、CPU CUDA API 与 GPU kernel 的对应关系。`cq_copy_u128` 是 kernel，出现在 CUDA kernel 表。kernel 汇总表的百分比以表中的累计 kernel 时间为分母，多个流并发时可互相重叠。找 GEMM 时记下时间线上实际最重的 cuBLAS kernel 的 function basename，以便下一步精确过滤。 [Nsight Systems 用户指南](https://docs.nvidia.com/nsight-systems/UserGuide/) · [Nsight Systems 汇总报表口径](https://docs.nvidia.com/nsight-systems/AnalysisGuide/)

## Nsight Compute 单 kernel

目标是两次各采一条 kernel。可先用 `ncu --list-sections` 核对小节名称。以下命令保留默认的 cache replay 策略并显式关闭 profiler 的时钟锁定。报告里的 kernel 时间受重放模式影响，基线速率来自上面的无 profiler 运行。

```bash
run_lab ncu --list-sections
run_lab ncu --profile-from-start off --clock-control none \
  --kernel-name cq_copy_u128 --launch-count 1 \
  --section SpeedOfLight --section MemoryWorkloadAnalysis -o /out/copy \
  /out/profiling_smoke --workload copy --iterations 1 --capture

read -r -p '输入 Nsight Systems 里选出的单个 GEMM kernel function base name: ' GEMM_KERNEL
run_lab ncu --profile-from-start off --clock-control none \
  --kernel-name "$GEMM_KERNEL" --launch-count 1 \
  --section SpeedOfLight --section ComputeWorkloadAnalysis \
  --section SpeedOfLight_HierarchicalTensorRooflineChart -o /out/gemm \
  /out/profiling_smoke --workload gemm --iterations 1 --capture

run_lab ncu --import /out/copy.ncu-rep --page details
run_lab ncu --import /out/gemm.ncu-rep --page details
```

拷贝先读 HBM 读/写、DRAM Throughput、L2 命中率和 SM Throughput。GEMM 先读 Tensor 管线、SM Throughput、DRAM Throughput 和 Tensor roofline，再看 CTA 数与活动 warps。当大拷贝明显低于同卡测得的可持续 HBM 带宽，再看请求合并、并发访存和 launch shape。当 GEMM 接近 Tensor 屋顶，矩阵大小、输入精度、GPU 时钟仍决定这条屋顶能与哪些其他实验比较。模型中的小 batch、grouped MoE GEMM、FlashAttention、跨卡通信各有自己的上限。

gxeng 主机报告 `RmProfilingAdminOnly: 1`。如果 `ncu` 返回 `ERR_NVGPUCTRPERM`，需要管理员为隔离实验提供性能计数器权限。这个障碍影响 NCU 硬件计数采集。没有计数器时依然可以使用 CUDA Event 基线，以及权限允许时的 Nsight Systems 软件时间线。如果新版 `--trace=cuda` 无法取得硬件 trace，可用同版本帮助确认 `--trace=cuda-sw,nvtx` 的软件路径。不要在 P/D 多 rank collective 上直接做默认 kernel replay，其他 rank 可能卡在同步点。 [Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/) · [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/) · [NVIDIA 计数器权限说明](https://developer.nvidia.com/nvidia-development-tools-solutions-err-nvgpuctrperm-permission-issue-performance-counters)

2026-11-30 在 gxeng 用同一镜像的独立 CPU 容器验证了 `sm_100` 编译、参数校验、Nsight CLI 选项和 section 名称。全量回放占卡期间保留 GPU 执行和计数器采集待空闲时验证。
