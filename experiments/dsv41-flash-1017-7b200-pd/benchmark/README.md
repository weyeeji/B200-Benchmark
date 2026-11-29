# AgentX 全量单次回放

在 `gxeng` 的 `~/Benchmark` 中运行。回放使用已固定版本的 393 条 Weka 根轨迹、本地分词器和 AIPerf 0.14.0。每条根轨迹从第 0 轮发流一次。活跃轨迹树达到并发上限后，等其中一棵树的根和所有子代理排空再补入下一条。子代理的派发、等待、加入依赖和请求间隔由 AIPerf 处理。

```bash
cd ~/Benchmark
runner=experiments/dsv41-flash-1017-7b200-pd/benchmark/finite_replay.py

# 离线生成所选语料的请求清单。
.venv/bin/python "$runner" run --plan-only \
    --model "$MODEL_ID" --concurrency "$CONCURRENCY" \
    --output "$PLAN_DIR"

# 使用部署清单中的服务端点和并发。
.venv/bin/python "$runner" run \
    --url "$ENDPOINT" --model "$MODEL_ID" --concurrency "$CONCURRENCY" \
    --output "$RUN_DIR"
```

每次使用新输出目录。`--metrics-url` 可重复传入 P/D 侧指标地址。默认保留语料中的空闲间隔和依赖。需要复用历史 P03 的空闲间隔压缩口径时，显式传入 `--trace-idle-seconds 300 --system-idle-seconds 10`，并将配置和结果一同保存。运行以整批轨迹树排空为终点。

`expected.json` 列出冻结后的原始根轨迹和转换后的请求身份。`coverage.json` 列出成功根、缺失请求、失败与取消、重复请求及意外记录，并和 AIPerf 的退出状态一起判定覆盖率。`formal/` 存放 AIPerf 原始逐请求与聚合指标，`aiperf.log` 存放运行日志。

通过 `run-finite.sh` 调用时，从启动发流前持续保存 P/D 的 `ReqTimeStats`。回放结束后使用 SSE ID 和 bootstrap room 核对每条请求的阶段计时，并输出 `request-stages.json` 和压缩逐条记录。收集到截断的客户端导出时，覆盖审计保留完整可读行并标记这一轮未完整通过。

分批时通过 `--roots-file` 指定各批互不重叠的根轨迹 ID，每行一个。全部批次完成后执行：

```bash
.venv/bin/python "$runner" audit "$BATCH_1" "$BATCH_2" --output "$AUDIT_JSON"
```

合并核对会检查版本、根轨迹清单、重复覆盖和缺失。中断批次保留原输出，核对结果会列出仍缺失的轨迹。脚本只执行指定的新一批轨迹。

本机回归验证使用合成的三棵轨迹树，检查两种子代理调度、逐轮时序、并发槽位归还与失败核对。

```bash
.venv/bin/python experiments/dsv41-flash-1017-7b200-pd/benchmark/check_finite_replay.py "$CHECK_DIR"
```

## 本轮 DeepSeek PD 实验

在 `gxeng` 上执行以下命令。部署启动脚本在相邻的 `deployment/`，压测仅通过本机 OpenAI 兼容入口发请求。

```bash
cd ~/Benchmark/experiments/dsv41-flash-1017-7b200-pd
deployment/launch.sh 2p4d print
deployment/launch.sh 2p4d start
benchmark/first-point.sh 2p4d 64
benchmark/run-timed.sh 2p4d 64 3600
benchmark/run-finite.sh 2p4d 64
benchmark/run-fixed.sh 2p4d 16
```

`first-point.sh` 先验证两侧流式和 Mooncake 传输，成功后才进入 900 秒的定时档。GPU 0–1 是 Prefill，GPU 3–4 和 5–6 是两个 Decode 副本。七卡候选 `3p4d` 保持两侧 attention TP1，并将 P 的草稿 MoE 权重按 TP3 切分。所有 P03 定时与有限档固定 DSpark 模拟接受长度 3.5。

`campaign.py` 用相同的 P03 指标比较六卡和七卡的 C64。七卡有达标点时补 C68，六卡有达标点时也补 C68，再用领先的布局测 C80。若新结果低于历史四卡 C68 的 189,210 TPM，则在同批实验中复测四卡。以已测且通过 SLA 的输出 TPM 选择长窗布局。

七卡 `3p2x2d` 复用相同 Prefill，把 GPU 3–6 上的 Decode 从一组 attention DP4 / EP4 改为两组 attention DP2 / EP2。两档同用 attention TP1、DP-aware 网关、相同 Decode 总请求预算和路由策略。`--try-replicated-decode` 会将这组与原七卡同档对照。

路由、P、D、第二个 D 的端口分别为 32300、32301、32302、32305。GPU/DCGM 与 P/D 队列使用同主机纳秒时戳采集。每个测点保存布局、启动参数、计时和原始采样。运行摘要在 `runs/<测点>/analysis.json`，阶段对齐在 `request-stages.json`，完整语料对账摘要在 `finite-summary.json`。

不同发流窗口的分母需保留。主表使用 Benchmark 的首发至最后响应时间。按 5、15、30、60 分钟切取的请求群组另报时间窗与排空。正式性能跑和单独的预热 trace 分开记，原始 Docker 日志、Profiler trace、逐请求 JSONL 保存在远端。

本轮旧 GLM 容器及私有启动配置保留在远端 `runs/previous-glm-service/`。DeepSeek 布局由 `deployment/launch.sh <布局> stop` 停止。现有配置的 DeepSeek 容器可按相同脚本的 `resume` 恢复。

## L2 与本地 NVMe L3 对照

用 `DSV41_L3_TRIAL=1 DSV41_P_WRITE_POLICY=write_through` 启动对照用的同一布局。启动时生成私有的管理凭据，把本实验的 `/mnt/data/deepseek-v41/cq-b200-agentx-l3/<布局>` 挂载到 Prefill。两个对照档固定 GPU、L2 容量、write_through、Prefill 分块、并发和随机种子。

```bash
py=/home/user/Benchmark/.venv/bin/python
shape=2p4d
"$py" benchmark/l3_control.py "$shape" status --expect-backend off
benchmark/cache-lab.sh "$shape" l2
"$py" benchmark/l3_control.py "$shape" flush
DSV41_P_CACHE_CONTROL_TAG=l2-write-through benchmark/run-timed.sh "$shape" 64 900
"$py" benchmark/l3_control.py "$shape" flush
"$py" benchmark/l3_control.py "$shape" attach --prefetch-policy wait_complete
"$py" benchmark/l3_control.py "$shape" status --expect-backend file --prefetch-policy wait_complete
benchmark/cache-lab.sh "$shape" l3
"$py" benchmark/l3_control.py "$shape" flush
"$py" benchmark/l3_control.py "$shape" attach --prefetch-policy timeout
"$py" benchmark/l3_control.py "$shape" status --expect-backend file --prefetch-policy timeout
DSV41_P_CACHE_CONTROL_TAG=l3-file-write-through benchmark/run-timed.sh "$shape" 64 900
```

固定前缀实验检查实际 storage 命中和有效 token。`dm-1` 为 XFS 数据卷，`nvme1n1`–`nvme4n1` 为底层盘，统计不能叠加。空目录首次使用时可对本实验新建的文件发出页缓存释放建议。文件层命中和块设备是否读盘分别记录。

带 `l2-write-through` 和 `l3-file-write-through` 标签的定时档，每秒读取同一组块设备计数。`analysis.json` 在正式发流的时间窗内汇总各设备读写量，反映数据卷上的全部同期访问。

选择 L3 进入 3,600 秒窗口前，正式 `timeout` 档需要观察到 Prefill 的有效 storage token 增量，同时通过 SLA 并达到已测 L2 的输出 TPM。
