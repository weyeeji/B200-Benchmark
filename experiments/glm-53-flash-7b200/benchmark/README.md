# GLM-5.3-Flash 七卡压测

远端目录为 `gxeng:/home/user/Benchmark/experiments/glm-53-flash-7b200`。`deployment/launch.sh` 独立启停 worker 和网关。启动前确认所有目标卡空闲。聚合服务和 P/D 网关都绑定 `127.0.0.1:32500`，一次运行一种布局。

| 布局 | 物理 GPU | 进程布局 |
| --- | --- | --- |
| `pp7` | 0–6 | SGLang TP1 × PP7，九层加六组六层，FP8 KV |
| `pd7-l1` | 0–2，3–6 | vLLM Prefill TP1、DP3、EP3，Decode TP4，NIXL |
| `pd6-l1`、`pd6-l3` | 0–1，3–6 | vLLM Prefill TP2，Decode TP4，NIXL。L3 档另启 Prefill DRAM 与本地文件缓存 |
| `pd6-p4d2` | 3–6，0–1 | vLLM Prefill TP4，Decode TP2，NIXL。Decode KV 预算使用 0.97 档自动测算 |
| `tp4`、`tp4-mtp` | 3–6 | SGLang 聚合 TP4，用于隔离原生 MTP 的短请求对照 |

从实验目录运行以下命令。替换 `pp7` 即可复用到相应已启动部署。

```bash
deployment/launch.sh start pp7
curl -fsS http://127.0.0.1:32500/v1/models
benchmark/run.sh pp7 smoke --nonce glm-same-prompt-v1
benchmark/run.sh pp7 fixed --concurrency 16 --nonce glm-same-prompt-v1
benchmark/run.sh pp7 timed --concurrency 16
deployment/launch.sh stop pp7
```

六卡 P4+D2 对照保留 P2+D4 的原生 FP8、两侧 4,352-token block、Prefill 固定 14 GiB KV 预算和 Decode CUDA Graph。两种布局的 Decode TP 与自动 KV 预算不同，按启动日志报告实际池容量。从 C1 冒烟确认 NIXL 传输成功后，用相同固定请求和 C8 AgentX 口径对照。

```bash
GLM_PD_TRACE=1 deployment/launch.sh start pd6-p4d2
deployment/await-ready.sh pd6-p4d2 900
benchmark/run.sh pd6-p4d2 smoke --nonce glm-same-prompt-v1
benchmark/run.sh pd6-p4d2 fixed --concurrency 16 --nonce glm-same-prompt-v1
benchmark/run.sh pd6-p4d2 timed --concurrency 8
```

定长客户端从 GLM checkpoint 的词表采样互不共享的 token ID。P01 用 8,192 输入、1,024 输出，P02 用 1,024 输入、4,096 输出。每点默认 10 条热身和 `3 × 并发` 条正式请求。使用相同 `--nonce` 与并发时，两个服务收到相同的 token ID。客户端以服务端 Usage 做精确核对，并记录 SSE 响应 ID、每个有文本的出包时刻和纳秒时间戳。

AgentX 复用项目 P03 入口，以本地 GLM tokenizer、固定 seed 和完整公开数据集运行。标准点发流 900 秒、排空 90 秒，另有每 lane 10 条热身。正式窗口报告成功、失败、截止在途、TTFT、TPOT、输入 TPM 和输出 TPM。设置非默认时长、收尾或热身参数的结果标为诊断。当前 GLM 主基线关闭推测，真实 MTP 另列。DeepSeek 的 DSpark synthetic 3.5 属于另一模型的配置。

每个 `runs/*` 目录留存同主机时钟的客户端、各服务 `/metrics`、日志和秒级 GPU 采样。P/D 专项可用 `GLM_PD_TRACE=1` 在启动时载入采样调度器。正式压测完成后，在 `runs/<布局>-trace-dir.txt` 指定的位置创建 `armed`，随后发送少量 C1/C3 请求。以六卡 P4+D2 的 32K 前缀复用为例，`client_run` 取客户端命令的首行输出。用 Decode 的 `remote_request_id` 和客户端 SSE ID 对账。调度器事件能定位时间段，核函数计时需要另做同设置抽样。原始记录留在 gxeng。

```bash
trace_dir=$(cat runs/pd6-p4d2-trace-dir.txt)
touch "$trace_dir/armed"
benchmark/run.sh pd6-p4d2 prefix --length 32768 --output-tokens 64 | tee "$trace_dir/prefix-run.log"
client_run=$(head -n 1 "$trace_dir/prefix-run.log")
../../.venv/bin/python benchmark/pd_trace_readout.py "$trace_dir" "$client_run" \
  --output "$client_run/pd-trace-summary.json"
```

```bash
../../.venv/bin/python benchmark/readout.py runs --output evidence/run-index.json
../../.venv/bin/python report-src/build.py
```
