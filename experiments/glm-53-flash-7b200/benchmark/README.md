# GLM-5.3-Flash 七卡压测

远端目录为 `gxeng:/home/user/Benchmark/experiments/glm-53-flash-7b200`。`deployment/launch.sh` 独立启停 worker 和网关。启动前确认所有目标卡空闲。聚合服务和 P/D 网关都绑定 `127.0.0.1:32500`，一次运行一种布局。

| 布局 | 物理 GPU | 进程布局 |
| --- | --- | --- |
| `pp7` | 0–6 | SGLang TP1 × PP7，九层加六组六层，FP8 KV |
| `pd7-l1` | 0–2，3–6 | vLLM Prefill TP1、DP3、EP3，Decode TP4，NIXL |
| `pd6-l1`、`pd6-l3` | 0–1，3–6 | vLLM Prefill TP2，Decode TP4，NIXL。L3 档另启 Prefill DRAM 与本地文件缓存 |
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

定长客户端从 GLM checkpoint 的词表采样互不共享的 token ID。P01 用 8,192 输入、1,024 输出，P02 用 1,024 输入、4,096 输出。每点默认 10 条热身和 `3 × 并发` 条正式请求。使用相同 `--nonce` 与并发时，两个服务收到相同的 token ID。客户端以服务端 Usage 做精确核对，并记录 SSE 响应 ID、每个有文本的出包时刻和纳秒时间戳。

AgentX 复用项目 P03 入口，以本地 GLM tokenizer、固定 seed 和完整公开数据集运行。标准点发流 900 秒、排空 90 秒，另有每 lane 10 条热身。正式窗口报告成功、失败、截止在途、TTFT、TPOT、输入 TPM 和输出 TPM。设置非默认时长、收尾或热身参数的结果标为诊断。当前 GLM 主基线关闭推测，真实 MTP 另列。DeepSeek 的 DSpark synthetic 3.5 属于另一模型的配置。

每个 `runs/*` 目录留存同主机时钟的客户端、各服务 `/metrics`、日志和秒级 GPU 采样。P/D 专项可用 `GLM_PD_TRACE=1 deployment/launch.sh start pd7-l1` 载入采样调度器。启动阶段不创建开关文件。正式压测完成后，在 `runs/pd7-l1-trace-dir.txt` 指定的位置创建 `armed`，随后发送少量 C1/C3 请求。用 Decode 的 `remote_request_id` 和客户端 SSE ID 对账。调度器事件能定位时间段，核函数计时需要另做同设置抽样。原始记录留在 gxeng。

```bash
../../.venv/bin/python benchmark/readout.py runs --output evidence/run-index.json
../../.venv/bin/python report-src/build.py
```
