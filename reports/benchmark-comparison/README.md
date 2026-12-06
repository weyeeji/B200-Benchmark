# Benchmark 性能总表

按同一测量协议中的每种方案列出满足 SLA 的最高实测输出 TPM。用最佳测点的运行 ID 在分表中查到测试时间、TTFT/TPOT 和服务器原始记录。

数据截至 2026-12-06（北京时间，含证据文件时间）。正式分表 219 行，其中 95 行可用于排名。专项聚合 11102 项，硬件与阶段 2238 项，专项证据索引 712 项。

| 数据 | 内容 |
| --- | --- |
| [总表 CSV](leaderboard.csv) | 每个协议、配置和场景下的最佳档、三轮确认、失败原因和证据主键 |
| [正式测点](measurements.csv) | 每档每次尝试的时间、状态、六项延迟、输入/输出 TPM、请求对账、实测接受长度 |
| [阶段与硬件](hardware.csv) | 角色、卡号或 rank、采样窗、统计分位数、证据定位 |
| [专项数据](specialists.csv) · [证据索引](evidence-index.csv) | SPEED-Bench、缓存、有限回放、诊断及历史归档 |
| [手填优化备注](optimization-notes.csv) | 用总表 CSV 的 configuration_id 填写本次改动，汇总时自动带入 |
| [统计口径、复跑与历史对照](methodology.md) | 用相同协议测试一个新方案并更新总表 |

## 最高达标输出 TPM

以下列出有达标点的配置。协议指纹相同的行可核对基线后计算收益。同一模型的 900 秒和 3,600 秒发流分别展示。三轮确认取预登记三次均通过的 TPM 中位数，三轮状态详见 CSV。

| 模型 | 场景 | B200 | 方案 | 优化备注 | 协议 | 达标 C | 最佳 C | 输出 TPM | TTFT P99 s | TPOT P99 ms | 三轮中位 TPM | 正式开始（北京） / Run ID |
| --- | --- | ---: | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | P01 | 3 | compare-3gpu-dsv41-20261126-050520-sglang | — | eb94b5bc | 16 32 64 | 64 | 266,953 | 3.14 | 14.13 | — | 2026-11-26 05:56:32 / `20261125T215413.937089Z` |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | P01 | 3 | sglang-p01-c64-chunk49152-20261126-085506 | — | eb94b5bc | 64 | 64 | 255,583 | 3.72 | 14.85 | — | 2026-11-26 09:01:29 / `20261126T010058.288028Z` |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | P01 | 3 | compare-3gpu-dsv41-20261126-050520-vllm | — | eb94b5bc | 16 32 | 32 | 153,931 | 3.43 | 13.40 | — | 2026-11-26 05:26:20 / `20261125T212459.182790Z` |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | P01 | 3 | dsv41-3gpu-dspark | — | 1742e54b | 16 | 16 | 119,811 | 1.06 | 11.88 | — | 2026-11-26 16:18:23 / `20261126T081752.137876Z` |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | P01 | 4 | vLLM load-aware prefix routing | — | 6bf7e647 | 128 256 384 448 | 448 | 1,208,245 | 12.89 | 22.23 | — | 2026-11-26 13:11:26 / `20261126T051042.441721Z` |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | P01 | 4 | vLLM P03 cadence 4 | — | 6bf7e647 | 128 256 384 448 | 448 | 1,185,461 | 12.95 | 22.48 | — | 2026-11-26 12:24:51 / `20261126T042406.629559Z` |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | P01 | 4 | vLLM 优化版 | — | 6bf7e647 | 256 384 | 384 | 1,112,437 | 11.50 | 20.61 | — | 2026-11-26 02:58:14 / `20261125T185737.588718Z` |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | P01 | 4 | DeepInfer r4 | — | 0162429a | 64 128 256 384 448 | 448 | 1,029,654 | 13.41 | 35.88 | — | 2026-12-03 13:29:14 / `20261203T052825.229256Z` |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | P01 | 4 | DeepInfer r2 | — | 0162429a | 64 128 256 384 448 | 448 | 998,350 | 12.02 | 36.11 | — | 2026-12-03 09:15:17 / `20261203T011428.836400Z` |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | P01 | 4 | SGLang DEP4 interval 4 | — | 6bf7e647 | 128 192 256 320 | 320 | 888,797 | 18.32 | 16.71 | — | 2026-11-26 13:45:24 / `20261126T054451.031556Z` |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | P01 | 4 | Baseline | — | 6bf7e647 | 64 128 256 | 256 | 871,547 | 12.96 | 13.53 | — | 2026-11-26 01:59:36 / `20261125T175905.811917Z` |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | P01 | 4 | DeepInfer r2-nospec-flags | — | 0162429a | 256 | 256 | 703,262 | 8.09 | 29.38 | — | 2026-12-03 09:00:08 / `20261203T005930.587574Z` |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | P01 | 4 | SGLang optimized | — | 6bf7e647 | 128 | 128 | 622,605 | 9.96 | 8.66 | — | 2026-11-26 04:25:24 / `20261125T202503.795926Z` |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | P01 | 4 | SGLang DEP4 8K prefill per rank | — | 6bf7e647 | 64 | 64 | 446,538 | 8.23 | 5.83 | — | 2026-11-26 15:22:13 / `20261126T072151.294274Z` |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | P01 | 7 | SGLang PD 3p2x2d, l2-write-through, DeepSeek-V4.1-Flash-1017 | — | 37b2b67c | 16 | 16 | 210,489 | 1.01 | 4.03 | — | 2026-11-29 22:30:07 / `20261129T142954.396451Z` |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | P02 | 3 | compare-3gpu-dsv41-20261126-050520-vllm | — | 53851527 | 16 32 64 | 64 | 330,216 | 0.75 | 11.61 | — | 2026-11-26 05:34:09 / `20261125T212459.182790Z` |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | P02 | 3 | compare-3gpu-dsv41-20261126-050520-sglang | — | 53851527 | 16 32 64 | 64 | 328,278 | 0.49 | 11.72 | — | 2026-11-26 06:02:54 / `20261125T215413.937089Z` |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | P02 | 3 | dsv41-3gpu-dspark | — | e888092f | 16 | 16 | 161,632 | 1.37 | 7.57 | — | 2026-11-26 16:19:22 / `20261126T081752.137876Z` |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | P02 | 4 | vLLM 优化版 | — | 7a355bb7 | 256 384 | 384 | 2,401,484 | 1.58 | 9.73 | — | 2026-11-26 03:44:44 / `20261125T194421.365703Z` |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | P02 | 4 | Baseline | — | 7a355bb7 | 128 256 | 256 | 1,988,373 | 2.99 | 7.34 | — | 2026-11-26 02:44:48 / `20261125T184425.431516Z` |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | P02 | 4 | SGLang optimized | — | 7a355bb7 | 256 | 256 | 1,693,648 | 3.43 | 8.25 | — | 2026-11-26 04:26:25 / `20261125T202603.335541Z` |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | P02 | 4 | DeepInfer r4 | — | a875d80b | 128 256 | 256 | 1,480,861 | 6.68 | 12.63 | — | 2026-12-03 11:35:48 / `20261203T033515.139996Z` |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | P02 | 4 | DeepInfer r2 | — | a875d80b | 256 | 256 | 1,276,388 | 13.43 | 16.43 | — | 2026-12-03 09:22:09 / `20261203T012138.972137Z` |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | P02 | 7 | SGLang PD 3p2x2d, l2-write-through, DeepSeek-V4.1-Flash-1017 | — | cdf1a79c | 16 | 16 | 238,255 | 0.39 | 4.00 | — | 2026-11-29 22:30:45 / `20261129T142954.396451Z` |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | agentx-900s | 4 | vLLM P03 cadence 4 | — | a4767409 | 96 128 | 128 | 350,709 | 2.89 | 14.24 | — | 2026-11-26 12:48:09 / `20261126T044429.143720Z` |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | agentx-900s | 4 | vLLM 优化版 | — | a4767409 | 64 128 | 128 | 343,631 | 1.95 | 27.88 | — | 2026-11-26 03:11:25 / `20261125T190741.508803Z` |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | agentx-900s | 4 | SGLang PD TP2+TP2, Mooncake 0.3.14 NVLink, P16K HRRN HiCache L2 | Prefill 分块和 token 预算提至 16K，改用 HRRN，启用 HiCache L2，KV 走 Mooncake NVLink。 | a4767409 | 68 | 68 | 189,210 | 21.47 | 7.02 | — | 2026-11-27 01:02:56 / `20261126T165705.272266Z` |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | agentx-900s | 4 | Baseline | — | a4767409 | 64 | 64 | 176,047 | 17.85 | 5.08 | — | 2026-11-26 02:07:42 / `20261125T180213.344543Z` |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | agentx-900s | 4 | SGLang PD TP2+TP2, Mooncake 0.3.14 NVLink, P16K HRRN HiCache L2 | — | a4767409 | 64 | 64 | 170,589 | 20.82 | 6.58 | — | 2026-11-27 00:08:50 / `20261126T160304.239082Z` |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | agentx-900s | 4 | unknown | — | a4767409 | 32 56 64 | 64 | 162,945 | 25.84 | 8.16 | — | 2026-11-27 03:20:39 / `20261126T191418.428641Z` |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | agentx-900s | 4 | vLLM load-aware prefix routing | — | a4767409 | 64 | 64 | 140,476 | 9.11 | 42.71 | — | 2026-11-26 15:29:04 / `20261126T072539.926068Z` |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | agentx-900s | 4 | SGLang PD TP2+TP2, Mooncake 0.3.14 NVLink, P16K HRRN | — | a4767409 | 48 | 48 | 117,169 | 18.79 | 5.15 | — | 2026-11-26 22:06:44 / `20261126T140252.637389Z` |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | agentx-900s | 4 | SGLang PD TP2+TP2 (Mooncake 0.3.14) | — | a4767409 | 32 | 32 | 98,436 | 20.77 | 4.97 | — | 2026-11-26 17:59:58 / `20261126T095625.627645Z` |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | agentx-900s | 4 | unknown | — | a4767409 | 32 | 32 | 87,829 | 16.73 | 17.26 | — | 2026-11-26 19:08:40 / `20261126T110149.959497Z` |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | agentx-900s | 6 | SGLang PD 2p4d, l2, DeepSeek-V4.1-Flash-1017 | 六卡布局基线。Prefill 用两卡，Decode 拆为两个两卡副本，使用 HiCache L2。 | 8cee3773 | 68 | 68 | 196,568 | 21.31 | 4.95 | — | 2026-11-29 19:11:43 / `20261129T110548.397132Z` |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | agentx-900s | 6 | SGLang PD 4p2d, l2, DeepSeek-V4.1-Flash-1017 | 六卡改为四卡 Prefill 和两卡 Decode，同时调整两侧并行方式。 | ef2d69fa | 68 | 68 | 189,556 | 2.72 | 7.79 | — | 2026-11-30 15:11:43 / `20261130T070929.391607Z` |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | agentx-900s | 6 | SGLang PD 2p4d, DeepSeek-V4.1-Flash-1017 | — | b54a430b | 64 | 64 | 180,463 | 11.59 | 5.09 | — | 2026-11-29 16:38:41 / `20261129T083324.078862Z` |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | agentx-3600s | 7 | SGLang PD 3p2x2d, l2-write-through, DeepSeek-V4.1-Flash-1017 | — | 396ff237 | 80 | 80 | 250,031 | 1.85 | 6.87 | — | 2026-11-29 21:26:47 / `20261129T132344.184903Z` |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | agentx-900s | 7 | SGLang PD 3p2x2d, l2-write-through, DeepSeek-V4.1-Flash-1017 | 七卡缓存对照基线。三卡 Prefill 加两个两卡 Decode 副本，L2 用写通。 | eb1e4427 | 80 | 80 | 225,165 | 2.49 | 6.39 | — | 2026-11-29 20:30:59 / `20261129T122750.304759Z` |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | agentx-900s | 7 | SGLang PD 3p2x2d, l2, DeepSeek-V4.1-Flash-1017 | — | 6c36eba6 | 80 | 80 | 224,084 | 3.29 | 6.47 | — | 2026-11-29 19:47:53 / `20261129T114430.515613Z` |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | agentx-900s | 7 | SGLang PD 3p2x2d, l3-file-write-through, DeepSeek-V4.1-Flash-1017 | 沿用七卡布局与写通策略，在 L2 上加入 File L3，检查额外缓存层的收益。 | eb1e4427 | 80 | 80 | 220,233 | 2.40 | 6.69 | — | 2026-11-29 21:05:58 / `20261129T130300.277326Z` |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | agentx-900s | 7 | SGLang PD 3p2x2d, l2, DeepSeek-V4.1-Flash-1017 | — | 2e772d21 | 64 68 | 68 | 198,286 | 3.41 | 5.90 | — | 2026-11-29 18:41:44 / `20261129T103839.841420Z` |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | agentx-900s | 7 | SGLang PD 3p4d, l2, DeepSeek-V4.1-Flash-1017 | — | 49c1f3fd | 68 | 68 | 195,006 | 3.19 | 6.04 | — | 2026-11-29 17:51:08 / `20261129T094809.432621Z` |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | agentx-900s | 7 | SGLang PD 3p4d, l2, DeepSeek-V4.1-Flash-1017 | — | b7d118d9 | 64 | 64 | 177,596 | 3.39 | 6.23 | — | 2026-11-29 17:32:17 / `20261129T092932.513382Z` |
| thinkingmachines/Inkling-2-Mini | P01 | 1 | Inkling-2-Mini official SGLang software, single B200 TP1/EP1 | — | a3e1c9a3 | 32 48 | 48 | 121,643 | 9.03 | 34.04 | — | 2026-12-04 14:52:52 / `20261204T065229.033088Z` |
| thinkingmachines/Inkling-2-Mini | P01 | 2 | Inkling-2-Mini official SGLang software, dual B200 TP2/EP2 | — | a33d798e | 64 | 64 | 198,491 | 12.89 | 25.56 | — | 2026-12-05 16:02:13 / `20261205T080141.482433Z` |
| thinkingmachines/Inkling-2-Mini | P02 | 1 | Inkling-2-Mini official SGLang software, single B200 TP1/EP1 | — | be5bd78b | 32 48 64 | 64 | 291,448 | 8.14 | 18.02 | — | 2026-12-04 13:23:46 / `20261204T052313.129104Z` |
| thinkingmachines/Inkling-2-Mini | P02 | 2 | Inkling-2-Mini official SGLang software, dual B200 TP2/EP2 | — | ed18638d | 64 | 64 | 439,108 | 5.04 | 12.41 | — | 2026-12-05 16:51:43 / `20261205T085111.940541Z` |

GPU 布局、验证条件或采样缺失的测点都列在正式分表。下面按未入榜原因汇总。

| 原因 | 测点数 |
| --- | ---: |
| `allocation_or_model_unverified` | 3 |
| `incomplete` | 14 |
| `invalid` | 35 |
| `legacy_validity_missing` | 5 |
| `missing_summary` | 19 |
| `sla_failed_or_missing` | 32 |
| `standard_p03_acceptance_unobserved` | 6 |
| `standard_p03_config_unverified` | 10 |
