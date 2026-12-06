# 统计口径与复跑

[返回总表](README.md)

## 如何找到一轮测试

- `measurements.csv` 一行是 `row_id` 对应的一次正式测点或一个尚无汇总的计划点。时间使用北京时间（UTC+08:00），优先来自正式发流时间戳。没有发流时间的记录保留 run ID 时间或文件修改时间，`time_source` 给出来源。只有元数据的旧 run 会留下缺测行。
- `leaderboard.csv` 一行对应一个负载协议和部署配置。完整协议指纹纳入压测代码版本、tokenizer、数据、GPU 预算、发流/排空和推测模式。配置指纹保存实际部署的差异。历史配置或协议缺字段时优先使用实测清单，并在源表保留证据及覆盖情况。部分同名配置会因为运行时或启动状态变化分成多行。
- 输出 TPM 优先沿用正式汇总，其分母包含排空。对于无法直接取得服务端累计输出 token 的历史记录，`output_token_count_source=reported_tpm_times_duration` 表示按已有吞吐和时长反算并四舍五入。请求状态和 SLA 列使用原始汇总的判定，`rank_reason` 使用统一入选规则。空值表示缺测、未确认或不适用。
- `hardware.csv` 是按运行、窗口、角色、卡或 rank 的聚合。利用率采样只能说明采样时看到的活动，连续空闲长度用短 trace 复核。Gauge 范围不代表全局按验证步加权的 DSpark 接受长度。阶段时延分位数来自各自样本，不宜相加。未归属布置的卡号应留空，避免推断 P/D 归属。
- `specialists.csv` 保留已知数字字段及其层级，`evidence-index.csv` 包含专项、旧归档和部分缺乏可统一解析字段的证据目录或文件。SPEED-Bench 输出 TPS、固定请求缓存复测、有限回放和链路微测沿用各自单位。旧记录与新测试做正式差值前，须核实请求和部署条件。
- `Benchmark/` 自 `gxeng:~/Benchmark/` 定位，`archive/` 自 `gxeng:~/arch/` 定位，`model-runs/` 自 gxeng 数据盘的 `.cqzs-benchmark-runs/` 定位。文件引用用于服务器内回查。GitHub 发布物是聚合、定位符和汇总器。

## 三轮确认

在发流前登记基线、候选、比较协议、C、种子与三轮计划。建议单次调用只跑待确认的一个场景和一个 C，保持 `--dataset-nonce`、payload 和准备条件一致。每轮完成后，将预登记条目写到该次结果目录的 `comparison.json`，测点键与该 run 的 `point_dir` 对齐。以下示例是候选配置的第一个正式轮次。

```json
{
  "P03/C80": {
    "protocol_id": "agentx-900s-sla-v1",
    "campaign_id": "20261206-cache-ab",
    "baseline_case_id": "l2-write-through",
    "case_id": "l3-write-through",
    "trial": 1,
    "planned_trials": 3,
    "attempt": 1
  }
}
```

依次记录 trial 1、2、3。对失败的轮次保留同一 `trial` 与其独立 `attempt`，另起完整三轮的活动可使用新 `campaign_id`。汇总按已登记的同 C 三轮、配置、协议和数据身份核验。确认列取全部有效且通过的三轮输出 TPM 中位数与范围。候选与登记基线的协议、C、数据身份和轮次均一致时，CSV 提供同档输出 TPM 差值。运行首次发现的最高值始终在单次实测列可查。

## 填写优化备注

在 `leaderboard.csv` 找到方案的 `configuration_id`，将 ID 和一句改动说明写进 [optimization-notes.csv](optimization-notes.csv)。同一配置在多个场景或窗口中共用备注。建议写清改了哪个组件、参数从什么值到什么值，或它与哪一个基线做对照。该文件随总表发布，填写可公开的实验信息。

## 更新

```sh
cd ~/Benchmark
.venv/bin/python -B reports/benchmark-comparison/build_report.py
```

机器内源数据直接供汇总器读取。用 `--output` 写到临时目录可检查差分。提交前校验总表最优档、专项覆盖、数据时间和文件范围，并打开 GitHub 上的 Markdown 与 CSV 核验。

## 已核对的历史对照

| 条件 | 基线 | 优化方案 | 同档输出 TPM 变化 | TTFT P99 | 证据 run ID |
| --- | --- | --- | ---: | --- | --- |
| DeepSeek P03，900 s，七卡 C80，同用写通 | L2 | File L3 | 225,165 → 220,233（−2.19%） | 2.49 → 2.40 s | `20261129T122750.304759Z` / `20261129T130300.277326Z` |
| DeepSeek P03，900 s，六卡 C68 | 2P + 两组 2D | 4P + 2D | 196,568 → 189,556（−3.57%） | 21.31 → 2.72 s | `20261129T110548.397132Z` / `20261130T070929.391607Z` |

上面两组是单次正式结果。六卡对照同时改变 P/D 并行方式，驱动提交也有变化。阶段证据可查 Prefill 排队 P99 从 18.74 s 降到 0.64 s。同一 L2 写通配置的 1 小时 C80 测点 `20261129T132344.184903Z` 为 250,031 TPM，适用于其长稳协议。
