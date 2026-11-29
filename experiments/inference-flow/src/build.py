#!/usr/bin/env python3
"""Build the self-contained visualization from the retained compact evidence."""
import argparse
import json
from pathlib import Path

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
BASE = ROOT.parent
FOUR = "../deepseek-v41-flash-1017-4b200-pd/experiments/dsv41-flash-1017-4b200-pd/sglang/"
GLM = "../glm-53-flash-7b200/evidence/"
OBSERVATIONS = [
    {"name":"DeepSeek 七卡，1,000 输入","source":"隔离请求计数与 P/D 日志",
     "href":"evidence/deepseek-link-probe.json",
     "value":"两条请求的 P 侧均估算 17.779 MiB 状态交接。复访命中 768 个输入 token。",
     "note":"进程计数为块级估算。客户端、D 与 P 用 SSE response ID 和 bootstrap room 精确配对。可在上方看各卡实际 NVLink 增量。"},
    {"name":"GLM 六卡，1,000 输入","source":"隔离请求与 Decode 连接器",
     "href":"evidence/glm-link-probe.json",
     "value":"冷算和复访各有 4 次 NIXL 传输，共 252,070,912 B（240.394 MiB）每请求。",
     "note":"使用 4,352-token block 和混合状态池。两条 Usage 都未报告前缀命中。不能用逻辑 latent 大小换算实际流量。"},
    {"name":"DeepSeek 四卡 TP2，NVLink 热身","source":"P/D NCCL trace",
     "href":FOUR+"diagnostics/nvlink-p16k-20261126T135435Z/c64-warmup-gpu-trace.json",
     "value":"两个 P rank 各 516 次 BF16 Ring AllReduce。核函数时长和 257.48 / 256.58 ms。",
     "note":"时长按 rank 求和，可相互重叠。没有对应 payload 或吞吐。"},
    {"name":"DeepSeek 四卡 Prefill CP2","source":"CP2 热身 trace",
     "href":FOUR+"diagnostics/nvlink-p16k-cp2-20261126T151040Z/c64-warmup-gpu-trace.json",
     "value":"两个 P rank 各新增 1,068 条 Ring AllGather 记录，时长和 195.19 / 180.24 ms。",
     "note":"证明额外集合通信。热身核函数和正式请求时序分别记录。"},
    {"name":"DeepSeek 四卡 C68","source":"P 侧连接器直方图",
     "href":FOUR+"P03-C68-20261126T165705.148723Z/stage-metrics.json",
     "value":"P 侧约 131.355 MiB／直方图样本，平均 36.11 ms／样本。",
     "note":"估算含 KV 块、状态、复制因子。指标名的 MB 实际为 MiB。样本不等于请求。"},
    {"name":"GLM 六卡，32K 冷与复访","source":"客户端、P 和 D 请求 ID 对账",
     "href":GLM+"pd-prefix-trace-summary.json",
     "value":"TTFT 2,508.34 → 541.53 ms，D 的 KV 在途 1,551.46 → 401.12 ms。",
     "note":"两条请求。D 所需外部逻辑 token 32,767 → 2,303。计时包括等待和协议。"},
    {"name":"GLM 六卡，历史 128K L3","source":"NIXL 历史 20 个成功样本",
     "href":GLM+"historical/nixl-c1.json",
     "value":"NVMe 实读每请求 1,801,519,104 B。历史 NIXL transfer_bytes 中位数 3,382,899,712 B。",
     "note":"NVMe 读和连接器遥测口径不同，历史连接器的 rank 归集规则仍待对账。"},
    {"name":"GLM 六卡，15 分钟 AgentX C8","source":"正式窗口",
     "href":GLM+"run-index.json",
     "value":"259 条正式请求全部成功。输出 14,814 TPM，TTFT P99 21.37 s，TPOT P99 7.81 ms。",
     "note":"2026-11-29 gxeng，900 s 发流，最后响应在截流后约 13.38 s。预热导出的类型统计另有 45 个 other 标签，未计入正式行。"},
]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"index.html")
    args=parser.parse_args()
    evidence=ROOT/"evidence"
    models={name:read(evidence/f"{name}-memory.json") for name in ("deepseek","glm")}
    probes=[]
    for name in ("deepseek","glm"):
        files=sorted(evidence.glob(f"{name}-link-*.json"))
        if not files:
            continue
        runs=[read(file) for file in files]
        entry={"model":runs[0]["model"],"rows":[]}
        for index,run in enumerate(runs,1):
            entry["rows"].extend({**row,"trial":index,"evidence":files[index-1].name}
                                 for row in run["rows"])
        probes.append(entry)
    staged=read(BASE/"glm-53-flash-7b200/evidence/pd-prefix-trace-summary.json")["rows"]
    ready="、".join(doc["model"] for doc in probes)
    status=("本轮隔离请求设备计数已核对 " + ready + "。 " if ready else "")+(
        "轮播覆盖数据路径和对应的数学账目。现有观测能分辨单个请求窗口里的设备链路发送／接收、连接器计数和部分原语。"
        "每条链路计数并未提供到单请求、单层与单个 CUDA kernel 的联合映射。原始日志和快照保留在 gxeng。"
    )
    data={"models":models,"probes":probes,"stageRows":staged,"observations":OBSERVATIONS,"status":status}
    shell=(SRC/"page.html").read_text(encoding="utf-8")
    replacements={"STYLE":(SRC/"style.css").read_text(encoding="utf-8"),
                  "SCRIPT":(SRC/"flow.js").read_text(encoding="utf-8"),
                  "DATA":json.dumps(data,ensure_ascii=False,separators=(",",":")).replace("<",r"\u003c")}
    for key,value in replacements.items():
        marker="@@" + key + "@@"
        if shell.count(marker)!=1:
            raise ValueError(f"exactly one {marker} required")
        shell=shell.replace(marker,value)
    args.output.write_text(shell,encoding="utf-8",newline="\n")


if __name__=="__main__":
    main()
