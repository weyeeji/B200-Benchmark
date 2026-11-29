#!/usr/bin/env python3
"""Run the six/seven-card PD comparison, 60-minute benchmark and finite replay."""

import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUNS = ROOT / "runs"
LAUNCH = ROOT / "deployment/launch.sh"
PYTHON = Path(sys.executable)
BEIJING = ZoneInfo("Asia/Shanghai")


def previous_status():
    path = RUNS / "status.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"events": []}


def record(label, message):
    status = previous_status()
    status["updated_cn"] = datetime.now(BEIJING).strftime("%Y-%m-%d %H:%M:%S")
    status["events"].append({"label": label, "text": message})
    temp = RUNS / ".status.tmp"
    temp.write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(RUNS / "status.json")
    print(f"{status['updated_cn']} {label} {message}", flush=True)


def run(command, log, *, environment=None):
    with log.open("w", encoding="utf-8") as stream:
        return subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT,
                              stdin=subprocess.DEVNULL, env=environment, check=False).returncode


def find_run(log):
    for line in reversed(log.read_text(encoding="utf-8").splitlines()):
        if line.startswith(str(RUNS) + "/") and Path(line).is_dir():
            return Path(line)
    return None


def benchmark_rows(evidence):
    if evidence is None:
        return []
    log = evidence / "benchmark.log"
    if not log.is_file():
        return []
    for line in reversed(log.read_text(encoding="utf-8").splitlines()):
        if line.startswith("Results: "):
            csv_file = Path(line[9:]) / "summary.csv"
            if csv_file.is_file():
                with csv_file.open(encoding="utf-8-sig", newline="") as file:
                    return list(csv.DictReader(file))
    return []


def summarize(evidence, shape, *, stages=True):
    rows = benchmark_rows(evidence)
    if not rows:
        if evidence is not None:
            record("运行没有正式结果", evidence.name)
        return []
    run([PYTHON, HERE / "summarize.py", evidence], evidence / "summarize.log")
    for row in rows:
        record(f"{shape} {row['experiment']} C{row['concurrency']}", (
            f"{row['status']}，成功 {row['completed_requests']}，"
            f"TTFT P99 {row['ttft_p99_ms']} ms，TPOT P99 {row['tpot_p99_ms']} ms，"
            f"输出 {row['output_tpm']} TPM。证据 {evidence.name}。"
        ))
    if stages and rows[0]["experiment"] == "P03" and not (evidence / "request-stages.json").is_file():
        run([PYTHON, HERE / "harvest.py", evidence], evidence / "harvest.log")
    return rows


def alive(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


def wait_first(log, pid):
    while alive(pid):
        time.sleep(15)
    return find_run(log)


def stash_failed_start(shape):
    key = RUNS / f".{shape}-hicache-admin"
    secret = key.read_text().strip() if key.is_file() else ""
    for role in ("router", "decode-secondary", "decode", "prefill"):
        name = f"dsv41-agentx-{shape}-{role}"
        output = RUNS / f"{shape}-{role}-startup.log"
        fetched = subprocess.run(["docker", "logs", "--timestamps", name],
                                 capture_output=True, text=True, check=False)
        contents = fetched.stdout + fetched.stderr
        output.write_text(contents.replace(secret, "[redacted]") if secret else contents)


def deployment(shape, action, *, environment=None):
    log = RUNS / f"{shape}-{action}.log"
    return run([LAUNCH, shape, action], log, environment=environment)


def smoke(shape, long_lines=2600):
    stamp = datetime.now(BEIJING).strftime("%Y%m%dT%H%M%S")
    evidence = RUNS / f"{stamp}-{shape}-gate"
    evidence.mkdir()
    command = [PYTHON, HERE / "smoke.py", shape, "--timeout", "2400", "--long-lines", str(long_lines)]
    with (evidence / "smoke.json").open("w") as out, (evidence / "smoke.log").open("w") as err:
        code = subprocess.run(command, stdout=out, stderr=err, stdin=subprocess.DEVNULL,
                              check=False).returncode
    record("P/D 交接验收", f"{shape} {'通过' if code == 0 else '失败'}。证据 {evidence.name}。")
    return code == 0


def timed(shape, concurrency, seconds, *, trace=False, cache="l2"):
    log = RUNS / f"{shape}-C{concurrency}-{seconds}s-{cache}-driver.log"
    record("启动定时回放", f"{shape}，{cache}，C{concurrency}，发流 {seconds} 秒。")
    environment = os.environ | {"DSV41_P_CACHE_CONTROL_TAG": cache}
    with log.open("w", encoding="utf-8") as stream:
        process = subprocess.Popen([HERE / "run-timed.sh", shape, str(concurrency), str(seconds)],
                                   stdout=stream, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL, env=environment)
        while process.poll() is None and find_run(log) is None:
            time.sleep(1)
        evidence = find_run(log)
        if trace and evidence is not None and process.poll() is None:
            roles = ["--role", "prefill", "--role", "decode"]
            if shape == "2p4d":
                roles.extend(("--role", "decode-secondary"))
            command = [PYTHON, HERE / "trace.py", "capture", evidence, "--elapsed", "75", *roles]
            run(command, evidence / "trace-capture.log")
        process.wait()
    rows = summarize(evidence, shape)
    if trace and evidence is not None:
        run([PYTHON, HERE / "trace.py", "summarize", evidence], evidence / "trace-summary.log")
    return rows[0] if rows else None


def passing(row):
    return row is not None and row["status"] == "pass"


def score(row):
    return float(row["output_tpm"]) if passing(row) else -1


def switch(current, target, *, resume=False):
    if current and deployment(current, "stop"):
        raise RuntimeError(f"failed to stop {current}")
    record("切换 P/D 布局", target)
    action = "resume" if resume else "start"
    if deployment(target, action) == 0 and smoke(target):
        return True
    stash_failed_start(target)
    deployment(target, "stop")
    return False


def archive(shape, tag):
    stamp = datetime.now(BEIJING).strftime("%Y%m%dT%H%M%S")
    roles = ("prefill", "decode", "decode-secondary", "router") if shape == "2p4d" else ("prefill", "decode", "router")
    mapping = {}
    for role in roles:
        name = f"dsv41-agentx-{shape}-{role}"
        exists = subprocess.run(["docker", "inspect", name], stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, check=False).returncode == 0
        if exists:
            saved = f"{name}-{tag}-{stamp}"
            subprocess.run(["docker", "rename", name, saved], check=True, stdout=subprocess.DEVNULL)
            mapping[name] = saved
    return mapping


def restore(shape, mapping):
    deployment(shape, "stop")
    archive(shape, "cache-trial")
    for name, saved in mapping.items():
        subprocess.run(["docker", "rename", saved, name], check=True, stdout=subprocess.DEVNULL)
    if deployment(shape, "resume") or not smoke(shape):
        raise RuntimeError(f"restoring {shape} after the L3 trial failed")


def cache_change(shape, action, *, policy="timeout"):
    stamp = datetime.now(BEIJING).strftime("%Y%m%dT%H%M%S.%f")
    log = RUNS / f"{shape}-hicache-{action}-{stamp}.log"
    code = run([PYTHON, HERE / "l3_control.py", shape, action, "--prefetch-policy", policy], log)
    if code:
        record("HiCache 管理接口返回错误", f"{action} · {log.name}。")
    return code == 0


def cache_lab(shape, mode):
    driver = HERE / "cache-lab.sh"
    if not driver.is_file():
        return
    output = RUNS / f"{shape}-{mode}-prefix-lab.log"
    code = run([driver, shape, mode], output)
    record("固定前缀缓存核验", f"{mode} {'通过' if code == 0 else '失败'}。证据 {output.name}。")


def compare_cache(shape, concurrency, original):
    """Compare file L3 with L2 at the same write policy and layout."""
    record("准备 NVMe L3 对照", f"{shape}，C{concurrency}，两档均使用 write_through。")
    if deployment(shape, "stop"):
        raise RuntimeError(f"failed to stop {shape} before cache comparison")
    saved = archive(shape, "before-cache-trial")
    environment = os.environ | {"DSV41_L3_TRIAL": "1", "DSV41_P_WRITE_POLICY": "write_through"}
    if deployment(shape, "start", environment=environment) or not smoke(shape):
        stash_failed_start(shape)
        restore(shape, saved)
        return "l2"
    if not cache_change(shape, "status"):
        restore(shape, saved)
        return "l2"

    cache_lab(shape, "l2")
    if not cache_change(shape, "flush"):
        restore(shape, saved)
        return "l2"
    l2 = timed(shape, concurrency, 900, cache="l2-write-through")

    if not cache_change(shape, "flush"):
        restore(shape, saved)
        return "l2"
    booted_file = not cache_change(shape, "attach", policy="wait_complete")
    if booted_file:
        record("使用启动参数加载 L3", f"{shape} 的动态挂载未通过，尝试相同布局的文件后端启动路径。")
        if deployment(shape, "stop"):
            raise RuntimeError(f"failed to stop {shape} before enabling the file backend")
        archive(shape, "l2-wt-before-file")
        if deployment(shape, "start", environment=environment | {"DSV41_L3_BOOT_FILE": "1"}) or not smoke(shape):
            stash_failed_start(shape)
            restore(shape, saved)
            return "l2"
    cache_change(shape, "status")
    cache_lab(shape, "l3")
    if not cache_change(shape, "flush"):
        restore(shape, saved)
        return "l2"
    if not booted_file:
        if not cache_change(shape, "detach") or not cache_change(shape, "attach", policy="timeout"):
            restore(shape, saved)
            return "l2"
    l3 = timed(shape, concurrency, 900, cache="l3-file-write-through")

    if score(l3) >= max(score(l2), score(original)) and passing(l3):
        return "l3-file-write-through"
    if score(l2) >= score(original) and passing(l2):
        if cache_change(shape, "flush") and cache_change(shape, "detach"):
            return "l2-write-through"
    restore(shape, saved)
    return "l2"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-log", type=Path, required=True)
    parser.add_argument("--first-pid", type=int, required=True)
    parser.add_argument("--resume-candidate", action="store_true")
    args = parser.parse_args()
    first = wait_first(args.first_log, args.first_pid)
    first_rows = summarize(first, "2p4d")
    base = first_rows[0] if first_rows else None
    initial_shape = "2p4d"
    if not first_rows:
        stash_failed_start("2p4d")
        if not switch("2p4d", "2p2d"):
            raise RuntimeError("six-card and known four-card startup both failed")
        initial_shape = "2p2d"
        base = timed(initial_shape, 64, 900)

    candidate_started = switch(initial_shape, "3p4d", resume=args.resume_candidate)
    candidate = timed("3p4d", 64, 900) if candidate_started else None
    if candidate_started and score(candidate) > score(base):
        shape, baseline = "3p4d", candidate
    else:
        shape, baseline = initial_shape, base
        if not switch("3p4d" if candidate_started else None, shape, resume=True):
            raise RuntimeError(f"could not restore {shape}")

    if passing(baseline):
        concurrency = 64
        high = timed(shape, 80, 900)
        if score(high) > score(baseline):
            concurrency = 80
            baseline = high
    else:
        for concurrency in (48, 32, 16):
            baseline = timed(shape, concurrency, 900)
            if passing(baseline):
                break
        else:
            raise RuntimeError(f"{shape} produced no valid passing load point")

    cache = compare_cache(shape, concurrency, baseline)
    record("选定长窗布局", f"{shape}，{cache}，C{concurrency}。以通过 SLA 的输出 TPM 选择。")
    hourly = timed(shape, concurrency, 3600, trace=True, cache=cache)
    if not passing(hourly) and concurrency > 32:
        lower = 64 if concurrency == 80 else max(32, concurrency - 16)
        alternate = timed(shape, lower, 3600, cache=cache)
        if passing(alternate):
            concurrency = lower
    fixed_log = RUNS / f"{shape}-P01-P02-driver.log"
    record("启动定长检查", f"{shape}，P01/P02 C16。")
    environment = os.environ | {"DSV41_P_CACHE_CONTROL_TAG": cache}
    run([HERE / "run-fixed.sh", shape, "16"], fixed_log, environment=environment)
    summarize(find_run(fixed_log), shape, stages=False)

    finite_log = RUNS / f"{shape}-finite-driver.log"
    record("启动有限全量回放", f"{shape}，C{concurrency}，393 条根轨迹。")
    finite_exit = run([HERE / "run-finite.sh", shape, str(concurrency)], finite_log, environment=environment)
    evidence = find_run(finite_log)
    if evidence is not None and (evidence / "replay/coverage.json").is_file():
        run([PYTHON, HERE / "finite-summary.py", evidence], evidence / "summarize.log")
        result = json.loads((evidence / "finite-summary.json").read_text(encoding="utf-8"))
        record("有限全量核对", (
            f"{result['status']}，完整根轨迹 {result['complete_roots']}/{result['selected_roots']}，"
            f"成功 {result['successful_requests']}/{result['expected_requests']}。证据 {evidence.name}。"
        ))
    else:
        record("有限全量未产出覆盖清单", f"退出码 {finite_exit}，{finite_log.name}。")
    run([PYTHON, ROOT / "tutorial-src/build.py", "--remote-copy"], RUNS / "tutorial-build.log")
    return finite_exit


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, ValueError) as error:
        record("实验中断", str(error))
        raise
