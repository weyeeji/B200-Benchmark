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
    if not (evidence / "analysis.json").is_file():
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
            if shape in ("2p4d", "3p2x2d"):
                roles.extend(("--role", "decode-secondary"))
            command = [PYTHON, HERE / "trace.py", "capture", evidence, "--elapsed", "75", *roles]
            run(command, evidence / "trace-capture.log")
        process.wait()
    rows = summarize(evidence, shape)
    if trace and evidence is not None:
        analyze_trace(evidence, rows)
    if rows and cache == "l3-file-write-through":
        measure_storage_hits(evidence, rows[0])
    return rows[0] if rows else None


def measure_storage_hits(evidence, row):
    path = evidence / "analysis.json"
    analysis = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    points = analysis.get("points") or [{}]
    observer = points[0].get("observer", {})
    counters = (observer.get("roles", {}).get("prefill", {}).get("counter_deltas", {})
                if observer.get("scope") == "formal send phase" else {})
    delta = (counters.get("sglang:prefill_effective_tokens_total/storage_hit") or {}).get("delta")
    row["effective_storage_tokens"] = delta
    detail = f"{delta:,.0f} 个" if delta is not None else "指标缺失"
    record("正式窗口 L3 实效命中", f"{detail}。证据 {evidence.name}。")


def analyze_trace(evidence, rows):
    run([PYTHON, HERE / "trace.py", "summarize", evidence], evidence / "trace-summary.log")
    path = evidence / "gpu-trace.json"
    capture = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    overlap = any(rank.get("has_gpu_activity_at_or_after_formal_start")
                  for group in capture.get("captures", []) for rank in group["ranks"])
    record("预热 GPU trace", f"{capture.get('status', 'unavailable')}，正式窗口重叠 {overlap}。证据 {evidence.name}。")
    if rows:
        rows[0]["trace_overlapped_formal"] = overlap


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
    roles = ("prefill", "decode", "decode-secondary", "router") if shape in ("2p4d", "3p2x2d") else ("prefill", "decode", "router")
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


def cache_change(shape, action, *, policy="timeout", backend=None, store_subdir=None):
    stamp = datetime.now(BEIJING).strftime("%Y%m%dT%H%M%S.%f")
    log = RUNS / f"{shape}-hicache-{action}-{stamp}.log"
    command = [PYTHON, HERE / "l3_control.py", shape, action, "--prefetch-policy", policy]
    if backend is not None:
        command.extend(("--expect-backend", backend))
    if store_subdir is not None:
        command.extend(("--store-subdir", store_subdir))
    code = run(command, log)
    if code:
        record("HiCache 管理接口返回错误", f"{action} · {log.name}。")
    return code == 0


def cache_lab(shape, mode, tokens=16384, suffix=0, store_subdir=None):
    driver = HERE / "cache-lab.sh"
    if not driver.is_file():
        record("固定前缀缓存核验", f"{mode} 缺少运行入口 {driver.name}。")
        return False
    trial = "" if (tokens, suffix) == (16384, 0) else f"-{tokens}-{suffix}"
    if store_subdir is not None:
        trial += "-cold-disk"
    output = RUNS / f"{shape}-{mode}{trial}-prefix-lab.log"
    command = [driver, shape, mode, str(tokens), str(suffix)]
    if store_subdir is not None:
        command.append(store_subdir)
    code = run(command, output)
    record("固定前缀缓存核验", f"{mode}，内容 {tokens}，探测后缀 {suffix}，{'通过' if code == 0 else '失败'}。证据 {output.name}。")
    return code == 0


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
    if not cache_change(shape, "status", backend="off"):
        restore(shape, saved)
        return "l2"

    l2_verified = cache_lab(shape, "l2")
    if not cache_change(shape, "flush"):
        restore(shape, saved)
        return "l2"
    l2 = timed(shape, concurrency, 900, cache="l2-write-through")

    prefer_l2_wt = passing(l2) and score(l2) >= score(original)

    if not l2_verified:
        record("NVMe L3 暂缓", "冷前缀对照未通过，保留有效的 L2 配置。")
        if prefer_l2_wt:
            return "l2-write-through"
        restore(shape, saved)
        return "l2"

    if not cache_change(shape, "flush"):
        restore(shape, saved)
        return "l2"
    booted_file = not cache_change(shape, "attach", policy="wait_complete")
    if booted_file:
        record("使用启动参数加载 L3", f"{shape} 的动态挂载未通过，尝试相同布局的文件后端启动路径。")
        if deployment(shape, "stop"):
            raise RuntimeError(f"failed to stop {shape} before enabling the file backend")
        archive(shape, "l2-wt-before-file")
        boot_environment = environment | {"DSV41_L3_BOOT_FILE": "1", "DSV41_L3_BOOT_PREFETCH_POLICY": "wait_complete"}
        if deployment(shape, "start", environment=boot_environment) or not smoke(shape):
            stash_failed_start(shape)
            restore(shape, saved)
            return "l2"
    l3_verified = cache_change(shape, "status", backend="file", policy="wait_complete") and cache_lab(shape, "l3")
    if not cache_change(shape, "flush"):
        restore(shape, saved)
        return "l2"
    l3 = None
    if l3_verified:
        # A same-backend PUT changes only policies and preserves the seeded files.
        if cache_change(shape, "attach") and cache_change(shape, "status", backend="file"):
            l3 = timed(shape, concurrency, 900, cache="l3-file-write-through")
        else:
            if deployment(shape, "stop"):
                raise RuntimeError(f"failed to stop {shape} before changing the L3 prefetch policy")
            archive(shape, "l3-lab-before-timeout")
            boot_environment = environment | {"DSV41_L3_BOOT_FILE": "1"}
            if deployment(shape, "start", environment=boot_environment) == 0 and smoke(shape):
                if cache_change(shape, "status", backend="file"):
                    l3 = timed(shape, concurrency, 900, cache="l3-file-write-through")
            else:
                stash_failed_start(shape)
        if (passing(l3) and (l3["effective_storage_tokens"] or 0) > 0
                and score(l3) >= max(score(l2), score(original))):
            return "l3-file-write-through"
        if (prefer_l2_wt and cache_change(shape, "flush") and cache_change(shape, "detach")
                and cache_change(shape, "status", backend="off")):
            return "l2-write-through"
    elif prefer_l2_wt and cache_change(shape, "detach") and cache_change(shape, "status", backend="off"):
        return "l2-write-through"

    restore(shape, saved)
    return "l2"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-log", type=Path)
    parser.add_argument("--first-pid", type=int)
    parser.add_argument("--resume-candidate", action="store_true")
    parser.add_argument("--candidate-log", type=Path, help="adopt an in-flight seven-card C64 run")
    parser.add_argument("--candidate-pid", type=int)
    parser.add_argument("--candidate-c68-log", type=Path, help="adopt an in-flight seven-card C68 run")
    parser.add_argument("--candidate-c68-pid", type=int)
    parser.add_argument("--try-replicated-decode", action="store_true")
    parser.add_argument("--selected-shape", choices=("2p4d", "3p4d", "3p2x2d", "2p2d"))
    parser.add_argument("--selected-evidence", type=Path, help="resume after layout selection from a passing measured point")
    parser.add_argument("--selected-running", action="store_true", help="adopt the selected layout from an already-started service")
    parser.add_argument("--resume-cache-followup", action="store_true", help="continue from a measured L2-WT baseline")
    parser.add_argument("--adopt-file-log", type=Path, help="wait on an in-flight File L3 comparison and verify cold disk")
    parser.add_argument("--adopt-file-pid", type=int)
    args = parser.parse_args()
    if bool(args.selected_shape) != bool(args.selected_evidence):
        parser.error("--selected-shape and --selected-evidence are required together")
    if args.resume_cache_followup and not args.selected_shape:
        parser.error("cache follow-up requires the selected L2-WT measurement")
    if bool(args.adopt_file_log) != bool(args.adopt_file_pid) or (args.adopt_file_log and not args.selected_shape):
        parser.error("adopting a File L3 comparison requires its log, PID, and selected L2-WT measurement")
    if args.selected_shape:
        shape = args.selected_shape
        evidence = args.selected_evidence.resolve()
        if evidence.parent != RUNS or not evidence.is_dir():
            parser.error("selected evidence must be an attempt under this campaign's runs")
        rows = benchmark_rows(evidence)
        if len(rows) != 1 or not passing(rows[0]) or rows[0]["experiment"] != "P03":
            raise RuntimeError(f"could not load a passing selected P03 measurement from {evidence}")
        if args.adopt_file_log:
            completed = wait_first(args.adopt_file_log, args.adopt_file_pid)
            file_rows = summarize(completed, shape)
            result = file_rows[0] if file_rows else None
            if result:
                measure_storage_hits(completed, result)
            return finish_file_comparison(shape, rows[0], result, attached=True, file_verified=True)
        ready = smoke(shape) if args.selected_running else switch(None, shape, resume=True)
        if not ready:
            raise RuntimeError(f"restarting selected layout {shape} failed")
        if args.resume_cache_followup:
            return finish_cache_followup(shape, rows[0])
        return finish_campaign(shape, rows[0])
    if not args.first_log or not args.first_pid:
        parser.error("--first-log and --first-pid are required for a new layout comparison")
    if bool(args.candidate_log) != bool(args.candidate_pid):
        parser.error("--candidate-log and --candidate-pid are required together")
    if bool(args.candidate_c68_log) != bool(args.candidate_c68_pid) or (args.candidate_c68_log and not args.candidate_log):
        parser.error("adopting C68 requires both candidate logs and PIDs")
    first = wait_first(args.first_log, args.first_pid)
    first_rows = summarize(first, "2p4d")
    base = first_rows[0] if first_rows else None
    initial_shape = "2p4d"
    if not first_rows:
        if args.candidate_log:
            raise RuntimeError("cannot adopt the candidate without the first point's completed summary")
        stash_failed_start("2p4d")
        if not switch("2p4d", "2p2d"):
            raise RuntimeError("six-card and known four-card startup both failed")
        initial_shape = "2p2d"
        base = timed(initial_shape, 64, 900)

    if args.candidate_log:
        candidate_started = True
        candidate_rows = summarize(wait_first(args.candidate_log, args.candidate_pid), "3p4d")
        candidate = candidate_rows[0] if candidate_rows else None
    else:
        candidate_started = switch(initial_shape, "3p4d", resume=args.resume_candidate)
        candidate = timed("3p4d", 64, 900) if candidate_started else None
    if candidate is not None and not passing(candidate) and not passing(base):
        for target in (48, 32, 16):
            candidate = timed("3p4d", target, 900)
            if passing(candidate):
                break
    if args.candidate_c68_log:
        new_rows = summarize(wait_first(args.candidate_c68_log, args.candidate_c68_pid), "3p4d")
        candidate = max((candidate, new_rows[0] if new_rows else None), key=score)
    elif passing(candidate):
        candidate = max((candidate, timed("3p4d", 68, 900)), key=score)

    candidate_shape = "3p4d"
    active_shape = "3p4d" if candidate_started else None
    if args.try_replicated_decode and passing(candidate):
        active_shape = "3p2x2d" if switch(active_shape, "3p2x2d") else None
        if active_shape is not None:
            split = timed(active_shape, 64, 900)
            if passing(split):
                split = max((split, timed(active_shape, 68, 900)), key=score)
            if score(split) > score(candidate):
                candidate_shape, candidate = active_shape, split

    if not switch(active_shape, initial_shape, resume=True):
        raise RuntimeError(f"could not restore {initial_shape}")
    if passing(base):
        base = max((base, timed(initial_shape, 68, 900)), key=score)
    else:
        for target in (48, 32, 16):
            base = timed(initial_shape, target, 900)
            if passing(base):
                break

    shape, baseline = initial_shape, base
    if passing(candidate) and score(candidate) >= score(base):
        if switch(initial_shape, candidate_shape, resume=True):
            shape, baseline = candidate_shape, candidate
        elif not switch(None, initial_shape, resume=True):
            raise RuntimeError(f"could not restore {initial_shape} after the seven-card restart")

    if not passing(baseline):
        raise RuntimeError(f"{shape} produced no valid passing load point")
    return finish_campaign(shape, baseline)


def finish_campaign(shape, baseline):
    if int(baseline["concurrency"]) != 80:
        baseline = max((baseline, timed(shape, 80, 900)), key=score)
    concurrency = int(baseline["concurrency"])

    # The previously verified four-card C68 reached higher TPM than six-card C64.
    # Rerun the four-card point on this campaign before selecting the longer run.
    if shape != "2p2d" and score(baseline) < 189_210:
        started = switch(shape, "2p2d")
        four = timed("2p2d", 68, 900) if started else None
        if score(four) > score(baseline):
            shape, concurrency, baseline = "2p2d", 68, four
        elif not switch("2p2d" if started else None, shape, resume=True):
            raise RuntimeError(f"could not restore {shape} after the four-card comparison")

    cache = compare_cache(shape, concurrency, baseline)
    record("选定长窗布局", f"{shape}，{cache}，C{concurrency}。以通过 SLA 的输出 TPM 选择。")
    concurrency = stable_long(shape, concurrency, cache)
    return finish_validation(shape, concurrency, cache)


def stable_long(shape, concurrency, cache, *, trace=True):
    for target in dict.fromkeys((concurrency, *(point for point in (64, 48, 32, 16) if point < concurrency))):
        hourly = timed(shape, target, 3600, trace=trace, cache=cache)
        if hourly and hourly.get("trace_overlapped_formal"):
            record("重跑正式窗口", f"{shape} C{target}，上次 trace 与正式窗口重叠。")
            hourly = timed(shape, target, 3600, cache=cache)
        if passing(hourly):
            return target
    raise RuntimeError(f"{shape} produced no valid 60-minute point at or below C{concurrency}")


def finish_cache_followup(shape, baseline):
    cache = "l2-write-through"
    tested_c = int(baseline["concurrency"])
    record("补测 File L3", f"{shape} C{tested_c}，复核不同前缀边界，再测启用文件层的 900 秒。")
    if not cache_change(shape, "status", backend="off") or not cache_change(shape, "flush"):
        raise RuntimeError(f"could not verify the quiet L2 baseline before retesting {shape}")
    file_verified = False
    attached = False
    for tokens, suffix in ((8192, 0), (16380, 0), (16384, 1024)):
        if not cache_lab(shape, "l2", tokens, suffix) or not cache_change(shape, "flush"):
            continue
        attached = cache_change(shape, "attach", policy="wait_complete")
        if not attached:
            break
        file_verified = cache_lab(shape, "l3", tokens, suffix)
        if file_verified:
            break
        if not cache_change(shape, "flush") or not cache_change(shape, "detach"):
            raise RuntimeError(f"could not safely detach the test L3 backend on {shape}")
        attached = False

    l3_mode = "l3-file-write-through"
    result = None
    if cache_change(shape, "flush") and cache_change(shape, "attach"):
        attached = True
        if cache_change(shape, "status", backend="file"):
            result = timed(shape, tested_c, 900, cache=l3_mode)
    return finish_file_comparison(shape, baseline, result, attached=attached, file_verified=file_verified)


def finish_file_comparison(shape, baseline, result, *, attached, file_verified):
    cache = "l2-write-through"
    l3_mode = "l3-file-write-through"
    tested_c = int(baseline["concurrency"])

    def return_to_l2():
        if not cache_change(shape, "flush") or not cache_change(shape, "detach"):
            raise RuntimeError(f"could not restore the verified L2 configuration on {shape}")

    if attached:
        return_to_l2()
    if not cache_change(shape, "status", backend="off"):
        raise RuntimeError(f"L2 baseline state did not recover on {shape}")

    if file_verified and cache_lab(shape, "l2", 16380, 0) and cache_change(shape, "flush"):
        subdir = datetime.now(BEIJING).strftime("proof-%Y%m%dT%H%M%S%f")
        store = Path("/mnt/data/deepseek-v41/cq-b200-agentx-l3") / shape / subdir
        store.mkdir(mode=0o750)
        record("验证冷 NVMe 复用", f"{shape}，两条服务端 16384-token 前缀，使用全新实验目录。")
        if cache_change(shape, "attach", policy="wait_complete", store_subdir=subdir):
            cold = cache_lab(shape, "l3", 16380, 0, store_subdir=subdir)
            record("冷 NVMe 复用验证", "通过盘读及实效一致性检查。" if cold else "尚未同时通过盘读和实效检查。")
            return_to_l2()

    if (file_verified and passing(result) and (result["effective_storage_tokens"] or 0) > 0
            and score(result) > score(baseline) and cache_change(shape, "attach")):
        if cache_change(shape, "status", backend="file"):
            hourly = timed(shape, tested_c, 3600, cache=l3_mode)
            if passing(hourly) and (hourly["effective_storage_tokens"] or 0) > 0:
                return finish_validation(shape, tested_c, l3_mode)
        return_to_l2()
    if not cache_change(shape, "status", backend="off"):
        raise RuntimeError(f"L2 baseline state did not recover on {shape}")
    stable_c = stable_long(shape, tested_c, cache, trace=False)
    return finish_validation(shape, stable_c, cache)


def finish_validation(shape, concurrency, cache):
    fixed_log = RUNS / f"{shape}-P01-P02-driver.log"
    record("启动定长检查", f"{shape}，P01/P02 C16。")
    environment = os.environ | {"DSV41_P_CACHE_CONTROL_TAG": cache}
    fixed_exit = run([HERE / "run-fixed.sh", shape, "16"], fixed_log, environment=environment)
    fixed = summarize(find_run(fixed_log), shape, stages=False)
    if fixed_exit or len(fixed) != 2 or not all(map(passing, fixed)):
        record("定长检查未全部达标", f"P01/P02 · 退出码 {fixed_exit}，{fixed_log.name}。")

    finite_log = RUNS / f"{shape}-finite-driver.log"
    record("启动有限全量回放", f"{shape}，C{concurrency}，393 条根轨迹。")
    finite_exit = run([HERE / "run-finite.sh", shape, str(concurrency)], finite_log, environment=environment)
    finished = False
    evidence = find_run(finite_log)
    if evidence is not None and (evidence / "replay/coverage.json").is_file():
        run([PYTHON, HERE / "finite-summary.py", evidence], evidence / "summarize.log")
        result = json.loads((evidence / "finite-summary.json").read_text(encoding="utf-8"))
        finished = result["selected_roots"] == result["complete_roots"] == 393 and (
            result["expected_requests"] == result["successful_requests"] == 98_827
        )
        record("有限全量核对", (
            f"{result['status']}，完整根轨迹 {result['complete_roots']}/{result['selected_roots']}，"
            f"成功 {result['successful_requests']}/{result['expected_requests']}。证据 {evidence.name}。"
        ))
    else:
        record("有限全量未产出覆盖清单", f"退出码 {finite_exit}，{finite_log.name}。")
    run([PYTHON, ROOT / "tutorial-src/build.py", "--remote-copy"], RUNS / "tutorial-build.log")
    return finite_exit or int(not finished)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, ValueError) as error:
        record("实验中断", str(error))
        raise
