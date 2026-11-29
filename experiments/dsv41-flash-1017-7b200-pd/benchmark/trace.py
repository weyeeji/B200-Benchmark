#!/usr/bin/env python3
"""Capture or summarize a bounded native SGLang CPU/CUDA warmup trace."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent.parent
PORTS = {"prefill": 32301, "decode": 32302, "decode-secondary": 32305}
PROFILE_STEPS = 12
PROGRESS = re.compile(r"Phase warmup progress\s*\|.*?elapsed=([\d.]+)s")
END_WARMUP = ("Phase agentic.warmup (warmup) complete |", "Phase profiling (profiling) started |")
FORMAL_START = re.compile(r"PhaseRecordsStats\(phase=CreditPhase.PROFILING,.*?\bstart_ns=(\d+)")


def write_json(path, result):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    with path.open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def helper(name, override=None):
    predecessor = "dsv41-flash-1017-4b200-pd"
    candidates = [
        ROOT.parent / predecessor / "benchmark" / name,
        ROOT.parent / "deepseek-v41-flash-1017-4b200-pd" / "experiments" / predecessor / "benchmark" / name,
    ]
    path = override or next((candidate for candidate in candidates if candidate.is_file()), candidates[0])
    if not path.is_file():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location(path.stem.replace("-", "_"), path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module


def formal_log(plan, log_root):
    run_id = plan["run_id"]
    if not re.fullmatch(r"[\w.-]+", run_id) or run_id in (".", ".."):
        raise ValueError("Invalid Benchmark run ID")
    points = [p for p in plan["points"] if p["experiment"] == "P03"]
    if len(points) != 1:
        raise ValueError("Trace capture requires a plan with exactly one P03 point")
    point = points[0]
    point_dir = Path(point["point_dir"])
    if point_dir.is_absolute() or ".." in point_dir.parts:
        raise ValueError("Invalid P03 point path")
    return log_root / run_id / point_dir / "formal.log", point


def warmup_progress(log):
    latest = None
    if log.is_file():
        with log.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                if any(marker in line for marker in END_WARMUP):
                    return None, True
                if match := PROGRESS.search(line):
                    latest = (float(match[1]), line.rstrip())
    return latest, False


def wait_for_warmup(evidence, log_root, elapsed, timeout):
    deadline = time.monotonic() + timeout
    plan_path = evidence / "plan.json"
    while time.monotonic() < deadline:
        if plan_path.is_file():
            try:
                plan = read_json(plan_path)
            except json.JSONDecodeError:
                time.sleep(1)
                continue
            log, point = formal_log(plan, log_root)
            progress, ended = warmup_progress(log)
            if ended:
                raise RuntimeError(f"Warmup already ended in {log}")
            if progress is not None and progress[0] >= elapsed:
                return plan, log, point, progress
        if (evidence / "observer-status.json").is_file():
            raise RuntimeError("Benchmark subprocess finished before requested warmup interval")
        time.sleep(1)
    raise TimeoutError(f"Did not observe {elapsed:g}s native warmup in the selected run within {timeout:g}s")


def check_identity(arm):
    started = subprocess.check_output(
        ["docker", "inspect", "-f", "{{.State.StartedAt}}", arm["container"]],
        text=True, timeout=8,
    ).strip()
    if started != arm["started_at"]:
        raise RuntimeError(f"{arm['container']} no longer matches the recorded deployment")


def capture_role(role, arm, evidence, plan, log, point, progress, elapsed, simultaneous):
    path = evidence / "trace" / f"{role}.json"
    relative = Path("cq-agentx-profiles") / plan["run_id"] / role
    destination = ROOT / "deployment" / "cache" / role / relative
    endpoint = f"http://127.0.0.1:{PORTS[role]}/start_profile"
    payload = {
        "output_dir": str(Path("/root/.cache/sglang") / relative),
        "num_steps": PROFILE_STEPS,
        "activities": ["CPU", "GPU"],
        "with_stack": False, "record_shapes": False, "merge_profiles": False, "profile_by_stage": False,
        "profile_prefix": f"{plan['run_id']}-{role}-warmup",
    }
    conditions = {
        "stage": "native AgentX warmup", "concurrency": point["concurrency"], "random_seed": plan.get("seed"),
        "workload": point.get("settings"), "requested_elapsed_seconds": elapsed,
        "observed_warmup_elapsed_seconds": progress[0], "warmup_log_line": progress[1],
        "simultaneous_capture_roles": simultaneous,
        "overhead": "Native CPU/CUDA profiling can perturb warmup. Runtime overhead has not been isolated.",
    }
    report = {
        "status": "reserved", "role": role, "run_id": plan["run_id"], "benchmark_log": str(log),
        "source_evidence": str(evidence), "expected_tensor_parallel_ranks": arm.get("tensor_parallel"),
        "container": arm["container"], "container_started_at": arm.get("started_at"),
        "image_id": arm.get("image_id"), "gpu_devices": arm.get("gpu_devices"),
        "conditions": conditions, "api": {"method": "POST", "endpoint": endpoint, "request": payload},
        "trace_host_directory": str(destination),
    }
    with path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    try:
        check_identity(arm)
        latest, ended = warmup_progress(log)
        if ended or latest is None:
            raise RuntimeError("Warmup ceased before the native profiler request")
        destination.mkdir(parents=True, exist_ok=False)
        conditions["warmup_log_line_before_api"] = latest[1]
        report["request_ns"] = time.time_ns()
        report["request_utc"] = datetime.now(timezone.utc).isoformat()
        report["status"] = "request_dispatched"
        write_json(path, report)
        headers = {"Content-Type": "application/json"}
        if role == "prefill" and any("/run/cq-b200-hicache-key" in argument for argument in arm.get("args", [])):
            shape = arm["container"].removeprefix("dsv41-agentx-").removesuffix("-prefill")
            key = (ROOT / "runs" / f".{shape}-hicache-admin").read_text(encoding="utf-8").strip()
            headers["Authorization"] = "Bearer " + key
        request = Request(endpoint, data=json.dumps(payload).encode("utf-8"), method="POST", headers=headers)
        with urlopen(request, timeout=15) as response:
            report["api"].update(response_status=response.status,
                                 response_body=response.read(16384).decode("utf-8", errors="replace").strip())
        report["status"] = "api_acknowledged"
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        if isinstance(error, HTTPError):
            report["api"].update(response_status=error.code,
                                 response_body=error.read(16384).decode("utf-8", errors="replace").strip())
        report["status"] = "failed"
        report["error"] = str(error)
    finally:
        report["evidence_written_ns"] = time.time_ns()
        if "request_ns" in report:
            report["api_return_ns"] = report["evidence_written_ns"]
        write_json(path, report)
    return report


def summarize_captures(args):
    tool = helper("summarize-gpu-trace.py", args.helper)
    reports = []
    for directory in args.trace_directory or sorted((args.evidence / "trace").glob("*.json")):
        metadata = read_json(directory) if directory.is_file() else {}
        directory = Path(metadata["trace_host_directory"]) if metadata else directory
        ranks, failures = [], []
        for trace in sorted(directory.glob("*.trace.json.gz")):
            try:
                ranks.append(tool.summarize(trace))
            except (ValueError, KeyError, OSError, EOFError) as error:
                failures.append({"trace": str(trace), "error": str(error)})
        cutoff = None
        if metadata.get("benchmark_log") and (log := Path(metadata["benchmark_log"])).is_file():
            with log.open(encoding="utf-8", errors="replace") as source:
                cutoff = next((int(match[1]) / 1e9 for line in source if (match := FORMAL_START.search(line))), None)
        if cutoff is not None:
            for rank in ranks:
                rank["has_gpu_activity_at_or_after_formal_start"] = (
                    datetime.fromisoformat(rank["gpu_last_event_utc"]).timestamp() >= cutoff
                )
        expected = metadata.get("expected_tensor_parallel_ranks")
        record = {
            "role": metadata.get("role"), "directory": str(directory),
            "status": ("unavailable" if not ranks else
                       "partial" if failures or (expected is not None and len(ranks) < expected) else "available"),
            "request_evidence": metadata or None, "expected_ranks": expected, "ranks": ranks, "errors": failures,
        }
        if args.prefill_log and metadata.get("role", "prefill") == "prefill":
            rank0 = next((rank for rank in ranks if "-TP-0-" in rank["trace"]), None)
            if rank0 is not None:
                record["prefill_activity"] = tool.prefill_activity(args.prefill_log, rank0)
        reports.append(record)
    output = args.output or args.evidence / "gpu-trace.json"
    write_json(output, {
        "status": ("available" if reports and all(report["status"] == "available" for report in reports) else
                   "partial" if any(report["ranks"] for report in reports) else "unavailable"),
        "scope": "Per-rank unions over first-to-last recorded GPU events. Rank streams and phases can overlap.",
        "interpretation": "CPU annotations overlapping an idle gap are context. They do not establish causality.",
        "captures": reports,
    })
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("capture", help="issue one 12-step profile for each specified role on gxeng")
    capture.add_argument("evidence", type=Path)
    capture.add_argument("--role", dest="roles", action="append", choices=PORTS, required=True)
    capture.add_argument("--elapsed", type=float, default=90)
    capture.add_argument("--timeout", type=float, default=900)
    capture.add_argument("--log-root", type=Path, default=PROJECT / "logs")
    summary = commands.add_parser("summarize", help="read existing GPU profiler files without contacting the service")
    summary.add_argument("evidence", type=Path)
    summary.add_argument("--trace-directory", type=Path, action="append")
    summary.add_argument("--prefill-log", type=Path)
    summary.add_argument("--helper", type=Path)
    summary.add_argument("--output", type=Path)
    args = parser.parse_args()
    args.evidence = args.evidence.resolve()
    if not args.evidence.is_dir():
        parser.error("evidence must be an existing directory")
    if args.command == "summarize":
        summarize_captures(args)
        return 0
    if not (args.elapsed >= 0 and args.timeout > 0):
        parser.error("elapsed must be nonnegative and timeout positive")
    roles = list(dict.fromkeys(args.roles))
    plan, log, point, progress = wait_for_warmup(args.evidence, args.log_root, args.elapsed, args.timeout)
    deployment = read_json(args.evidence / "deployment.json")
    arms = deployment["arms"]
    for role in roles:
        if role not in arms or not arms[role].get("started_at"):
            parser.error(f"{role} is missing in the selected run deployment")
        if (args.evidence / "trace" / f"{role}.json").exists():
            parser.error(f"{role} already has native profiler evidence for this run")
    (args.evidence / "trace").mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=len(roles)) as pool:
        results = list(pool.map(lambda role: capture_role(role, arms[role], args.evidence, plan, log,
                                                          point, progress, args.elapsed, roles), roles))
    for report in results:
        print(f"{report['role']}: {report['status']} {report['trace_host_directory']}")
    return int(any(report["status"] != "api_acknowledged" for report in results))


if __name__ == "__main__":
    raise SystemExit(main())
