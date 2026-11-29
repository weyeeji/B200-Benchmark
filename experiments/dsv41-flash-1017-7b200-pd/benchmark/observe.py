#!/usr/bin/env python3
"""Sample same-host P/D/router/DCGM metrics around a benchmark subprocess."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
from urllib.request import urlopen


ENDPOINTS = {
    "prefill": "http://127.0.0.1:32301/metrics",
    "decode": "http://127.0.0.1:32302/metrics",
    "router": "http://127.0.0.1:32304/metrics",
    "dcgm": "http://172.17.0.1:9400/metrics",
}
FIELDS = (
    "kv_transfer", "request_queue", "queue_reqs", "num_requests_", "token_usage",
    "cache_hit", "prefill_effective", "prefill_kv_computed", "prefill_cached",
    "tokens_cached", "cache_usage", "transfer_failed", "transfer_time", "running_reqs",
    "running_requests", "queue_time", "request_success", "spec_", "generation_tokens",
    "inter_token_latency", "request_prefill_time", "request_decode_time", "preemptions",
    "cuda_graph", "iteration_tokens", "scheduler_idle_seconds", "scheduler_stage_seconds",
    "forward_execution_seconds", "hicache", "host_cache", "load_cache", "cached_tokens", "prompt_tokens_total",
    "backuped_tokens", "prefetched_tokens", "storage_prefetch", "storage_backend", "prefill_effective_tokens",
    "DCGM_FI_DEV_GPU_UTIL", "DCGM_FI_PROF_", "DCGM_FI_DEV_FB_USED", "DCGM_FI_DEV_POWER_USAGE",
    "DCGM_FI_DEV_NVLINK", "DCGM_FI_DEV_PCIE",
)


def sample(name, url):
    started = time.time_ns()
    try:
        with urlopen(url, timeout=2) as response:
            lines = response.read().decode().splitlines()
        value = {"samples": [line for line in lines if not line.startswith("#")
                             and any(field in line.split("{", 1)[0] for field in FIELDS)]}
    except OSError as error:
        value = {"error": str(error)}
    return {"role": name, "start_ns": started, "end_ns": time.time_ns(), **value}


def gpu_sample():
    started = time.time_ns()
    try:
        command = [
            "nvidia-smi", "--query-gpu=index,uuid,utilization.gpu,utilization.memory,"
            "memory.used,power.draw,clocks.sm,temperature.gpu", "--format=csv,noheader,nounits",
        ]
        value = {"csv": subprocess.check_output(command, text=True, timeout=2).splitlines()}
    except (subprocess.SubprocessError, OSError) as error:
        value = {"error": str(error)}
    return {"role": "nvidia-smi", "start_ns": started, "end_ns": time.time_ns(), **value}


def read_block_stats(device):
    fields = Path("/sys/class/block", device, "stat").read_text().split()
    return {"reads_completed": int(fields[0]), "read_bytes": int(fields[2]) * 512,
            "writes_completed": int(fields[4]), "written_bytes": int(fields[6]) * 512}


def block_sample(devices):
    started = time.time_ns()
    values, errors = {}, {}
    for device in devices:
        try:
            values[device] = read_block_stats(device)
        except (OSError, IndexError, ValueError) as error:
            errors[device] = str(error)
    return {"role": "block-io", "start_ns": started, "end_ns": time.time_ns(),
            "block_devices": values, "device_errors": errors}


def observe(destination, endpoints, interval, dcgm_interval, block_devices, stop):
    with gzip.open(destination / "samples.jsonl.gz", "wt") as output, ThreadPoolExecutor(len(endpoints) + 1) as pool:
        dcgm_next = 0
        while not stop.is_set():
            tick = time.monotonic()
            futures = [pool.submit(gpu_sample)]
            for name, url in endpoints.items():
                if name != "dcgm" or tick >= dcgm_next:
                    futures.append(pool.submit(sample, name, url))
                    if name == "dcgm":
                        dcgm_next = tick + dcgm_interval
            for future in futures:
                output.write(json.dumps(future.result(), separators=(",", ":")) + "\n")
            if block_devices:
                output.write(json.dumps(block_sample(block_devices), separators=(",", ":")) + "\n")
            output.flush()
            stop.wait(max(0, interval - (time.monotonic() - tick)))


def capture_request_lines(process, target):
    count = 0
    with process.stdout as stream, gzip.open(target, "wt", compresslevel=2, encoding="utf-8") as output:
        for line in stream:
            if "ReqTimeStats(" in line:
                output.write(line)
                count += 1
                if count % 128 == 0:
                    output.flush()
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--interval", type=float, default=1)
    parser.add_argument("--dcgm-interval", type=float, default=5)
    parser.add_argument("--decode-secondary", action="store_true")
    parser.add_argument("--worker-log-prefix", help="follow Prefill and Decode request-stage logs for a long run")
    parser.add_argument("--block-device", action="append", default=[], help="sample a /sys/class/block device")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.interval <= 0 or args.dcgm_interval <= 0 or len(args.command) < 2 or args.command[0] != "--":
        parser.error("provide positive sample intervals and a command after --")
    if any(Path(device).name != device or device in {".", ".."} for device in args.block_device):
        parser.error("--block-device expects a block device name")
    args.evidence.mkdir(parents=True, exist_ok=True)
    if (args.evidence / "samples.jsonl.gz").exists():
        parser.error("evidence directory already contains samples")
    stop = threading.Event()
    endpoints = dict(ENDPOINTS)
    if args.decode_secondary:
        endpoints["decode-secondary"] = "http://127.0.0.1:32305/metrics"
    collector = threading.Thread(target=observe, args=(args.evidence, endpoints, args.interval, args.dcgm_interval,
                                                       args.block_device, stop))
    started = time.time_ns()
    followers, worker_logs = {}, {}
    with ThreadPoolExecutor(3) as pool:
        if args.worker_log_prefix:
            archive = args.evidence / "server-logs"
            archive.mkdir()
            since = datetime.fromtimestamp(started / 1e9, timezone.utc).isoformat()
        collector.start()
        try:
            if args.worker_log_prefix:
                for role in ("prefill", "decode", "decode-secondary"):
                    if role not in endpoints:
                        continue
                    name = f"{args.worker_log_prefix}-{role}"
                    path = archive / f"{role}.docker.log.gz"
                    process = subprocess.Popen(["docker", "logs", "--timestamps", "--since", since, "--follow", name],
                                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                               encoding="utf-8", errors="replace")
                    followers[role] = (process, pool.submit(capture_request_lines, process, path))
            with (args.evidence / "benchmark.log").open("w") as output:
                child = subprocess.run(args.command[1:], stdout=output, stderr=subprocess.STDOUT,
                                       stdin=subprocess.DEVNULL, check=False)
        finally:
            stop.set()
            collector.join()
            for role, (process, result) in followers.items():
                exited_early = process.poll() is not None
                if not exited_early:
                    process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                worker_logs[role] = {"rows": result.result(), "follower_exited_early": exited_early}
    status = {"start_ns": started, "end_ns": time.time_ns(), "exit_code": child.returncode,
              "command": args.command[1:], "sample_interval_seconds": args.interval,
              "dcgm_interval_seconds": args.dcgm_interval, "endpoints": endpoints, "worker_logs": worker_logs,
              "block_devices": args.block_device}
    status_path = args.evidence / "observer-status.json"
    status_path.write_text(json.dumps(status, indent=2) + "\n")
    print(status_path, flush=True)
    return child.returncode


if __name__ == "__main__":
    sys.exit(main())
