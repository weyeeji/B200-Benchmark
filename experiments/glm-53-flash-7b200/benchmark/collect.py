#!/usr/bin/env python3
"""Wrap a GLM workload with same-clock metrics, GPU samples, and engine logs."""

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


EXPERIMENT = Path(__file__).resolve().parents[1]
REFERENCE = EXPERIMENT.parent / "dsv41-flash-1017-7b200-pd" / "benchmark"
sys.path.insert(0, str(REFERENCE))
import observe as project_observer


project_observer.FIELDS += (
    "scheduler_batch", "running_batch", "num_preemptions", "gpu_cache_usage", "request_inference",
    "request_success_total", "request_time_to_first_token", "ssm", "mamba", "nixl", "offload",
)


def save_log(process, target):
    with process.stdout as stream, gzip.open(target, "wt", compresslevel=2, encoding="utf-8") as output:
        for line in stream:
            output.write(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", choices=("pp7", "tp4", "tp4-mtp", "pd6-l1", "pd6-l3", "pd6-p4d2", "pd7-l1"), required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if len(args.command) < 2 or args.command[0] != "--":
        parser.error("a command must follow --")
    destination = args.evidence.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    if (destination / "samples.jsonl.gz").exists():
        parser.error("evidence directory already contains samples")
    separated = args.shape.startswith("pd")
    ports = {"prefill": 32501, "decode": 32502, "router": 32504} if separated else {"engine": 32500}
    endpoints = {role: f"http://127.0.0.1:{port}/metrics" for role, port in ports.items()}
    endpoints["dcgm"] = "http://172.17.0.1:9400/metrics"
    block_devices = ("dm-1", "nvme1n1", "nvme2n1", "nvme3n1", "nvme4n1") if args.shape == "pd6-l3" else ()
    stop = threading.Event()
    collector = threading.Thread(target=project_observer.observe,
                                 args=(destination, endpoints, 1, 5, block_devices, stop))
    started_ns = time.time_ns()
    since = datetime.fromtimestamp(started_ns / 1e9, timezone.utc).isoformat()
    prefix = f"cq-glm53-{args.shape}"
    command = args.command[1:]
    followers = []
    with ThreadPoolExecutor(len(ports)) as pool:
        collector.start()
        try:
            for role in ports:
                name = f"{prefix}-{role}"
                process = subprocess.Popen(["docker", "logs", "--timestamps", "--since", since, "--follow", name],
                                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                           text=True, encoding="utf-8", errors="replace")
                followers.append((process, pool.submit(save_log, process, destination / f"{role}.log.gz")))
            with (destination / "benchmark.log").open("w", encoding="utf-8") as output:
                result = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=output,
                                        stderr=subprocess.STDOUT, check=False)
        finally:
            stop.set()
            collector.join()
            for process, saved in followers:
                if process.poll() is None:
                    process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                saved.result()
    status = {"shape": args.shape, "start_ns": started_ns, "end_ns": time.time_ns(),
              "exit_code": result.returncode, "command": command, "endpoints": endpoints}
    status_path = destination / "observer-status.json"
    status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    print(status_path, flush=True)
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
