#!/usr/bin/env python3
"""Wait for both workers and check real streaming/transfer at the new ports."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import importlib.util
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import urlopen


OLD_SMOKE = (Path(__file__).resolve().parents[2] /
             "dsv41-flash-1017-4b200-pd/sglang/smoke.py")
ROUTER = "http://127.0.0.1:32300"
WORKERS = {"prefill": "http://127.0.0.1:32301", "decode": "http://127.0.0.1:32302"}


def healthy(url):
    try:
        with urlopen(url + "/health", timeout=3):
            return True
    except OSError:
        return False


def wait_ready(shape, workers, timeout):
    prefix = f"dsv41-agentx-{shape}"
    containers = [f"{prefix}-{role}" for role in (*workers, "router")]
    expected = {"3p4d": (3, 4), "3p2x2d": (3, 4), "4p2d": (4, 2)}.get(shape, (1, len(workers) - 1))
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        states = subprocess.check_output(
            ["docker", "inspect", "-f", "{{.State.Running}}", *containers], text=True, timeout=10,
        ).splitlines()
        if states != ["true"] * len(containers):
            raise RuntimeError(f"startup containers aren't all running: {dict(zip(containers, states))}")
        if all(healthy(url) for url in (*workers.values(), ROUTER)):
            try:
                with urlopen(ROUTER + "/workers", timeout=3) as response:
                    stats = json.load(response)["stats"]
                with urlopen(ROUTER + "/v1/models", timeout=3) as response:
                    found = b"deepseek-ai/DeepSeek-V4.1-Flash-1017" in response.read()
                if found and (stats["prefill_count"], stats["decode_count"]) == expected:
                    return
            except OSError:
                pass
        time.sleep(5)
    raise TimeoutError(f"PD service did not become available within {timeout} seconds")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shape", choices=("2p4d", "4p2d", "2p2d", "3p4d", "3p2x2d"))
    parser.add_argument("--timeout", type=int, default=2400)
    parser.add_argument("--long-lines", type=int, default=2600)
    args = parser.parse_args()
    workers = dict(WORKERS)
    if args.shape in ("2p4d", "3p2x2d"):
        workers["decode-secondary"] = "http://127.0.0.1:32305"
    wait_ready(args.shape, workers, args.timeout)
    spec = importlib.util.spec_from_file_location("prior_pd_smoke", OLD_SMOKE)
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    original.ROUTER = ROUTER
    original.ROLE_URLS = WORKERS
    read_metrics = original.metrics

    def raw_metrics():
        requested_roles = original.ROLE_URLS
        original.ROLE_URLS = workers
        try:
            return read_metrics()
        finally:
            original.ROLE_URLS = requested_roles

    decode = [role for role in workers if role.startswith("decode")]

    def combined_metrics():
        samples = raw_metrics()
        return {"prefill": samples["prefill"], "decode": {
            metric: sum(samples[role][metric] for role in decode) for metric in original.METRICS
        }}

    original.metrics = combined_metrics
    sys.argv = [sys.argv[0], "--long-lines", str(args.long_lines), "--repeat-long"]
    before = raw_metrics()
    captured = StringIO()
    with redirect_stdout(captured):
        original.main()
    smoke = json.loads(captured.getvalue())
    probes = []
    for attempt in range(4):
        after = raw_metrics()
        deltas = {role: {name: after[role][name] - before[role][name] for name in original.METRICS}
                  for role in workers}
        generated = {role: deltas[role]["sglang:generation_tokens_total"] for role in decode}
        verified = {role: deltas[role]["sglang:spec_verify_calls_total"] for role in decode}
        if all(generated[role] > 0 and verified[role] > 0 for role in decode):
            smoke.update(metrics_delta=deltas, decode_replica_generated_tokens=generated,
                         decode_replica_verified_steps=verified, registration_probes=probes)
            print(json.dumps(smoke, indent=2))
            return
        if attempt == 3:
            break
        # Parallel distinct prefixes let the cache-aware gateway exercise both endpoints.
        with ThreadPoolExecutor(6) as pool:
            jobs = [pool.submit(original.stream, f"registration-{probe}",
                                f"{probe * 7951} plus seven equals what?", 8)
                    for probe in range(6 * attempt, 6 * attempt + 6)]
            for job in jobs:
                response = job.result()
                probes.append({"usage": response["usage"], "ttft_seconds": response["ttft_seconds"]})
    raise RuntimeError(f"gateway did not observe Decode generation and DSpark at every endpoint: {generated}, {verified}")


if __name__ == "__main__":
    main()
