#!/usr/bin/env python3
"""Wait for both workers and check real streaming/transfer at the new ports."""

import argparse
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
    original.ROLE_URLS = workers
    sys.argv = [sys.argv[0], "--long-lines", str(args.long_lines), "--repeat-long"]
    before = original.metrics()
    captured = StringIO()
    with redirect_stdout(captured):
        original.main()
    smoke = json.loads(captured.getvalue())
    decode = {role for role in workers if role.startswith("decode")}
    # Backend readiness can precede the gateway's activation of a worker.
    # Continue issuing bounded short probes until each replica is observed.
    probes = []
    for attempt in range(12):
        after = original.metrics()
        generated = {role: after[role]["sglang:generation_tokens_total"]
                     - before[role]["sglang:generation_tokens_total"] for role in decode}
        if all(tokens > 0 for tokens in generated.values()):
            smoke.update(decode_replica_generated_tokens=generated, registration_probes=probes)
            print(json.dumps(smoke, indent=2))
            return
        time.sleep(3)
        response = original.stream(f"registration-{attempt}", f"{attempt * 7951} plus seven equals what?", 8)
        probes.append({"usage": response["usage"], "ttft_seconds": response["ttft_seconds"]})
    raise RuntimeError(f"gateway did not route probes to every Decode replica: {generated}")


if __name__ == "__main__":
    main()
