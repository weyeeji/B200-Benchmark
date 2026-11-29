#!/usr/bin/env python3
"""Control the experiment's loopback Prefill HiCache and keep admin keys local."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
PREFILL = "http://127.0.0.1:32301"
STORAGE_OVERRIDE = {
    "file_storage_path": "/hicache-l3",
    "max_size": "16Gi",
    "min_free_space": "64Gi",
    "prefetch_threshold": 256,
    "prefetch_timeout_base": 0.5,
    "prefetch_timeout_per_ki_token": 0.02,
}


def change(shape, action, policy="timeout", expected_backend=None, store_subdir=None):
    key = (ROOT / "runs" / f".{shape}-hicache-admin").read_text(encoding="utf-8").strip()
    headers = {"Authorization": "Bearer " + key}
    path = "/hicache/storage-backend"
    data = None
    if action == "attach":
        method = "PUT"
        headers["Content-Type"] = "application/json"
        storage = dict(STORAGE_OVERRIDE)
        if store_subdir is not None:
            if not re.fullmatch(r"proof-[0-9A-Za-z]{1,40}", store_subdir):
                raise ValueError("expected a dedicated proof directory name")
            storage["file_storage_path"] += "/" + store_subdir
        data = json.dumps({
            "hicache_storage_backend": "file",
            "hicache_storage_backend_extra_config_json": json.dumps(storage),
            "hicache_storage_prefetch_policy": policy,
            "hicache_write_policy": "write_through",
        }).encode()
    elif action == "detach":
        method = "DELETE"
    elif action == "flush":
        method, path = "POST", "/flush_cache?timeout=30"
    elif action == "status":
        method = "GET"
    else:
        raise ValueError(f"unknown operation {action}")

    request = Request(PREFILL + path, data=data, headers=headers, method=method)
    started = datetime.now(timezone.utc).isoformat()
    with urlopen(request, timeout=65) as response:
        result = response.read().decode()
    if action == "status" and expected_backend is not None:
        status = json.loads(result)
        backend = status["hicache_storage_backend"] or "off"
        if backend != expected_backend or status["hicache_write_policy"] != "write_through":
            raise RuntimeError(f"expected {expected_backend} with write_through, observed {status}")
        if backend == "file" and status["hicache_storage_prefetch_policy"] != policy:
            raise RuntimeError(f"expected {policy} on the file backend, observed {status}")
    if action in ("attach", "flush") and shape in ("3p4d", "3p2x2d", "4p2d"):
        # Check every leader, including flush where the pinned frontend reports
        # the first DP reply rather than the merged result.
        engine = f"dsv41-agentx-{shape}-prefill"
        logs = subprocess.check_output(
            ["docker", "logs", "--since", started, engine], stderr=subprocess.STDOUT,
            text=True, timeout=12,
        )
        confirmation = ("Cache flushed successfully" if action == "flush"
                        else "Attached HiCache storage backend: file")
        ranks = {int(match[1]) for line in logs.splitlines() if confirmation in line
                 and (match := re.search(r"\bDP(\d+)\b", line))}
        expected = set(range(4 if shape == "4p2d" else 3))
        if ranks != expected:
            raise RuntimeError(f"{action} confirmation is missing for Prefill DP ranks {sorted(expected - ranks)}")
        return json.dumps({"response": result, "verified_prefill_dp_ranks": sorted(ranks)})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shape", choices=("2p4d", "3p4d", "3p2x2d", "4p2d", "2p2d"))
    parser.add_argument("action", choices=("attach", "detach", "flush", "status"))
    parser.add_argument("--prefetch-policy", choices=("timeout", "wait_complete"), default="timeout")
    parser.add_argument("--expect-backend", choices=("off", "file"))
    parser.add_argument("--store-subdir", help="attach a new proof directory below the experiment's bind mount")
    args = parser.parse_args()
    if args.store_subdir and args.action != "attach":
        parser.error("--store-subdir applies only while attaching File L3")
    print(change(args.shape, args.action, args.prefetch_policy, args.expect_backend, args.store_subdir))


if __name__ == "__main__":
    main()
