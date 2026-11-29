#!/usr/bin/env python3
"""Control the experiment's loopback Prefill HiCache and keep admin keys local."""

import argparse
import json
from pathlib import Path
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


def change(shape, action, policy="timeout"):
    key = (ROOT / "runs" / f".{shape}-hicache-admin").read_text(encoding="utf-8").strip()
    headers = {"Authorization": "Bearer " + key}
    path = "/hicache/storage-backend"
    data = None
    if action == "attach":
        method = "PUT"
        headers["Content-Type"] = "application/json"
        data = json.dumps({
            "hicache_storage_backend": "file",
            "hicache_storage_backend_extra_config_json": json.dumps(STORAGE_OVERRIDE),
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
    with urlopen(request, timeout=65) as response:
        return response.read().decode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shape", choices=("2p4d", "3p4d", "4p2d", "2p2d"))
    parser.add_argument("action", choices=("attach", "detach", "flush", "status"))
    parser.add_argument("--prefetch-policy", choices=("timeout", "wait_complete"), default="timeout")
    args = parser.parse_args()
    print(change(args.shape, args.action, args.prefetch_policy))


if __name__ == "__main__":
    main()
