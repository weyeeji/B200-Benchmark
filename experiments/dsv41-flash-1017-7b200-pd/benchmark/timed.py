#!/usr/bin/env python3
"""Run the project's timed P03 with an explicit duration and deployed PD shape."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent.parent
sys.path.insert(0, str(PROJECT))
import benchmark

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
GPU_LAYOUTS = {
    "2p4d": {"prefill": [0, 1], "decode": [3, 4], "decode-secondary": [5, 6]},
    "3p4d": {"prefill": [0, 1, 2], "decode": [3, 4, 5, 6]},
    "3p2x2d": {"prefill": [0, 1, 2], "decode": [3, 4], "decode-secondary": [5, 6]},
    "4p2d": {"prefill": [3, 4, 5, 6], "decode": [0, 1]},
    "2p2d": {"prefill": [3, 4], "decode": [5, 6]},
}
ROUTER = "http://127.0.0.1:32300"
DECODE_METRICS = "http://127.0.0.1:32302/metrics"


def deployment(shape):
    prefix = f"dsv41-agentx-{shape}"
    roles = (*GPU_LAYOUTS[shape], "router")
    names = [f"{prefix}-{role}" for role in roles]
    all_gpus = sorted(sum(GPU_LAYOUTS[shape].values(), []))
    workers = json.loads(subprocess.check_output(["docker", "inspect", *names], text=True, timeout=10))
    arms = {}
    for role, worker in zip(roles, workers, strict=True):
        if not worker["State"]["Running"]:
            raise RuntimeError(f"{role} isn't running")
        entry = {"container": worker["Name"].lstrip("/"), "image_id": worker["Image"],
                 "image": worker["Config"]["Image"], "args": worker["Args"],
                 "pid_mode": worker["HostConfig"]["PidMode"],
                 "cpu_affinity": worker["HostConfig"]["CpusetCpus"],
                 "numa_affinity": worker["HostConfig"]["CpusetMems"],
                 "started_at": worker["State"]["StartedAt"]}
        if role in GPU_LAYOUTS[shape]:
            env = dict(item.split("=", 1) for item in worker["Config"]["Env"])
            args = worker["Args"]
            spec = {
                "name": args[args.index("--speculative-algorithm") + 1],
                "draft_block": int(args[args.index("--speculative-dspark-block-size") + 1]),
                "synthetic_acceptance_length": float(env["SGLANG_SIMULATE_ACC_LEN"]),
                "simulation_mode": env["SGLANG_SIMULATE_ACC_METHOD"],
            }
            if spec != {"name": "DSPARK", "draft_block": 5, "synthetic_acceptance_length": 3.5,
                        "simulation_mode": "match-expected"}:
                raise RuntimeError(f"{role} DSpark contract mismatch: {spec}")
            parallel = int(args[args.index("--tensor-parallel-size") + 1])
            if parallel != len(GPU_LAYOUTS[shape][role]):
                raise RuntimeError(f"{role} TP{parallel} disagrees with {shape}")
            assigned = GPU_LAYOUTS[shape][role]
            nvlink = env.get("MC_INTRANODE_NVLINK") == "true"
            visible = [
                int(device.rsplit("=", 1)[1]) for request in worker["HostConfig"]["DeviceRequests"]
                for device in request["DeviceIDs"] if device.startswith("nvidia.com/gpu=")
            ]
            if set(visible) != set(all_gpus if nvlink else assigned):
                raise RuntimeError(f"{role} has unexpected CDI GPU visibility: {visible}")
            if nvlink:
                base = int(args[args.index("--base-gpu-id") + 1])
                if all_gpus[base:base + parallel] != assigned:
                    raise RuntimeError(f"{role} GPU offset assigns the wrong physical cards")
                if role.startswith("decode") and not entry["pid_mode"].startswith("container:"):
                    raise RuntimeError(f"{role} lacks the shared Prefill PID namespace for CUDA IPC")
            attention_dp = (int(args[args.index("--attn-dp-size") + 1])
                            if "--attn-dp-size" in args else 1)
            entry.update(gpu_devices=assigned, visible_cdi_gpus=visible, tensor_parallel=parallel,
                         attention_data_parallel=attention_dp, attention_tensor_parallel=parallel // attention_dp,
                         expert_parallel=int(args[args.index("--expert-parallel-size") + 1]),
                         speculation=spec, intra_node_nvlink=nvlink)
        arms[role] = entry
    if len({arms[role]["attention_tensor_parallel"] for role in GPU_LAYOUTS[shape]}) != 1:
        raise RuntimeError("this DSpark PD connector requires matching attention TP")
    cache_tag = os.environ.get("DSV41_P_CACHE_CONTROL_TAG", "l2")
    return {
        "label": f"SGLang PD {shape}, {cache_tag}, DeepSeek-V4.1-Flash-1017",
        "backend_container": names[1], "engine_version": "0.5.23",
        "engine_commit": "297e54fd105e974cdf401e5b4d20253a22c16f90",
        "gpu_devices": all_gpus,
        "routing_policy": "SGL Model Gateway PD with cache_aware policy",
        "speculative_config": arms["decode"]["speculation"],
        "max_model_len": 1048576, "arms": arms,
        "prefill_cache_control": cache_tag,
        "cache_start_state": "Running workers recorded above; native P03 primer and cache-pressure warmup",
    }


def project_deployment(state):
    """Use the scalar-only metadata schema consumed by Benchmark."""
    from run_metadata import DEPLOYMENT_FIELDS

    result = {key: value for key, value in state.items() if key in DEPLOYMENT_FIELDS}
    result["speculative_config"] = {
        "method": "dspark", "num_speculative_tokens": 5,
        "rejection_sample_method": "synthetic", "synthetic_acceptance_length": 3.5,
        "enable_adaptive_verification": False,
    }
    result["kv_cache_dtype"] = "fp8_e4m3"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "run"))
    parser.add_argument("--shape", choices=GPU_LAYOUTS, required=True)
    parser.add_argument("--duration", type=int, default=900)
    parser.add_argument("--drain", type=int, default=90)
    parser.add_argument("--concurrency", type=benchmark.positive_int, required=True)
    parser.add_argument("--seed", type=benchmark.seed_value, default=42)
    parser.add_argument("--evidence", type=Path)
    args = parser.parse_args()
    if args.duration < 900 or args.drain < 1:
        parser.error("timed P03 requires duration >= 900 and a positive drain")
    if args.action == "run" and args.evidence is None:
        parser.error("run requires --evidence")

    original = benchmark.workload

    def workload(experiment):
        settings = original(experiment)
        if experiment == "P03":
            settings.update(profile_seconds=args.duration, drain_seconds=args.drain)
        return settings

    benchmark.workload = workload
    args.experiments = ("P03",)
    args.repeats = 1
    args.concurrency = [args.concurrency]
    args.url = ROUTER
    args.model = MODEL
    args.metrics_url = DECODE_METRICS
    args.request_timeout = 600
    args.max_context_length = 1048576
    args.dataset_nonce = "dsv41-flash-1017-agentx-duration-study"
    os.environ["AIPERF_HTTP_X_SMG_ROUTING_KEY_FROM_CORRELATION_ID"] = "true"
    plan = benchmark.create_plan(args)
    if args.action == "plan":
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0

    state = deployment(args.shape)
    with urlopen(ROUTER + "/v1/models", timeout=10) as response:
        if MODEL not in {record["id"] for record in json.load(response)["data"]}:
            raise RuntimeError("the router did not report the expected model")
    args.evidence.mkdir(parents=True, exist_ok=True)
    id_path = args.evidence.resolve() / "response-ids.jsonl"
    state["observability"] = {"sse_id_log": str(id_path), "fields": "request and response IDs and SSE timestamp"}
    path = args.evidence / "deployment.json"
    benchmark.write_json(path, state)
    metadata_path = args.evidence / "benchmark-deployment.json"
    benchmark.write_json(metadata_path, project_deployment(state))
    benchmark.write_json(args.evidence / "plan.json", plan)
    original_environment = benchmark.client_environment
    with TemporaryDirectory(prefix="cq-b200-sse-") as startup:
        Path(startup, "sitecustomize.py").write_text(
            "from request_id import install_from_env\ninstall_from_env()\n", encoding="utf-8",
        )

        def environment():
            child = original_environment()
            paths = [startup, str(Path(__file__).resolve().parent)]
            if child.get("PYTHONPATH"):
                paths.append(child["PYTHONPATH"])
            child.update(PYTHONPATH=os.pathsep.join(paths), CQ_B200_SSE_ID_LOG=str(id_path))
            return child

        benchmark.client_environment = environment
        try:
            return benchmark.run_plan(plan, deployment_file=metadata_path)
        finally:
            benchmark.client_environment = original_environment


if __name__ == "__main__":
    sys.exit(main())
