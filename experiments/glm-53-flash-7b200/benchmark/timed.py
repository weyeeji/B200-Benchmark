#!/usr/bin/env python3
"""Run AgentX with the project's P03 validity checks and native GLM tokenizer."""

import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen


EXPERIMENT = Path(__file__).resolve().parents[1]
PROJECT = EXPERIMENT.parents[1]
REFERENCE = EXPERIMENT.parent / "dsv41-flash-1017-7b200-pd" / "benchmark"
TOKENIZER = Path("/mnt/data/models/GLM-5.3-Flash-modelscope")
sys.path.insert(0, str(PROJECT))
import benchmark as project_benchmark


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "run"))
    parser.add_argument("--shape", choices=("pp7", "tp4", "tp4-mtp", "pd6-l1", "pd6-l3", "pd6-p4d2", "pd7-l1"), required=True)
    parser.add_argument("--concurrency", type=project_benchmark.positive_int, required=True)
    parser.add_argument("--duration", type=project_benchmark.positive_int, default=900)
    parser.add_argument("--drain", type=project_benchmark.positive_int, default=90)
    parser.add_argument("--warmup-per-lane", type=project_benchmark.positive_int, default=10)
    parser.add_argument("--url", type=project_benchmark.http_url, default="http://127.0.0.1:32500")
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    args.evidence = args.evidence.resolve()
    args.evidence.mkdir(parents=True, exist_ok=True)

    original_workload = project_benchmark.workload

    def scenario(experiment):
        settings = original_workload(experiment)
        settings.update(profile_seconds=args.duration, drain_seconds=args.drain,
                        warmup_requests_per_lane=args.warmup_per_lane)
        return settings

    project_benchmark.TOKENIZER = TOKENIZER
    project_benchmark.workload = scenario
    args.experiments = ("P03",)
    args.repeats = 1
    args.concurrency = [args.concurrency]
    args.model = "GLM-5.3-Flash"
    args.metrics_url = None
    args.request_timeout = 600
    args.seed = 42
    args.max_context_length = 1048576
    args.dataset_nonce = "glm53-flash-native-agentx-seed42"
    plan = project_benchmark.create_plan(args)
    plan["protocol"] = "P03-15m" if (args.duration, args.drain, args.warmup_per_lane) == (900, 90, 10) else "diagnostic"
    plan["speculative"] = "real GLM MTP" if args.shape == "tp4-mtp" else "disabled"
    project_benchmark.write_json(args.evidence / "plan.json", plan)
    if args.action == "plan":
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0

    with urlopen(args.url + "/v1/models", timeout=10) as response:
        if args.model not in {item["id"] for item in json.load(response)["data"]}:
            raise RuntimeError(f"unexpected served model at {args.url}")
    original_environment = project_benchmark.client_environment
    with TemporaryDirectory(prefix="cq-glm-sse-") as startup:
        Path(startup, "sitecustomize.py").write_text(
            "from request_id import install_from_env\ninstall_from_env()\n", encoding="utf-8"
        )

        def environment():
            env = original_environment()
            paths = [startup, str(REFERENCE)]
            if env.get("PYTHONPATH"):
                paths.append(env["PYTHONPATH"])
            env.update(PYTHONPATH=os.pathsep.join(paths),
                       CQ_B200_SSE_ID_LOG=str(args.evidence / "response-ids.jsonl"),
                       CQ_B200_SSE_ENDPOINT=args.url + "/v1/chat/completions",
                       CQ_B200_SSE_RAW_RESPONSE_ID="1")
            return env

        project_benchmark.client_environment = environment
        return project_benchmark.run_plan(plan)


if __name__ == "__main__":
    sys.exit(main())
