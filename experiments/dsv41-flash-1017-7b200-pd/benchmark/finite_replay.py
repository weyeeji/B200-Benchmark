#!/usr/bin/env python3
"""Run one finite AgentX pass, and verify it against the native loader manifest."""

import argparse
from collections import Counter, defaultdict
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


PINNED_REVISION = "23f152f6f0f9399a85901b89a6458def0ef16729"
PINNED_SHA256 = "29b6a19e751ff5230771519aab755f80a0f43a4ba9cf96b72d3a6a437ec99276"
AIPERF_VERSION = "0.14.0"


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def audit(path):
    plan = read_json(path / "expected.json")
    exit_path = path / "aiperf-exit.json"
    exit_code = read_json(exit_path)["exit_code"] if exit_path.is_file() else None
    expected = {(turn[1], turn[2]): turn for turn in plan["expected_requests"]}
    seen = Counter()
    succeeded = set()
    failures = []
    unexpected = []
    instances = defaultdict(set)
    formal_path = path / "formal" / "profile_export.jsonl"
    if formal_path.is_file():
        with formal_path.open(encoding="utf-8") as records:
            for line in records:
                row = json.loads(line)
                metadata = row["metadata"]
                identity = metadata.get("conversation_id"), metadata.get("turn_index")
                turn = expected.get(identity)
                if turn is None or metadata.get("phase_kind") != "profiling":
                    unexpected.append(list(identity))
                    continue
                root, _, _, source_kind, source_outer, source_inner = turn
                source = (metadata.get("source_kind"), metadata.get("source_outer_idx"),
                          metadata.get("source_inner_idx"))
                if source != (source_kind, source_outer, source_inner) or metadata.get("source_trace_id") not in (root, None):
                    unexpected.append(list(identity))
                    continue
                seen[identity] += 1
                instances[root].add(metadata.get("root_correlation_id") or metadata.get("x_correlation_id"))
                if (row.get("error") or metadata.get("was_cancelled") or metadata.get("context_overflow_skip")
                        or metadata.get("request_start_ns") is None or metadata.get("request_end_ns") is None):
                    failures.append({"request": turn, "cancelled": bool(metadata.get("was_cancelled")),
                                     "context_overflow_skip": bool(metadata.get("context_overflow_skip")),
                                     "error_type": (row.get("error") or {}).get("type")})
                else:
                    succeeded.add(identity)
    missing = [turn for key, turn in expected.items() if not seen[key]]
    duplicates = [expected[key] for key, count in seen.items() if count > 1]
    incomplete = {turn[0] for key, turn in expected.items() if key not in succeeded or seen[key] != 1}
    incomplete.update(root for root, correlations in instances.items()
                      if len(correlations) != 1 or None in correlations)
    incomplete.update(item["request"][0] for item in failures)
    return {
        "status": "pass" if exit_code == 0 and not (incomplete or unexpected) else "incomplete",
        "aiperf_exit_code": exit_code,
        "dataset": plan["dataset"],
        "corpus_roots": plan["corpus_roots"],
        "selected_roots": plan["selected_roots"],
        "complete_roots": [root for root in plan["selected_roots"] if root not in incomplete],
        "incomplete_roots": sorted(incomplete),
        "expected_requests": len(expected),
        "distinct_observed_requests": len(seen),
        "distinct_successful_requests": len(succeeded),
        "failed_requests": failures,
        "missing_requests": missing,
        "duplicate_requests": duplicates,
        "unexpected_records": unexpected,
    }


def audit_batches(paths):
    reports = [audit(path) for path in paths]
    baseline = reports[0]
    if any((report["dataset"], report["corpus_roots"]) != (baseline["dataset"], baseline["corpus_roots"])
           for report in reports):
        raise ValueError("All batches must share an identical dataset and root roster")
    counts = Counter(root for report in reports for root in report["selected_roots"])
    complete = {root for report in reports for root in report["complete_roots"]}
    duplicates = sorted(root for root, count in counts.items() if count > 1)
    missing = [root for root in baseline["corpus_roots"] if root not in complete]
    pass_audits = all(report["status"] == "pass" for report in reports)
    return {
        "status": "pass" if pass_audits and not (duplicates or missing) else "incomplete",
        "dataset": baseline["dataset"],
        "corpus_root_count": len(baseline["corpus_roots"]),
        "complete_root_count": len(complete),
        "duplicated_selection": duplicates,
        "missing_or_incomplete_roots": missing,
        "batches": dict(zip(map(str, paths), reports, strict=True)),
    }


def dataset_config(args):
    if args.fixture is not None:
        import hashlib

        with args.fixture.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        return {"type": "file", "path": str(args.fixture.resolve()), "format": "dag_jsonl"}, {
            "fixture_sha256": digest,
        }, None
    manifest = read_json(args.benchmark_root / "datasets" / "agentx.json")
    if (manifest["revision"], manifest["trace_sha256"], manifest["trace_count"]) != (PINNED_REVISION, PINNED_SHA256, 393):
        raise ValueError("Local AgentX corpus manifest does not match the pinned 393-root revision")
    cache = args.benchmark_root / manifest["offline_cache"]
    if not cache.is_dir():
        raise FileNotFoundError(cache)
    candidates = {path.resolve() for path in cache.parents[2].glob("*/*/*") if path.is_dir()}
    if candidates != {cache.resolve()}:
        raise ValueError("The AgentX offline cache must contain only the pinned revision")
    return {"type": "public", "dataset": manifest["public_alias"]}, manifest, manifest["trace_count"]


def run(args):
    if version("aiperf") != AIPERF_VERSION:
        raise RuntimeError(f"Finite replay requires AIPerf {AIPERF_VERSION}")
    corpus_config, dataset, root_count = dataset_config(args)
    roots = None
    if args.roots_file:
        roots = args.roots_file.read_text(encoding="utf-8").split()
        if not roots or len(set(roots)) != len(roots):
            raise ValueError("Root file must contain a nonempty list of distinct IDs")
    args.output.mkdir(parents=True, exist_ok=False)
    output = args.output.resolve()
    config = output / "aiperf.yaml"
    phase = {"name": "finite", "kind": "profiling", "type": "concurrency",
             "timing_mode": "agentic_replay", "sessions": "all", "concurrency": args.concurrency}
    if args.trace_idle_seconds is not None:
        phase["trace_idle_gap_cap_seconds"] = args.trace_idle_seconds
    if args.system_idle_seconds is not None:
        phase["system_idle_gap_cap_seconds"] = args.system_idle_seconds
    # JSON is valid YAML. The AIPerf run adapter replaces the stop count with
    # actual tree-drain completion and suppresses its snapshot warmup phase.
    write_json(config, {"schemaVersion": "2.0", "benchmark": {
        "dataset": corpus_config, "phases": [phase],
    }})
    settings_path = output / "adapter.json"
    plan_only_marker = output / "plan-only-confirmed.txt"
    write_json(settings_path, {"dataset": dataset, "expected_root_count": root_count,
                               "roots": roots, "plan_only": args.plan_only,
                               "plan_only_marker": str(plan_only_marker),
                               "plan_file": str(output / "expected.json")})
    hf_home = args.benchmark_root.resolve() / "datasets" / "huggingface"
    tokenizer = args.tokenizer or str(args.benchmark_root.resolve() / "tokenizer")
    command = [sys.executable, "-m", "aiperf", "profile", "--config", str(config),
               "--url", args.url if not args.plan_only else "http://127.0.0.1:1",
               "--model", args.model, "--tokenizer", tokenizer,
               "--endpoint-type", "chat", "--streaming", "--use-server-token-count",
               "--random-seed", str(args.seed), "--dataset-sampling-strategy", "sequential",
               "--cache-bust", "first_turn_prefix", "--extra-inputs", "ignore_eos:true",
               "--artifact-dir", str(output / "formal"), "--export-level", "records",
               "--ui", "none", "--no-gpu-telemetry", "--no-auto-plot", "--slice-duration", "1",
               "--request-timeout-seconds", str(args.request_timeout)]
    if args.metrics_url and not args.plan_only:
        command += ["--server-metrics", *args.metrics_url]
    else:
        command.append("--no-server-metrics")
    write_json(output / "invocation.json", {"argv": command, "aiperf_version": AIPERF_VERSION})
    with TemporaryDirectory(prefix="agentx-finite-") as bootstrap:
        bootstrap_path = Path(bootstrap)
        (bootstrap_path / "sitecustomize.py").write_text(
            "import json, os, traceback\n"
            "try:\n"
            "    from finite_replay_hooks import install\n"
            "    with open(os.environ['CQ_B200_FINITE_SETTINGS'], encoding='utf-8') as settings:\n"
            "        install(json.load(settings))\n"
            "    if os.environ.get('CQ_B200_SSE_ID_LOG'):\n"
            "        from request_id import install_from_env\n"
            "        install_from_env()\n"
            "except BaseException:\n"
            "    traceback.print_exc()\n"
            "    os._exit(78)\n",
            encoding="utf-8",
        )
        environment = os.environ | {
            "CQ_B200_FINITE_SETTINGS": str(settings_path),
            "PYTHONPATH": os.pathsep.join((bootstrap, str(Path(__file__).resolve().parent))),
            "HF_HOME": str(hf_home), "HF_DATASETS_CACHE": str(hf_home / "datasets"),
            "HF_DATASETS_OFFLINE": "1", "HF_HUB_OFFLINE": "1",
            "AIPERF_DATASET_CONFIGURATION_TIMEOUT": "1800", "AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT": "1800",
            "AIPERF_HTTP_TCP_USER_TIMEOUT": "900000",
        }
        with (output / "aiperf.log").open("wb") as log:
            result = subprocess.run(command, env=environment, stdout=log, stderr=subprocess.STDOUT, check=False)
    write_json(output / "aiperf-exit.json", {"exit_code": result.returncode})

    if not (output / "expected.json").is_file():
        print(f"AIPerf did not publish a request manifest. Inspect {output / 'aiperf.log'}", file=sys.stderr)
        return result.returncode or 1
    if args.plan_only:
        if not plan_only_marker.is_file():
            print(f"AIPerf did not reach the no-dispatch phase. Inspect {output / 'aiperf.log'}", file=sys.stderr)
            return result.returncode or 1
        plan = read_json(output / "expected.json")
        print(f"Planned {len(plan['selected_roots'])} roots and {len(plan['expected_requests'])} requests. "
              f"{output / 'expected.json'}")
        # AIPerf reports a native export error for the intentionally empty
        # profile. The adapter's no-dispatch marker is the plan completion signal.
        return 0
    report = audit(output)
    write_json(output / "coverage.json", report)
    print(f"{report['status']}: {len(report['complete_roots'])}/{len(report['selected_roots'])} roots, "
          f"{report['distinct_successful_requests']}/{report['expected_requests']} requests. {output / 'coverage.json'}")
    return result.returncode or (0 if report["status"] == "pass" else 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run", help="run the full pinned corpus or explicit distinct root IDs")
    run_parser.add_argument("--benchmark-root", type=Path, default=Path.home() / "Benchmark")
    run_parser.add_argument("--output", type=Path, required=True)
    run_parser.add_argument("--url")
    run_parser.add_argument("--model", required=True)
    run_parser.add_argument("--tokenizer")
    run_parser.add_argument("--concurrency", type=positive_int, required=True)
    run_parser.add_argument("--seed", type=int, default=42)
    run_parser.add_argument("--request-timeout", type=positive_int, default=900)
    run_parser.add_argument("--trace-idle-seconds", type=positive_int)
    run_parser.add_argument("--system-idle-seconds", type=positive_int)
    run_parser.add_argument("--roots-file", type=Path)
    run_parser.add_argument("--plan-only", action="store_true", help="load and write manifest without sending requests")
    run_parser.add_argument("--fixture", type=Path, help=argparse.SUPPRESS)
    run_parser.add_argument("--metrics-url", action="append")
    audit_parser = subparsers.add_parser("audit", help="check coverage across one full run or disjoint batches")
    audit_parser.add_argument("batches", nargs="+", type=Path)
    audit_parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "run":
        if not args.plan_only and not args.url:
            parser.error("--url is required for a replay")
        return run(args)
    report = audit_batches(args.batches)
    write_json(args.output, report)
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
