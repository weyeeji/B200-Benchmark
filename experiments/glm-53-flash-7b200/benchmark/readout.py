#!/usr/bin/env python3
"""Make a compact evidence index without copying raw prompts, streams, or GPU logs."""

import argparse
import csv
from datetime import datetime
import gzip
import json
from pathlib import Path
import re
import statistics


DECODE_BATCH = re.compile(r"\b(?:PP|TP)(?P<rank>\d+)\] Decode batch, #running-req: (?P<active>\d+).*?cuda graph: (?P<graph>True|False).*?#queue-req: (?P<queue>\d+)")
REQUEST = re.compile(r"\b(?:PP|TP)(?P<rank>\d+)\] ReqTimeStats\(rid=(?P<rid>[^,]+),.*?queue_duration=(?P<queue>[\d.]+)ms, forward_duration=(?P<forward>[\d.]+)ms")
MTP_BATCH = re.compile(r"\bTP0\] Decode batch.*?\baccept len: (?P<length>[\d.]+), accept rate: (?P<rate>[\d.]+)")


def read_jsonl(path):
    with path.open(encoding="utf-8") as source:
        for line in source:
            yield json.loads(line)


def fixed_points(evidence):
    rows = []
    for report in sorted(evidence.glob("fixed/P*/C*/formal-summary.json")):
        summary = json.loads(report.read_text(encoding="utf-8"))
        requests = list(read_jsonl(report.with_name("formal.jsonl")))
        summary["start_ns"] = min(item["start_unix_ns"] for item in requests)
        summary["end_ns"] = max(item["end_unix_ns"] for item in requests)
        summary["request_ids"] = len({item["stream_id"] for item in requests if item["stream_id"]})
        summary["errors"] = sorted({item["error"] for item in requests if item["error"]})[:4]
        summary["_request_ids"] = {item["request_id"] for item in requests}
        rows.append(summary)
    return rows


def timed_points(evidence, project):
    plan_path = evidence / "plan.json"
    if not plan_path.is_file():
        return []
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    summary = project / "results" / plan["run_id"] / "summary.csv"
    if not summary.is_file():
        return []
    with summary.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    for row in rows:
        row["start_ns"] = int(row.get("profile_start_ns") or 0)
        row["end_ns"] = int(row.get("send_end_ns") or 0)
        row["protocol"] = plan.get("protocol")
        row["speculative"] = plan.get("speculative")
    return rows


def metric_signals(lines):
    output = {}
    for item in lines:
        match = re.match(r"^([^ {]+)(?:\{[^}]*\})? ([eE+\.0-9-]+)", item)
        if match:
            name, value = match.groups()
            if not name.endswith(("_bucket", "_created")):
                output.setdefault(name, []).append(float(value))
    return {name: max(values) for name, values in output.items()}


def sampled_windows(evidence, points):
    raw = evidence / "samples.jsonl.gz"
    if not points or not raw.is_file():
        return
    for row in points:
        row["gpu"] = {}
        row["prometheus_peaks"] = {}
    with gzip.open(raw, "rt", encoding="utf-8") as source:
        for line in source:
            sample = json.loads(line)
            role = sample["role"]
            for row in points:
                if not row["start_ns"] <= sample["start_ns"] <= row["end_ns"]:
                    continue
                for gpu in sample.get("csv", ()):
                    index, uuid, utilization, _, memory, power, *_ = gpu.split(", ")
                    if not all(x.isdigit() for x in (utilization, memory)):
                        continue
                    info = row["gpu"].setdefault(index, {"util": [], "memory": 0, "power": []})
                    info["util"].append(int(utilization))
                    info["memory"] = max(info["memory"], int(memory))
                    if power.replace(".", "", 1).isdigit():
                        info["power"].append(float(power))
                if role not in {"dcgm", "block-io", "nvidia-smi"} and sample.get("samples"):
                    state = row["prometheus_peaks"].setdefault(role, {})
                    for name, value in metric_signals(sample["samples"]).items():
                        state[name] = max(state.get(name, value), value)
    for row in points:
        for index, info in row["gpu"].items():
            values = info["util"]
            row["gpu"][index] = {"samples": len(values), "util_avg": statistics.mean(values),
                                 "zero_samples": values.count(0), "memory_peak_mib": info["memory"],
                                 "power_avg_w": statistics.mean(info["power"]) if info["power"] else None}


def sgl_signals(evidence, points):
    log = evidence / "engine.log.gz"
    if not points or not log.is_file():
        return
    states = [{"stages": {}, "queue": {}, "ranks": {}} for _ in points]
    with gzip.open(log, "rt", encoding="utf-8", errors="replace") as source:
        for line in source:
            if request := REQUEST.search(line):
                rid = request["rid"]
                rank = int(request["rank"])
                for point, state in zip(points, states):
                    if rid in point.get("_request_ids", ()):
                        state["ranks"].setdefault(rid, set()).add(rank)
                        if rank == 0:
                            state["queue"][rid] = float(request["queue"])
            elif batch := DECODE_BATCH.search(line):
                stamp = line.split(" ", 1)[0].replace("Z", "+00:00")
                sample_ns = int(datetime.fromisoformat(stamp).timestamp() * 1e9)
                for point, state in zip(points, states):
                    if point["start_ns"] <= sample_ns <= point["end_ns"]:
                        stage = state["stages"].setdefault(batch["rank"], {"batches": 0, "graph_reported": 0,
                                                                           "max_running": 0, "max_waiting": 0})
                        stage["batches"] += 1
                        stage["graph_reported"] += batch["graph"] == "True"
                        stage["max_running"] = max(stage["max_running"], int(batch["active"]))
                        stage["max_waiting"] = max(stage["max_waiting"], int(batch["queue"]))
    for point, state in zip(points, states):
        queue = sorted(state["queue"].values())
        point["sgl_stage_log"] = {"decode": state["stages"], "matched_rank0_requests": len(queue),
                                  "matched_all_seven": sum(len(ranks) == 7 for ranks in state["ranks"].values()),
                                  "rank0_queue_p50_ms": statistics.median(queue) if queue else None,
                                  "rank0_queue_max_ms": max(queue) if queue else None}


def mtp_signals(evidence, points):
    log = evidence / "engine.log.gz"
    if not points or not log.is_file():
        return
    observations = [[] for _ in points]
    with gzip.open(log, "rt", encoding="utf-8", errors="replace") as source:
        for line in source:
            batch = MTP_BATCH.search(line)
            if not batch:
                continue
            sample_ns = int(datetime.fromisoformat(line.split(" ", 1)[0].replace("Z", "+00:00")).timestamp() * 1e9)
            for point, values in zip(points, observations):
                if point["start_ns"] <= sample_ns <= point["end_ns"]:
                    values.append((float(batch["length"]), float(batch["rate"])))
    for point, values in zip(points, observations):
        if values:
            lengths, rates = zip(*values)
            point["mtp_step_log"] = {"samples": len(values), "length_min": min(lengths),
                                     "length_median": statistics.median(lengths), "length_max": max(lengths),
                                     "rate_median": statistics.median(rates)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    project = args.runs.resolve().parents[2]
    output = []
    for status_path in sorted(args.runs.glob("*/observer-status.json")):
        evidence = status_path.parent
        status = json.loads(status_path.read_text(encoding="utf-8"))
        points = fixed_points(evidence) + timed_points(evidence, project)
        sampled_windows(evidence, points)
        if status["shape"] in ("pp7", "tp4", "tp4-mtp"):
            sgl_signals(evidence, points)
        if status["shape"] == "tp4-mtp":
            mtp_signals(evidence, points)
        for point in points:
            point.pop("_request_ids", None)
        run = {"run": evidence.name, "shape": status["shape"], "exit_code": status["exit_code"], "points": points}
        prefix_summary = evidence / "prefix" / "summary.json"
        if prefix_summary.is_file():
            run["prefix"] = json.loads(prefix_summary.read_text(encoding="utf-8"))
        output.append(run)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
