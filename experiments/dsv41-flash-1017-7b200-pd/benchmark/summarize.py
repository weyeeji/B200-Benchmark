#!/usr/bin/env python3
"""Summarize completed or in-progress P03 evidence without submitting traffic."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
import math
from pathlib import Path
import re
from statistics import mean
import zlib


NS = 1_000_000_000
WINDOWS = (5, 15, 30, 60)
QUANTILES = (50, 90, 99)
PROM_LINE = re.compile(r'^(\S+?)(?:\{(.*)\})?\s+(\S+)(?:\s.*)?$')
PROM_LABEL = re.compile(r'(\w+)="((?:\\.|[^"\\])*)"')
RANK_LABELS = ("attn_tp_rank", "tp_rank", "tensor_parallel_rank", "pp_rank", "ep_rank", "pid")
GPU_FIELDS = ("utilization_percent", "memory_utilization_percent", "memory_used_mib",
              "power_watts", "sm_clock_mhz", "temperature_c")
SPEC_FIELDS = ("spec_decode_accepted_draft_tokens", "spec_decode_steps", "spec_decode_draft_tokens")
SPEC_KEYS = ("num_accepted_draft_tokens", "num_spec_steps", "num_draft_tokens")
SGLANG_GAUGES = {
    "active_batch_requests": "sglang:num_running_reqs",
    "waiting_requests": "sglang:num_queue_reqs",
    "kv_usage_ratio": "sglang:token_usage",
    "full_kv_usage_ratio": "sglang:full_token_usage",
    "swa_kv_usage_ratio": "sglang:swa_token_usage",
    "cache_hit_rate_gauge": "sglang:cache_hit_rate",
    "dspark_acceptance_length_gauge": "sglang:spec_accept_length",
    "dspark_acceptance_rate_gauge": "sglang:spec_accept_rate",
    "kv_transfer_latency_ms": "sglang:kv_transfer_latency_ms",
}


def number(value):
    if type(value) in (int, float) and math.isfinite(value):
        return value
    if isinstance(value, str):
        try:
            return number(int(value))
        except ValueError:
            try:
                return number(float(value))
            except ValueError:
                pass
    return None


def read_json(path, notes):
    if not path.is_file():
        return {}
    try:
        with path.open(encoding="utf-8-sig") as stream:
            return json.load(stream)
    except (ValueError, OSError) as error:
        notes.append(f"{path.name}: {error}")
        return {}


def read_summary(path, notes):
    if not path.is_file():
        return []
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            return [
                {key: number(value) if number(value) is not None else value or None
                 for key, value in row.items()}
                for row in csv.DictReader(stream)
            ]
    except (csv.Error, OSError) as error:
        notes.append(f"{path.name}: {error}")
        return []


def json_lines(path, notes):
    if not path.is_file():
        return
    opener = gzip.open if path.suffix == ".gz" else open
    try:
        with opener(path, "rb") as stream:
            buffer = b""
            for chunk in iter(lambda: stream.read1(65536), b""):
                *lines, buffer = (buffer + chunk).split(b"\n")
                for line in lines:
                    if not line.strip():
                        continue
                    try:
                        value = json.loads(line)
                        if isinstance(value, dict):
                            yield value
                    except (ValueError, UnicodeError):
                        notes.append(f"{path.name}: ignored a malformed JSONL record")
            if buffer.strip():
                notes.append(f"{path.name}: ignored an unterminated line")
    except (EOFError, OSError, zlib.error) as error:
        notes.append(f"{path.name}: read complete lines only ({error})")


def metric(metrics, name, target_unit=None):
    item = metrics.get(name, {})
    value = number(item.get("value"))
    if target_unit == "ms" and value is not None:
        scale = {"ns": 1e-6, "us": 1e-3, "µs": 1e-3, "ms": 1, "s": 1000, "sec": 1000}
        unit = item.get("unit")
        return value * scale[unit] if unit in scale else None
    return value


def first(*values):
    return next((value for value in values if value is not None), None)


def describe(values):
    values = sorted(value for value in values if value is not None)
    if not values:
        return None
    result = {"samples": len(values), "min": values[0], "max": values[-1], "mean": mean(values)}
    for p in QUANTILES:
        i = (len(values) - 1) * p / 100
        lo, hi = math.floor(i), math.ceil(i)
        result[f"p{p}"] = values[lo] + (i - lo) * (values[hi] - values[lo])
    return result


def formal_rows(path, notes):
    for record in json_lines(path, notes):
        meta = record.get("metadata") or {}
        phase = meta.get("benchmark_phase", meta.get("phase_kind"))
        if phase not in ("profiling", "formal"):
            continue
        metrics = record.get("metrics") or {}
        usage_in = metric(metrics, "usage_prompt_tokens")
        usage_out = metric(metrics, "usage_completion_tokens")
        output_tokens = first(usage_out, metric(metrics, "output_sequence_length"))
        tpot = metric(metrics, "full_response_inter_token_latency", "ms")
        if output_tokens is not None and output_tokens <= 1:
            tpot = None
        elif tpot is None and output_tokens and (decode := metric(metrics, "full_decode_duration", "ms")) is not None:
            tpot = decode / (output_tokens - 1)
        status = ("context_skip" if meta.get("context_overflow_skip") else
                  "cancelled" if meta.get("was_cancelled") else
                  "error" if record.get("error") else "success")
        err = record.get("error")
        root, outer, inner = (meta.get(key) for key in ("source_trace_id", "source_outer_idx", "source_inner_idx"))
        spec = record.get("spec_decode_acceptance") or {}
        yield {
            "status": status,
            "error_type": err.get("type") if isinstance(err, dict) else err,
            "root": root, "play": meta.get("root_correlation_id"),
            "turn": (root, outer, inner) if root is not None and outer is not None else None,
            "start": number(meta.get("request_start_ns")),
            "end": first(number(meta.get("request_end_ns")), number(meta.get("cancellation_time_ns"))),
            "input": first(usage_in, metric(metrics, "input_sequence_length")),
            "output": output_tokens, "usage_input": usage_in, "usage_output": usage_out,
            "cached": metric(metrics, "usage_prompt_cache_read_tokens"),
            "ttft": metric(metrics, "time_to_first_token", "ms"), "tpot": tpot,
            "spec": tuple(first(metric(metrics, key), number(spec.get(fallback)))
                          for key, fallback in zip(SPEC_FIELDS, SPEC_KEYS)),
        }


def count_metrics(rows, seconds):
    counts = Counter(row["status"] for row in rows)
    success = [row for row in rows if row["status"] == "success"]
    roots = {row["root"] for row in rows if row["root"] is not None}
    plays = {row["play"] for row in rows if row["play"] is not None}
    turns = {row["turn"] for row in rows if row["turn"] is not None}
    completed_turns = {row["turn"] for row in success if row["turn"] is not None}
    context_pairs = [(row["input"], row["output"]) for row in success
                     if row["input"] is not None and row["output"] is not None]
    cache_pairs = [(row["usage_input"], row["cached"]) for row in success
                   if row["usage_input"] is not None and row["cached"] is not None
                   and 0 <= row["cached"] <= row["usage_input"]]
    prompt_for_cache = sum(prompt for prompt, _ in cache_pairs)
    cached = sum(hit for _, hit in cache_pairs)
    input_tokens = [row["input"] for row in success if row["input"] is not None]
    output_tokens = [row["output"] for row in success if row["output"] is not None]
    token_totals = {
        "input": sum(input_tokens) if input_tokens else None,
        "output": sum(output_tokens) if output_tokens else None,
    }
    token_totals["total"] = (token_totals["input"] + token_totals["output"]
                             if input_tokens and output_tokens else None)
    step_pairs, draft_pairs = [], []
    for row in success:
        accepted, steps, drafts = row["spec"]
        if accepted is None or (drafts is not None and accepted > drafts):
            continue
        if steps and steps > 0:
            step_pairs.append((accepted, steps))
        if drafts and drafts > 0:
            draft_pairs.append((accepted, drafts))
    step_count = sum(steps for _, steps in step_pairs)
    draft_count = sum(drafts for _, drafts in draft_pairs)
    accepted_per_step = sum(accepted for accepted, _ in step_pairs)
    accepted_per_draft = sum(accepted for accepted, _ in draft_pairs)
    return {
        "record_counts": dict(total=len(rows), **{key: counts[key]
                              for key in ("success", "error", "cancelled", "context_skip")}),
        "error_types": dict(Counter(str(row["error_type"]) for row in rows if row["error_type"])),
        "coverage": {
            "unique_source_roots": len(roots) if roots else None,
            "unique_root_plays": len(plays) if plays else None,
            "unique_source_turns": len(turns) if turns else None,
            "unique_successful_source_turns": len(completed_turns) if turns else None,
            "rows_with_source_turn": sum(row["turn"] is not None for row in rows),
            "definition": "Source turn identity is (source trace ID, outer index, inner index). Root presence does not imply full-tree completion.",
        },
        "context": {
            "threshold_tokens": 256_000, "input_output_pairs": len(context_pairs),
            "success_input_gt_256k": sum(x > 256_000 for x in input_tokens) if input_tokens else None,
            "success_input_plus_output_gt_256k": (
                sum(a + b > 256_000 for a, b in context_pairs) if context_pairs else None),
        },
        "latency": {"ttft_ms": describe(row["ttft"] for row in success),
                    "tpot_ms": describe(row["tpot"] for row in success)},
        "tokens": {**token_totals, "input_samples": len(input_tokens), "output_samples": len(output_tokens),
                   "input_server_usage_samples": sum(row["usage_input"] is not None for row in success),
                   "output_server_usage_samples": sum(row["usage_output"] is not None for row in success)},
        "tpm": {key: value * 60 / seconds if value is not None and seconds and seconds > 0 else None
                for key, value in token_totals.items()},
        "cache_usage": {"request_samples": len(cache_pairs), "prompt_tokens": prompt_for_cache if cache_pairs else None,
                        "cached_tokens": cached if cache_pairs else None,
                        "hit_percent": 100 * cached / prompt_for_cache if prompt_for_cache else None},
        "dspark_usage": {
            "verify_steps": step_count or None, "drafted_tokens": draft_count or None,
            "accepted_draft_tokens_for_verify": accepted_per_step if step_count else None,
            "accepted_draft_tokens_for_drafted": accepted_per_draft if draft_count else None,
            "mean_acceptance_length_including_target": 1 + accepted_per_step / step_count if step_count else None,
            "draft_acceptance_percent": 100 * accepted_per_draft / draft_count if draft_count else None,
        },
    }


def duration(start, end):
    return (end - start) / NS if start is not None and end is not None and end >= start else None


def timestamp(env):
    start = number(env.get("start_ns"))
    end = number(env.get("end_ns"))
    return (start + end) // 2 if start is not None and end is not None else None


def parse_prometheus(lines):
    chosen = {}
    for line in lines:
        match = PROM_LINE.match(line)
        if not match or (value := number(match[3])) is None:
            continue
        name, labels = match[1], dict(PROM_LABEL.findall(match[2] or ""))
        order = tuple((number(labels.get(key)) or 0, labels.get(key, "")) for key in RANK_LABELS)
        key = (name, tuple(sorted((k, v) for k, v in labels.items() if k not in RANK_LABELS)))
        if key not in chosen or order < chosen[key][0]:
            chosen[key] = (order, value)
    return {key: value for key, (_, value) in chosen.items()}


def counter_summary(series):
    deltas, resets = [], 0
    for values in series:
        if len(values) < 2:
            continue
        if any(after < before for before, after in zip(values, values[1:])):
            resets += 1
            continue
        deltas.append(values[-1] - values[0])
    return {"delta": sum(deltas) if deltas else None, "series_with_delta": len(deltas),
            "series_ignored_after_reset": resets}


def summarize_telemetry(samples, start, stop, deployment):
    roles = defaultdict(Counter)
    gpu = defaultdict(lambda: defaultdict(list))
    per_series = defaultdict(lambda: defaultdict(list))
    block = defaultdict(lambda: defaultdict(list))
    bounds = defaultdict(list)
    arms = deployment.get("arms", {})
    gpu_roles = {str(gpu_id): role for role, arm in arms.items()
                 for gpu_id in arm.get("gpu_devices", ())}
    for sample in samples:
        when = timestamp(sample)
        if when is None or (start is not None and when < start) or (stop is not None and when > stop):
            continue
        role = sample.get("role", "unknown")
        roles[role]["samples"] += 1
        if sample.get("error"):
            roles[role]["errors"] += 1
            continue
        bounds[role].append(when)
        if role == "block-io":
            roles[role]["samples_with_device_errors"] += bool(sample.get("device_errors"))
            for device, values in sample.get("block_devices", {}).items():
                for key, value in values.items():
                    block[device][key].append(value)
        elif role == "nvidia-smi":
            for line in sample.get("csv", ()):
                row = [part.strip() for part in line.split(",")]
                if len(row) != 8:
                    continue
                for key, value in zip(GPU_FIELDS, row[2:]):
                    if (value := number(value)) is not None:
                        gpu[row[0]][key].append(value)
        else:
            for (name, labels), value in parse_prometheus(sample.get("samples", ())).items():
                per_series[role][(name, labels)].append(value)
    result = {}
    for role, counts in roles.items():
        gauges, counters = defaultdict(list), defaultdict(list)
        for (name, labels), values in per_series[role].items():
            by_model = dict(labels)
            if name.endswith("_total") or name.endswith("_sum") or name.endswith("_count"):
                key = name
                if "mode" in by_model:
                    key += f"/{by_model['mode']}"
                if "cache_source" in by_model:
                    key += f"/{by_model['cache_source']}"
                counters[key].append(values)
            elif not name.endswith(("_bucket", "_created")):
                gauges[name].append({"labels": by_model, **describe(values)})
        times = bounds[role]
        deltas = {name: counter_summary(series) for name, series in counters.items()}
        focused = {key: gauges.get(name) for key, name in SGLANG_GAUGES.items()}
        if role in ("prefill", "decode"):
            focused["dspark_verify_calls"] = deltas.get("sglang:spec_verify_calls_total")
            graph = "sglang:cuda_graph_passes_total/"
            focused["cuda_graph_passes"] = {
                stage: {"graph": deltas.get(graph + stage + "_cuda_graph"),
                        "eager": deltas.get(graph + stage + "_none")}
                for stage in ("prefill", "decode")
            }
        result[role] = {**counts, "valid_time_span_seconds": duration(min(times), max(times)) if times else None,
                        "clock_range_ns": [min(times), max(times)] if times else None,
                        "focus": focused if role in ("prefill", "decode") else None,
                        "gauges": dict(gauges), "counter_deltas": deltas}
    gpu_stats = {
        index: {"arm": gpu_roles.get(index), **{name: describe(values) for name, values in metrics.items()},
                "nonzero_utilization_sample_percent": (
                    100 * sum(value > 0 for value in metrics["utilization_percent"])
                    / len(metrics["utilization_percent"]) if metrics["utilization_percent"] else None)}
        for index, metrics in gpu.items()
    }
    return {
        "status": "available" if result else "unavailable",
        "scope": "formal send phase" if start is not None and stop is not None else
                 "since known formal start, incomplete" if start is not None else "collector interval, formal timing unavailable",
        "roles": result, "gpu_by_index": gpu_stats,
        "block_io_deltas": {device: {key: counter_summary([values])["delta"] for key, values in stats.items()}
                            for device, stats in block.items()},
        "counter_method": "First-to-last sample delta within scope. One representative TP/PP/EP/PID series per remaining label set, preserving DP rank, counter categories and endpoints. A decreasing series is omitted.",
        "gpu_busy_method": "nvidia-smi nonzero utilization sample fraction, alongside GPU-util percent distribution. Sampled gauges do not measure contiguous idle intervals.",
    }


def result_path(evidence, plan):
    if (evidence / "manifest.json").is_file() or (evidence / "summary.csv").is_file():
        return evidence
    log = evidence / "benchmark.log"
    if log.is_file():
        with log.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                if line.startswith("Results: "):
                    return Path(line.removeprefix("Results: ").strip())
    run_id = plan.get("run_id")
    for point in plan.get("points", []):
        for phase in point.get("phases", []):
            for path in Path(phase["artifacts"]).parents:
                if path.name == run_id:
                    return path
    return evidence


def analyze_point(result, point, row, sample_path, deployment, corpus_roots, notes):
    locations = point.get("phases") or []
    formal = next((phase for phase in locations if phase.get("name") == "formal"), {})
    point_dir = first(row.get("point_dir"), point.get("point_dir"), ".")
    phase_file = result / (row.get("phase_summary") or str(Path(point_dir) / "phase-summary.json"))
    phase = read_json(phase_file, notes).get("formal", {})
    artifact_dir = result / (row.get("artifact_dir") or str(Path(point_dir) / "formal"))
    if not artifact_dir.is_dir() and formal.get("artifacts"):
        artifact_dir = Path(formal["artifacts"])
    records_path = artifact_dir / "profile_export.jsonl"
    records = list(formal_rows(records_path, notes))
    profile = read_json(artifact_dir / "profile_export_aiperf.json", notes)
    configured = first(row.get("configured_send_seconds"), point.get("settings", {}).get("profile_seconds"))
    start, cutoff, finished = (first(phase.get(key), row.get(key))
                               for key in ("profile_start_ns", "send_end_ns", "requests_end_ns"))
    if start is None and (stamp := profile.get("start_time")):
        notes.append(f"AIPerf start_time {stamp} has no guaranteed timezone; exact windows require phase timestamps")
    all_starts = [r["start"] for r in records if r["start"] is not None and r["status"] != "context_skip"]
    all_ends = [r["end"] for r in records if r["end"] is not None and r["status"] != "context_skip"]
    wire_seconds = duration(min(all_starts), max(all_ends)) if all_starts and all_ends else None
    send_seconds = duration(start, cutoff)
    records_available = records_path.is_file() and records_path.stat().st_size > 0
    window_data = {}
    for minutes in WINDOWS:
        seconds = 60 * minutes
        seen_seconds = send_seconds
        if start is not None and seen_seconds is None and all_ends:
            seen_seconds = duration(start, max(all_ends))
        elapsed = min(seconds, seen_seconds) if seen_seconds is not None else None
        end = start + round(elapsed * NS) if start is not None and elapsed is not None else None
        admitted = [record for record in records
                    if end is not None and record["start"] is not None and start <= record["start"] < end]
        completed = [record for record in admitted if record["end"] is not None and record["end"] <= end]
        available = records_available and end is not None and elapsed > 0
        window_data[str(minutes)] = {
            "status": "complete" if available and seen_seconds + .001 >= seconds else
                      "partial" if available else "unavailable",
            "requested_seconds": seconds, "observed_send_seconds": elapsed,
            "admitted_records": len(admitted) if available else None,
            "returned_after_window": sum(record["end"] is not None and record["end"] > end
                                         for record in admitted) if available else None,
            "admitted_cohort_includes_drain": count_metrics(admitted, elapsed) if available else None,
            "completed_in_window": count_metrics(completed, elapsed) if available else None,
        }
    totals = count_metrics(records, wire_seconds) if records_available else None
    if totals is not None:
        coverage = totals["coverage"]
        coverage["corpus_root_count"] = corpus_roots
        unique_roots = coverage["unique_source_roots"]
        coverage["corpus_roots_seen_percent"] = 100 * unique_roots / corpus_roots if (
            unique_roots is not None and corpus_roots) else None
    admitted = [record for record in records if send_seconds is not None and record["start"] is not None
                and start <= record["start"] < cutoff]
    outcomes = {key: first(phase.get(native), row.get(summary), totals["record_counts"][raw] if totals else None)
                for key, native, summary, raw in (
                    ("success", "final_requests_completed", "completed_requests", "success"),
                    ("failed", "final_request_errors", "failed_requests", "error"),
                    ("cancelled", "final_requests_cancelled", "cancelled_requests", "cancelled"),
                    ("context_skips", "context_overflow_skips", "context_skips", "context_skip"),
                )}
    return {
        "point": point_dir, "summary_csv": row, "settings": point.get("settings", {}),
        "formal_phase": phase, "aiperf_metadata": profile.get("metadata"),
        "aiperf_branch_stats": profile.get("branch_stats"),
        "aiperf_error_summary": profile.get("error_summary"),
        "outcome_counts": outcomes,
        "phase_timing": {
            "status": "available" if send_seconds is not None else "unavailable",
            "profile_start_ns": start, "send_end_ns": cutoff, "requests_end_ns": finished,
            "configured_send_seconds": configured, "actual_send_seconds": send_seconds,
            "actual_drain_seconds": duration(cutoff, finished),
            "first_to_last_wire_seconds": wire_seconds,
            "aiperf_reported_duration_seconds": profile.get("benchmark_duration", {}).get("avg"),
        },
        "formal_records": {
            "status": "available" if records_available else "unavailable",
            "path": str(records_path), "aggregate_tpm_denominator": "first request start to last response/error/cancel end",
            "aggregate": totals, "windows_minutes": window_data,
            "formal_send_admitted_cohort_includes_drain": (
                count_metrics(admitted, send_seconds) if records_available and send_seconds else None),
        },
        "observer": summarize_telemetry(json_lines(sample_path, notes), start, cutoff, deployment) if sample_path.is_file() else {
            "status": "unavailable", "reason": "no readable observer sample records",
        },
    }


def analyze(evidence, results):
    notes = []
    plan = read_json(evidence / "plan.json", notes)
    result = results or result_path(evidence, plan)
    manifest = read_json(result / "manifest.json", notes)
    deployment = read_json(evidence / "deployment.json", notes) or manifest.get("deployment", {})
    summary = read_summary(result / "summary.csv", notes)
    points = {point.get("point_dir"): point for point in (manifest or plan).get("points", [])}
    rows = {row.get("point_dir"): row for row in summary}
    sample_path = evidence / "samples.jsonl.gz"
    corpus_roots = (manifest or plan).get("agentx_dataset", {}).get("trace_count")
    paths = list(dict.fromkeys((*rows, *points))) or ["."]
    return {
        "schema_version": 1, "evidence_path": str(evidence), "result_path": str(result),
        "manifest": {key: value for key, value in (manifest or plan).items() if key != "points"},
        "deployment": deployment,
        "observer_status": read_json(evidence / "observer-status.json", notes) or None,
        "points": [analyze_point(result, points.get(path, {}), rows.get(path, {}), sample_path,
                                 deployment, corpus_roots, notes)
                   for path in paths],
        "notes": list(dict.fromkeys(notes)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path, help="observer or original Benchmark result directory")
    parser.add_argument("--result-dir", type=Path, help="Benchmark result path override for copied evidence")
    parser.add_argument("--output", type=Path, help="defaults to EVIDENCE/analysis.json")
    args = parser.parse_args()
    evidence = args.evidence.resolve()
    if not evidence.is_dir():
        parser.error("evidence must be an existing directory")
    result = args.result_dir.resolve() if args.result_dir else None
    destination = args.output or evidence / "analysis.json"
    payload = analyze(evidence, result)
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination)
    print(destination)


if __name__ == "__main__":
    main()
