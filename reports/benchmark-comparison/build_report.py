#!/usr/bin/env python3
"""Build the GitHub report from server-side benchmark summaries."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median
import tempfile

ROOT = Path(__file__).resolve().parents[2]
ZONE = timezone(timedelta(hours=8))
SLA = dict(zip(
    (f"{name}_p{pct}_ms" for name in ("ttft", "tpot") for pct in (50, 90, 99)),
    (5000, 10000, 30000, 30, 50, 80),
))
POINT_FIELDS = """
    concurrency repeat repeat_count status sla_status validity attempted_requests
    completed_requests failed_requests cancelled_requests context_skips ttft_samples
    tpot_samples input_usage_samples output_usage_samples kv_usage_samples spec_samples
    input_tpm output_tpm total_tpm kv_hit_percent spec_acceptance_length spec_acceptance_percent
    window_kv_hit_percent window_spec_acceptance_length window_spec_acceptance_percent
    whole_run_kv_hit_percent whole_run_spec_acceptance_length whole_run_spec_acceptance_percent
    duration_seconds warmup_seconds send_seconds drain_seconds configured_send_seconds
    configured_drain_seconds in_flight_at_cutoff drain_last_response_seconds submission_valid
    dataset_sha256 warmup_dataset_sha256 grace_period_timeout_triggered
""".split() + list(SLA)
DEPLOY_FIELDS = """
    label engine_commit engine_version image image_id gpu_devices tensor_parallel
    data_parallel pipeline_parallel expert_parallel max_num_batched_tokens max_num_seqs
    max_model_len kv_cache_dtype prefill_schedule_interval routing_policy cache_start_state
    speculative_config
""".split()
SPEC_FIELDS = """
    method name algorithm num_speculative_tokens draft_block rejection_sample_method
    synthetic_acceptance_length simulation_mode enable_adaptive_verification
""".split()
STATS = "samples count min max mean avg p50 p90 p95 p99 total delta".split()
METRICS = set("""
    attempted issued requests completed successful success failed cancelled cancelled_requests
    attempted_requests completed_requests failed_requests context_skips planned timed_requests
    expected_requests unique_source_roots unique_source_turns paired matched_client_request_ids
    valid valid_for_comparison complete_rotation roots_complete output_tokens input_tokens total_tokens
    expected_unique_source_requests unique_source_requests_seen successful_requests failed_requests
    physical_read_success verified_recall gpu_util_avg util_avg memory_peak_mib power_avg_w snapshots span_s
    utilization_percent power_watts memory_used_mib gr_engine_active tensor_active dram_active
    output_tpm input_tpm total_tpm output_tps output_toks_per_s output_tps_per_gpu
    output_tps_per_active_gpu tps_per_user goodput_reqs_per_s good_requests
    rps ttft_ms tpot_ms e2e_ms http_ttft_ms queue_ms itl_ms seconds elapsed_s steady_seconds
    drain_seconds time_to_first_token inter_token_latency output_token_throughput
    ttft_ms_p50_p90_p95_p99 tpot_upper_ms_p50_p90_p95_p99
    ssd_physical_read_bytes ssd_cache_read_bytes storage_hit_tokens concurrency
    formal_input_mean truncation_rate acceptance_length acceptance_rate active_gpu_count
    mean_accepted_per_step mean_produced_per_step position_acceptance conditional_acceptance
    nvlink_tx_bytes nvlink_rx_bytes pcie_tx_bytes pcie_rx_bytes read_bytes write_bytes
    physical_read_bytes physical_write_bytes transferred_bytes transfer_ms
    request_success_rate timeout_rate error_rate actual_concurrency_mean actual_concurrency_peak
""".split() + list(SLA) + [f"itl_p{n}_ms" for n in (50, 90, 99)])
CONTAINERS = set("""
    arms points results p03 c1 formal fixed warmup probe pressure recall verified_recall cold
    cold_repeat cold_vs_recall cold_vs_cold_repeat correctness correctness_128k phases
    summary stats summary_csv aggregate coverage tokens latency outcomes records measurement
    window windows steady attempts runs cache_counts_from_usage hardware gpu dcgm
    transfer warm_transfer metrics_delta paired per_gpu analysis tier_events metrics
    details groups buckets curves cases workloads
""".split())
SKIP = {"per_request", "requests_jsonl", "completed_sessions", "source_sha256", "argv"}
UTC_ID = re.compile(r"(20\d{6}T\d{6})(\.\d+)?Z")
LOCAL_ID = re.compile(r"(20\d{6})[-T](\d{6})")
HASH = re.compile(r"[0-9a-f]{64}\Z")
POINT_PATH = re.compile(r"P0[123]/C\d+(?:/R\d+)?\Z")
LOCATION = re.compile(r"[A-Za-z0-9_.+ /-]+\Z")
TEMPDIR = "benchmark-comparison-"


def document(path, default=None):
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8-sig"))


def numeric(value):
    if isinstance(value, bool):
        return int(value)
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def public_label(value):
    if isinstance(value, (bool, int, float)):
        return value
    if not isinstance(value, str) or len(value) > 180:
        return ""
    if "://" in value or re.search(r"(?i)token=|bearer |secret=|(?:^|\s)/|@", value):
        return ""
    return value if not any(ord(ch) < 32 for ch in value) else ""


def id_valid(value):
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.+-]{1,160}", value)


def ns_time(value):
    n = numeric(value)
    if n and n > 10**17:
        return datetime.fromtimestamp(n / 10**9, ZONE).isoformat(timespec="milliseconds")
    return ""


def fallback_time(path, name):
    match = UTC_ID.search(name)
    if match:
        dt = datetime.strptime(match[1], "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
        if match[2]:
            dt = dt.replace(microsecond=int((match[2][1:] + "000000")[:6]))
        return dt.astimezone(ZONE).isoformat(timespec="milliseconds"), "run_id_utc"
    return datetime.fromtimestamp(path.stat().st_mtime, ZONE).isoformat(timespec="seconds"), "file_mtime"


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(data.encode()).hexdigest()[:16]


def publish_path(path):
    path = path.absolute()
    for label, base in (
        ("Benchmark", ROOT), ("archive", ROOT.parent / "arch"),
        ("model-runs", Path("/mnt/data/models/.cqzs-benchmark-runs")),
    ):
        if path.is_relative_to(base):
            relative = path.relative_to(base).as_posix()
            if LOCATION.fullmatch(relative):
                return f"{label}/{relative}"
    return ""


def sla_status(point):
    values = {k: numeric(point.get(k)) for k in SLA}
    if any(v is None or v < 0 for v in values.values()):
        return "unknown"
    return "pass" if all(v <= SLA[k] for k, v in values.items()) else "fail"


def deployment_info(manifest, overlay):
    base = manifest.get("deployment") or {}
    full = overlay or base
    details = {key: full.get(key) for key in DEPLOY_FIELDS}
    devices = full.get("gpu_devices") or []
    if not isinstance(devices, list):
        devices = []
    devices = sorted({str(v).removeprefix("nvidia.com/gpu=") for v in devices})
    devices = [v for v in devices if re.fullmatch(r"\d+|GPU-[0-9a-fA-F-]+", v)]
    details["gpu_devices"] = devices
    spec = full.get("speculative_config") or {}
    details["speculative_config"] = {k: spec[k] for k in SPEC_FIELDS if k in spec}
    # Hash the full declared topology so P/D role or worker-argument changes split plans.
    shape = full.get("arms") or full.get("workers") or {}
    fingerprint = digest((details, shape, manifest.get("routing") or {},
                          base.get("label") or base.get("backend_container")))
    return base, details, spec, devices, fingerprint


def standard_point(root, run, raw, manifest, plan, overlay, observer, stage_file):
    exp = raw.get("experiment") or plan.get("experiment") or ""
    c = numeric(raw.get("concurrency") or plan.get("concurrency"))
    rep = int(numeric(raw.get("repeat") or plan.get("repeat")) or 1)
    point = raw.get("point_dir") or plan.get("point_dir") or f"{exp}/C{int(c or 0)}"
    if not POINT_PATH.fullmatch(point):
        point = f"{exp}/C{int(c or 0)}" if exp in ("P01", "P02", "P03") else "unknown"
    sidecar = document(run / "comparison.json", {})
    override = sidecar.get(point) or plan.get("comparison") or manifest.get("comparison") or {}
    campaign = override.get("campaign_id")
    settings = plan.get("settings") or {}
    base, deploy, spec, devices, variant = deployment_info(manifest, overlay)
    model = public_label(manifest.get("model"))
    gpu_role = "allocation"
    label = public_label(deploy["label"] or base.get("backend_container"))
    if not deploy["label"] and spec:
        label = label or public_label(base.get("routing_policy"))
    if "prefill" in str(base.get("backend_container", "")) and not overlay and not deploy["label"]:
        gpu_role = "backend_only"
    if root.name == "results" and root.parent == ROOT:
        source = "Benchmark"
    else:
        source = "archive"
    fallback, time_source = fallback_time(run, run.name)
    start = ns_time(raw.get("profile_start_ns"))
    agents = manifest.get("agentx_dataset") or {}
    tokenizer = manifest.get("tokenizer_bundle_sha256") or manifest.get("tokenizer_sha256")
    form = "agentx" if exp == "P03" else "fixed"
    send = numeric(settings.get("profile_seconds") or raw.get("configured_send_seconds"))
    if exp == "P03" and send:
        form = f"agentx-{send:g}s"
    ctx = manifest.get("max_context_length")
    if (exp == "P03" and isinstance(agents, dict)):
        workload_hash = agents.get("trace_sha256", "")
    else:
        workload_hash = raw.get("dataset_sha256", "")
    mode = public_label(spec.get("method") or spec.get("name") or spec.get("algorithm"))
    configured = numeric(spec.get("synthetic_acceptance_length"))
    observed = []
    for role, block in (observer.get("roles") or {}).items():
        if role.startswith("decode"):
            for series in (block.get("gauges") or {}).get("sglang:spec_accept_length", []):
                value = numeric(series.get("mean"))
                if value and numeric(series.get("samples")):
                    observed.append(value)
    verified = next((numeric(raw.get(k)) for k in
                     ("spec_acceptance_length", "window_spec_acceptance_length")
                     if numeric(raw.get(k))), None)
    execution = override.get("attempt", 1)
    attempt = int(numeric(execution) or 1)
    trial = int(numeric(override.get("trial")) or 0)
    planned_trials = int(numeric(override.get("planned_trials")) or 0)
    case = override.get("case_id")
    # Historical changes are partitioned by recorded protocol. A dedicated campaign
    # supplies a fixed dataset namespace before its first attempt.
    protocol = digest({
        "model": model, "tokenizer": tokenizer, "benchmark_version": manifest.get("aiperf_version"),
        "driver": manifest.get("code_commit"), "settings": settings, "seed": manifest.get("seed"),
        "corpus": agents.get("trace_sha256"), "context": ctx, "timeout": manifest.get("request_timeout_seconds"),
        "gpu_count": len(devices), "sla": "benchmark-v1", "mode": str(mode).lower(),
        "acceptance": configured, "policy": override.get("protocol_id"),
    })
    row = {"row_id": f"{source}:{run.name}:{point}:r{rep}:a{attempt}",
           "source": source, "run_id": run.name, "point": point, "attempt": attempt, "model": model,
           "configuration": label or "unknown", "configuration_id": variant,
           "protocol_id": protocol, "scenario": exp, "load_mode": form,
           "start_cst": start or fallback, "time_source": "profile_start_ns" if start else time_source,
           "send_end_cst": ns_time(raw.get("send_end_ns")), "end_cst": ns_time(raw.get("requests_end_ns")),
           "gpu_count": len(devices) or "", "gpu_scope": gpu_role, "physical_gpu_ids": " ".join(devices),
           "engine_version": public_label(deploy["engine_version"]),
           "engine_commit": public_label(deploy["engine_commit"]), "kv_dtype": public_label(deploy["kv_cache_dtype"]),
           "tp": numeric(deploy["tensor_parallel"]), "pp": numeric(deploy["pipeline_parallel"]),
           "dp": numeric(deploy["data_parallel"]), "ep": numeric(deploy["expert_parallel"]),
           "model_context_limit": numeric(ctx), "target_input_tokens": numeric(settings.get("input_tokens")),
           "target_output_tokens": numeric(settings.get("output_tokens")), "seed": numeric(manifest.get("seed")),
           "dataset_identity": workload_hash if HASH.fullmatch(workload_hash or "") else "",
           "tokenizer_sha256": tokenizer if HASH.fullmatch(tokenizer or "") else "",
           "code_commit": public_label(manifest.get("code_commit")), "code_dirty": bool(manifest.get("code_dirty")),
           "aiperf_version": public_label(manifest.get("aiperf_version")),
           "spec_mode": mode, "spec_config_acceptance_length": configured,
           "spec_observed_length": verified,
           "spec_observed_source": public_label(raw.get("spec_source") if numeric(raw.get("spec_acceptance_length"))
                                                else raw.get("window_source")) if verified else ("decode_gauge_formal_send" if observed else ""),
           "spec_observed_min_rank_mean": min(observed) if observed else None,
           "spec_observed_max_rank_mean": max(observed) if observed else None,
           "spec_observed_series": len(observed) or None,
           "campaign_id": campaign if id_valid(campaign) else "",
           "case_id": case if id_valid(case) else "",
           "trial": trial or None, "planned_trials": planned_trials or None,
           "baseline_case_id": override.get("baseline_case_id") if id_valid(override.get("baseline_case_id")) else "",
           "source_ref": publish_path(run / "summary.csv" if (run / "summary.csv").is_file() else run / "manifest.json"),
           "result_ref": publish_path(run / point) if (run / point).is_dir() else "",
           "logs_ref": publish_path(ROOT / "logs" / run.name / point) if (ROOT / "logs" / run.name / point).is_dir() else "",
           "stage_ref": publish_path(stage_file) if stage_file else "",
           "output_token_count": None, "output_token_count_source": ""}
    row.update({k: numeric(raw.get(k)) for k in POINT_FIELDS if k not in {
        "status", "sla_status", "validity", "submission_valid", "dataset_sha256",
        "warmup_dataset_sha256", "grace_period_timeout_triggered"}})
    row.update({k: public_label(raw.get(k)) for k in
                ("status", "sla_status", "validity", "submission_valid", "grace_period_timeout_triggered")})
    for k in ("dataset_sha256", "warmup_dataset_sha256"):
        value = raw.get(k) or ""
        row[k] = value if HASH.fullmatch(value) else ""
    row["concurrency"], row["repeat"] = c, rep
    tpm, seconds = row["output_tpm"], row["duration_seconds"]
    if tpm is not None and seconds and seconds > 0:
        row["output_token_count"] = round(tpm * seconds / 60)
        row["output_token_count_source"] = "reported_tpm_times_duration"
    row["rank_reason"] = eligibility(row)
    return row


def eligibility(row):
    if not row["status"]:
        return "missing_summary"
    if row["validity"] != "valid":
        return row["validity"] or "legacy_validity_missing"
    if row["sla_status"] != "pass" or sla_status(row) != "pass":
        return "sla_failed_or_missing"
    if not row["completed_requests"] or row["attempted_requests"] != row["completed_requests"]:
        return "request_counts_incomplete"
    if any(row[key] != 0 for key in ("failed_requests", "cancelled_requests", "context_skips")):
        return "request_failures_or_coverage"
    if row["output_usage_samples"] != row["completed_requests"] or row["ttft_samples"] != row["completed_requests"]:
        return "usage_or_ttft_incomplete"
    if row["scenario"] in ("P01", "P02") and (row["tpot_samples"] != row["completed_requests"]
            or row["input_usage_samples"] != row["completed_requests"]):
        return "tpot_incomplete"
    if not row["gpu_count"] or row["gpu_scope"] == "backend_only" or not row["model"]:
        return "allocation_or_model_unverified"
    if row["scenario"] == "P03":
        if str(row["submission_valid"]).lower() != "true" or not row["load_mode"].startswith("agentx-"):
            return "agentx_window_or_validation_missing"
        if str(row["spec_mode"]).lower() != "dspark" or row["spec_config_acceptance_length"] != 3.5:
            return "standard_p03_config_unverified"
        if not (row["spec_observed_length"] or row["spec_observed_series"]):
            return "standard_p03_acceptance_unobserved"
    if not row["output_tpm"] or not row["duration_seconds"]:
        return "throughput_missing"
    return "eligible"


def stats_rows(row, hardware, observer, reference):
    for index, fields in (observer.get("gpu_by_index") or {}).items():
        if index not in row["physical_gpu_ids"].split():
            continue
        for metric in ("utilization_percent", "memory_utilization_percent", "memory_used_mib",
                       "power_watts", "temperature_c", "graphics_clock_mhz", "sm_clock_mhz"):
            reading = fields.get(metric)
            if isinstance(reading, dict):
                hardware.append({"row_id": row["row_id"], "role": public_label(fields.get("arm")),
                                 "device": index, "window": "formal_send", "metric": metric,
                                 "source_ref": reference, **{k: numeric(reading.get(k)) for k in STATS}})
    for role, data in (observer.get("roles") or {}).items():
        selected = data.get("focus") or {}
        for metric in ("active_batch_requests", "waiting_requests", "kv_usage_ratio",
                       "full_kv_usage_ratio", "swa_kv_usage_ratio", "dspark_acceptance_length_gauge",
                       "dspark_acceptance_rate_gauge"):
            for i, reading in enumerate(selected.get(metric) or []):
                labels = reading.get("labels") or {}
                hardware.append({"row_id": row["row_id"], "role": public_label(role),
                                 "device": labels.get("dp_rank", str(i)), "window": "formal_send",
                                 "metric": metric, "source_ref": reference,
                                 **{k: numeric(reading.get(k)) for k in STATS}})
        for stage, counts in (selected.get("cuda_graph_passes") or {}).items():
            for mode, count in counts.items():
                if count:
                    hardware.append({"row_id": row["row_id"], "role": public_label(role),
                                     "window": "formal_send", "metric": f"{stage}_forward_{mode}",
                                     "delta": numeric(count.get("delta")), "source_ref": reference})
    block = observer.get("block_io_deltas") or []
    dimensions = block.items() if isinstance(block, dict) else ((str(i), b) for i, b in enumerate(block))
    for device, values in dimensions:
        if isinstance(values, dict):
            for metric in ("read_bytes", "write_bytes", "physical_read_bytes", "physical_write_bytes"):
                if numeric(values.get(metric)) is not None:
                    hardware.append({"row_id": row["row_id"], "role": "block_io", "device": public_label(device),
                                     "window": "formal_send", "metric": metric, "delta": numeric(values[metric]),
                                     "source_ref": reference})


def stages_rows(row, hardware, stage_file):
    report = document(stage_file, {}) if stage_file else {}
    if not report:
        return
    source = publish_path(stage_file)
    pairs = report.get("matched_by_bootstrap_room") or {}
    for role in ("prefill", "decode"):
        for metric, stats in (pairs.get(role + "_ms") or {}).items():
            if not isinstance(stats, dict):
                continue
            hardware.append({"row_id": row["row_id"], "role": role, "window": "formal_plus_drain",
                             "metric": public_label(metric) + "_ms", "source_ref": source,
                             **{k: numeric(stats.get(k)) for k in STATS}})
    hardware.append({"row_id": row["row_id"], "role": "all", "window": "formal_plus_drain",
                     "metric": "matched_client_request_ids", "count": report.get("matched_client_request_ids"),
                     "total": row["completed_requests"], "source_ref": source})



def four_gpu_data():
    runs = {}
    folder = ROOT / "experiments/dsv41-flash-1017-4b200-pd"
    for outcome in sorted(folder.glob("*/*/outcome.json")):
        value = document(outcome, {})
        result = value.get("result_dir")
        if result:
            runs[Path(result).name] = outcome.parent
    return runs


def apply_four_gpu(row, directory, hardware):
    metrics_path = directory / "stage-metrics.json"
    metrics = document(metrics_path, {})
    verification = document(directory / "spec-config-verified.json", {})
    allocation = {}
    for role, data in verification.items():
        if isinstance(data, dict):
            for gpu in data.get("physical_gpus") or []:
                allocation[str(gpu)] = role
    reference = publish_path(metrics_path)
    role_metrics = metrics.get("roles") or {}
    for role, values in role_metrics.items():
        for metric, stats in (values.get("formal_gauges") or {}).items():
            hardware.append({"row_id": row["row_id"], "role": role, "window": "formal_plus_drain",
                             "metric": metric, "source_ref": reference,
                             "max": numeric(stats.get("peak")),
                             **{k: numeric(stats.get(k)) for k in STATS if k != "max"}})
        for metric, value in (values.get("approximate_formal_deltas") or {}).items():
            if numeric(value) is not None:
                hardware.append({"row_id": row["row_id"], "role": role, "window": "formal_plus_drain",
                                 "metric": metric, "source_ref": reference, "delta": numeric(value)})
    for gpu, fields in (metrics.get("gpus") or {}).items():
        for metric, stats in fields.items():
            hardware.append({"row_id": row["row_id"], "role": allocation.get(gpu, ""), "device": gpu,
                             "window": "formal_plus_drain", "metric": metric, "source_ref": reference,
                             "max": numeric(stats.get("peak")),
                             **{k: numeric(stats.get(k)) for k in STATS if k != "max"}})
    decode = role_metrics.get("decode") or {}
    gauge = (decode.get("formal_gauges") or {}).get("sglang:spec_accept_length") or {}
    deltas = decode.get("approximate_formal_deltas") or {}
    drafts = numeric(deltas.get("vllm:spec_decode_num_drafts"))
    accepted = numeric(deltas.get("vllm:spec_decode_num_accepted_tokens"))
    if not row["spec_observed_length"] and drafts and accepted is not None:
        row["spec_observed_length"] = accepted / drafts + 1
        row["spec_observed_source"] = "stage_counter_delta"
    if not row["spec_observed_length"] and numeric(gauge.get("mean")):
        row["spec_observed_min_rank_mean"] = row["spec_observed_max_rank_mean"] = numeric(gauge["mean"])
        row["spec_observed_series"] = 1
        row["spec_observed_source"] = "stage_gauge_formal_plus_drain"
    row["experiment_ref"] = publish_path(directory)
    stage_file = directory / "request-stages.json"
    if stage_file.is_file():
        row["stage_ref"] = publish_path(stage_file)
        stages_rows(row, hardware, stage_file)
    row["rank_reason"] = eligibility(row)


def formal_rows():
    enriched = {}
    for analysis in sorted((ROOT / "experiments").glob("*/runs/*/analysis.json")):
        payload = document(analysis, {})
        if isinstance(payload, dict) and payload.get("result_path"):
            for p in payload.get("points", []):
                enriched[(Path(payload["result_path"]).name, p["point"])] = (analysis, payload, p)
    result, hardware = [], []
    four_gpu = four_gpu_data()
    roots = [ROOT / "results", ROOT.parent / "arch/Benchmark-study-dsv41-4b200-diagnostics/results"]
    for root in roots:
        for run in sorted(root.iterdir() if root.is_dir() else []):
            if not run.is_dir() or not UTC_ID.match(run.name):
                continue
            manifest = document(run / "manifest.json", {})
            planned = {p.get("point_dir"): p for p in manifest.get("points", [])}
            summary = run / "summary.csv"
            if summary.is_file():
                with summary.open(encoding="utf-8-sig", newline="") as f:
                    raw_rows = list(csv.DictReader(f))
            else:
                raw_rows = []
            actual_keys = {r.get("point_dir") for r in raw_rows}
            raw_rows.extend({"point_dir": key} for key in sorted(planned.keys() - actual_keys, key=str)
                            if key and (not summary.is_file() or not raw_rows or None not in actual_keys))
            for raw in raw_rows or [{}]:
                key = raw.get("point_dir")
                path, rich, point = enriched.get((run.name, key), (None, {}, {}))
                stage_file = path.with_name("request-stages.json") if path else None
                if stage_file and not stage_file.is_file():
                    stage_file = None
                row = standard_point(root, run, raw, manifest, planned.get(key, {}),
                                     rich.get("deployment"), point.get("observer") or {}, stage_file)
                if point:
                    agg = (point.get("formal_records") or {}).get("aggregate") or {}
                    tokens = agg.get("tokens") or {}
                    if numeric(tokens.get("output")) is not None:
                        row["output_token_count"] = tokens["output"]
                        row["output_token_count_source"] = "server_usage"
                    row["unique_source_roots"] = (agg.get("coverage") or {}).get("unique_source_roots")
                    row["experiment_ref"] = publish_path(path)
                    stats_rows(row, hardware, point.get("observer") or {}, publish_path(path))
                    stages_rows(row, hardware, stage_file)
                if run.name in four_gpu and row["scenario"] == "P03":
                    apply_four_gpu(row, four_gpu[run.name], hardware)
                result.append(row)
    return result, hardware

def scalar_stats(value):
    if isinstance(value, dict):
        for stat in STATS + ["value"]:
            number = numeric(value.get(stat))
            if number is not None:
                yield stat, number
    elif isinstance(value, (int, float)):
        number = numeric(value)
        if number is not None:
            yield "value", number


def safe_segment(value):
    return isinstance(value, str) and bool(re.fullmatch(r"[\w.+ -]{1,64}", value))


def summarize_special(value, path=(), depth=0):
    """Select known aggregate metrics. Never descend into request-level arrays."""
    if depth > 8:
        return
    if isinstance(value, dict):
        if set(value) & {"request_id", "x_request_id", "payload_sha256", "output_sha256", "source_trace_id", "messages"}:
            return
        for name, part in value.items():
            if name in SKIP or not safe_segment(name):
                continue
            if name in METRICS:
                for stat, number in scalar_stats(part):
                    yield (*path, name), stat, number
                if isinstance(part, list) and len(part) == 4 and name.endswith("_p50_p90_p95_p99"):
                    for stat, item in zip(("p50", "p90", "p95", "p99"), part):
                        if numeric(item) is not None:
                            yield (*path, name), stat, numeric(item)
            dynamic_parent = path and (path[-1] in CONTAINERS or path[-1].startswith("#"))
            if name in CONTAINERS or (dynamic_parent and isinstance(part, dict)):
                yield from summarize_special(part, (*path, name), depth + 1)
    elif isinstance(value, list) and len(value) <= 100:
        for index, part in enumerate(value, 1):
            if isinstance(part, dict):
                yield from summarize_special(part, (*path, f"#{index}"), depth + 1)


def scalar_metadata(data):
    if not isinstance(data, dict):
        return {}
    result = {}
    for k in ("model", "arm", "bucket", "l3", "shape", "phase", "stage", "expected_tier",
              "concurrency", "repeat", "draft_length", "cache_clear_status", "status", "sla"):
        v = public_label(data.get(k))
        if v != "":
            result[k] = v
    return result


def specialist_data():
    metrics, inventory = [], []
    covered = set()

    def collect(path, run, family, value=None, timestamp=None, time_source=None, section=""):
        if value is None:
            value = document(path)
        source = publish_path(path)
        if not source:
            return
        covered.add(path)
        fallback, provenance = fallback_time(path, run)
        if isinstance(value, dict):
            nested = value.get("summary") or {}
            if isinstance(nested, dict) and ns_time(nested.get("steady_start_ns")):
                timestamp, time_source = ns_time(nested["steady_start_ns"]), "steady_start_ns"
        record = {"family": family, "experiment_id": run, "source_ref": source,
                  "time_cst": timestamp or fallback, "time_source": time_source or provenance}
        metadata = scalar_metadata(value)
        emitted = 0
        # Some specialist reports store variants as the root object.
        if isinstance(value, dict) and not any(k in CONTAINERS for k in value):
            direct_metrics = list(summarize_special(value))
            if not direct_metrics and any(isinstance(v, dict) for v in value.values()):
                value = {"results": value}
        for names, stat, number in summarize_special(value):
            metrics.append({**record, **metadata, "section": section, "metric": "/".join(names),
                            "stat": stat, "value": number})
            emitted += 1
        inventory.append({**record, **metadata, "section": section, "numeric_rows": emitted,
                          "index_status": "aggregated" if emitted else "indexed"})

    for name in ("speed-spec", "speed-spec-draft"):
        root = ROOT / "results" / name
        state = document(root / "state.json", {})
        for key, data in (state.get("points") or {}).items():
            point = root / key
            point_file = point / "point.json"
            if point_file.is_file():
                collect(point_file, key, name)
            else:
                collect(root / "state.json", key, name, data)
            for attempt in data.get("attempts", []):
                if isinstance(attempt, str) and re.fullmatch(r"attempt-\d+", attempt):
                    attempt_dir = point / attempt
                    if attempt_dir.is_dir():
                        # Record each attempt without opening request payloads.
                        collect(attempt_dir, key, name, {}, section=attempt)
            for filename in ("hardware.json", "steps.json"):
                extra = point / filename
                if extra.is_file():
                    collect(extra, key, name)
        for filename in ("hardware.json", "speedup.json", "draft-sweep.json"):
            extra = root / filename
            if extra.is_file():
                collect(extra, name, name)

    glm = ROOT / "experiments/glm-53-flash-7b200"
    glm_index = glm / "evidence/run-index.json"
    for run in document(glm_index, []):
        run_id = run["run"]
        record = {"model": "GLM-5.3-Flash", "shape": run.get("shape", "")}
        for p in run.get("points", []):
            summary_file = "fixed/summary.json" if (glm / "runs" / run_id / "fixed/summary.json").is_file() else "observer-status.json"
            if not (glm / "runs" / run_id / summary_file).is_file():
                continue
            start = ns_time(p.get("start_ns"))
            collect(glm / "runs" / run_id / summary_file, run_id, "glm-special",
                    {**record, **p}, timestamp=start, time_source="start_ns" if start else None,
                    section=p.get("experiment", ""))
        for idx, p in enumerate(run.get("prefix", []), 1):
            collect(glm / "runs" / run_id / "prefix/summary.json", run_id, "glm-prefix",
                    {**record, **p}, section=f"probe-{idx}")

    filenames = re.compile(
        r"(?:[\w.-]*?(?:summary|results|readout|comparison|verification|verdict|analysis|closure|statistics)"
        r"(?:[-_.][\w.-]+)?|smoke|capacity|native-run|request-stages|benchmark-closures)\.json\Z"
    )
    locations = [
        (ROOT / "experiments", "experiment"), (ROOT / "results/comparisons", "comparison"),
        (ROOT / "results/reviews", "review"), (ROOT.parent / "arch/Benchmark/results", "legacy"),
        (Path("/mnt/data/models/.cqzs-benchmark-runs"), "model-runs"),
    ]
    keep = {"results", "runs", "evidence", "diagnostics", "benchmark", "probe", "seed", "reset",
            "compare", "fixed", "prefix", "reporting", "tuning"}
    omit = {"datasets", "dataset", "cache", "tokenizer", "node_modules", "server-logs", "logs",
            "benchmark-src", "artifacts", "venv", "site-packages", "profile", "sources", "data"}

    def walk(folder, family, depth=0, evidence_run=""):
        if depth > 5:
            return
        for path in sorted(folder.iterdir()):
            if path.name.startswith((".", "__")) or path.is_symlink():
                continue
            if path.is_dir() and path.name not in omit:
                derived = path.name if (depth == 0 or UTC_ID.search(path.name) or LOCAL_ID.search(path.name)) else evidence_run
                is_parent = path.name in keep or depth == 0
                if not is_parent and depth == 1 and family == "experiment" and not derived:
                    continue
                if depth == 0 and family != "experiment":
                    collect(path, path.name, family, {}, section="run_directory")
                if family == "experiment" and (folder.name in {"runs", "diagnostics"} or UTC_ID.search(path.name)):
                    collect(path, path.name, family, {}, section="run_directory")
                walk(path, family, depth + 1, derived)
            elif path.is_file() and path not in covered and filenames.fullmatch(path.name):
                run_id = evidence_run or path.parent.name
                if path.stat().st_size > 4_000_000:
                    collect(path, run_id, family, {}, section="large_summary")
                    continue
                try:
                    collect(path, run_id, family)
                except (OSError, json.JSONDecodeError):
                    collect(path, run_id, family, {}, section="unreadable_summary")
            elif family in {"legacy", "experiment", "comparison"} and path.is_file() and path.name in {
                "summary.csv", "comparison.csv"
            }:
                with path.open(encoding="utf-8-sig", newline="") as f:
                    for i, old in enumerate(csv.DictReader(f), 1):
                        permitted = {key: numeric(v) for key, v in old.items()
                                     if key in METRICS and numeric(v) is not None}
                        collect(path, evidence_run or path.parent.name, family,
                                {**scalar_metadata(old), **permitted}, section=f"row-{i}")

    for path, family in locations:
        if path.is_dir():
            walk(path, family)
    return metrics, inventory


def optimization_notes():
    path = Path(__file__).with_name("optimization-notes.csv")
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != ["configuration_id", "optimization_note"]:
            raise ValueError(f"Unexpected optimization notes columns: {path}")
        notes = {}
        for line, row in enumerate(reader, 2):
            identifier = row["configuration_id"]
            note = row["optimization_note"]
            if None in row or not identifier or not re.fullmatch(r"[0-9a-f]{16}", identifier):
                raise ValueError(f"Invalid configuration ID in {path.name}:{line}")
            if identifier in notes:
                raise ValueError(f"Duplicate configuration ID in {path.name}:{line}")
            if not note or not public_label(note.strip()):
                raise ValueError(f"Invalid public note in {path.name}:{line}")
            notes[identifier] = note.strip()
    return notes


def rank(rows):
    groups = defaultdict(list)
    for row in rows:
        if row["scenario"] in ("P01", "P02", "P03"):
            groups[(row["protocol_id"], row["configuration_id"], row["scenario"])].append(row)
    ranked = []
    baseline_lookup = defaultdict(list)
    for item in rows:
        if item["rank_reason"] == "eligible" and item["campaign_id"] and item["case_id"]:
            key = (item["protocol_id"], item["campaign_id"], item["case_id"], item["concurrency"])
            baseline_lookup[key].append(item)
    for (protocol, variant, scenario), candidates in groups.items():
        eligible = [r for r in candidates if r["rank_reason"] == "eligible"]
        best = max(eligible, key=lambda r: r["output_tpm"], default=None)
        context = best or candidates[-1]
        campaigns = defaultdict(list)
        for r in candidates:
            if r["campaign_id"] and r["case_id"]:
                campaigns[(r["campaign_id"], r["case_id"], r["concurrency"])].append(r)
        confirmed = []
        for (campaign, case, concurrency), trials in campaigns.items():
            # A failed attempt remains evidence and cannot be replaced by a passing retry.
            if len(trials) != 3 or any(r["rank_reason"] != "eligible" for r in trials):
                continue
            if {r["trial"] for r in trials} != {1, 2, 3} or any(r["planned_trials"] != 3 for r in trials):
                continue
            dataset_keys = {(r["dataset_identity"], r["warmup_dataset_sha256"]) for r in trials}
            if len(dataset_keys) != 1 or not all(r["dataset_identity"] for r in trials):
                continue
            tpms = [r["output_tpm"] for r in trials]
            confirmed.append((median(tpms), min(tpms), max(tpms), concurrency, campaign,
                              " ".join(r["row_id"] for r in sorted(trials, key=lambda r: r["trial"]))))
        stable = max(confirmed, default=("", "", "", "", "", ""))
        entry = {k: context[k] for k in ("model", "scenario", "load_mode", "configuration", "gpu_count",
                                         "gpu_scope", "spec_mode", "spec_config_acceptance_length")}
        row = dict(entry, protocol_id=protocol, configuration_id=variant,
                   eligible_points=len(eligible), attempted_points=len(candidates),
                   tested_c=" ".join(str(int(c)) for c in sorted({r["concurrency"] for r in candidates if r["concurrency"]})),
                   qualified_c=" ".join(str(int(c)) for c in sorted({r["concurrency"] for r in eligible if r["concurrency"]})),
                   confirmed_tpm=stable[0], confirmed_min_tpm=stable[1], confirmed_max_tpm=stable[2],
                   confirmed_c=stable[3], campaign_id=stable[4], confirmed_rows=stable[5],
                   reasons=" ".join(sorted({r["rank_reason"] for r in candidates})))
        for source_key, output_key in (
            ("output_tpm", "best_output_tpm"), ("concurrency", "best_c"), ("start_cst", "best_start_cst"),
            ("row_id", "best_row"), ("ttft_p99_ms", "ttft_p99_ms"), ("tpot_p99_ms", "tpot_p99_ms"),
        ):
            row[output_key] = best[source_key] if best else ""
        if best and best["baseline_case_id"] and best["campaign_id"]:
            key = (protocol, best["campaign_id"], best["baseline_case_id"], best["concurrency"])
            matches = [b for b in baseline_lookup[key] if
                       b["dataset_identity"] and b["dataset_identity"] == best["dataset_identity"]
                       and b["warmup_dataset_sha256"] == best["warmup_dataset_sha256"]
                       and b["trial"] == best["trial"]
                       and b["configuration_id"] != best["configuration_id"]]
            if len(matches) == 1:
                base = matches[0]
                row["same_c_baseline_row"] = base["row_id"]
                row["same_c_baseline_tpm"] = base["output_tpm"]
                row["same_c_output_delta_percent"] = (best["output_tpm"] / base["output_tpm"] - 1) * 100
        ranked.append(row)
    return sorted(ranked, key=lambda r: (r["model"], r["scenario"], r["gpu_count"] or 0, r["load_mode"],
                                         -(r["best_output_tpm"] or 0), r["configuration"], r["protocol_id"]))


def show(value, decimal=0):
    return f"{value:,.{decimal}f}" if isinstance(value, (int, float)) else "—"


def md(value):
    return str(value or "—").replace("|", "&#124;").replace("<", "&lt;").replace(">", "&gt;")


def markdown(rows, points, specialists, hardware, inventory, published_through):
    counts = Counter(p["rank_reason"] for p in points)
    lines = ["# Benchmark 性能总表", "",
             "按同一测量协议中的每种方案列出满足 SLA 的最高实测输出 TPM。"
             "用最佳测点的运行 ID 在分表中查到测试时间、TTFT/TPOT 和服务器原始记录。", "",
             f"数据截至 {published_through}（北京时间，含证据文件时间）。正式分表 {len(points)} 行，"
             f"其中 {counts['eligible']} 行可用于排名。专项聚合 {len(specialists)} 项，"
             f"硬件与阶段 {len(hardware)} 项，专项证据索引 {len(inventory)} 项。", "",
             "| 数据 | 内容 |", "| --- | --- |",
             "| [总表 CSV](leaderboard.csv) | 每个协议、配置和场景下的最佳档、三轮确认、失败原因和证据主键 |",
             "| [正式测点](measurements.csv) | 每档每次尝试的时间、状态、六项延迟、输入/输出 TPM、请求对账、实测接受长度 |",
             "| [阶段与硬件](hardware.csv) | 角色、卡号或 rank、采样窗、统计分位数、证据定位 |",
             "| [专项数据](specialists.csv) · [证据索引](evidence-index.csv) | SPEED-Bench、缓存、有限回放、诊断及历史归档 |",
             "| [手填优化备注](optimization-notes.csv) | 用总表 CSV 的 configuration_id 填写本次改动，汇总时自动带入 |",
             "| [统计口径、复跑与历史对照](methodology.md) | 用相同协议测试一个新方案并更新总表 |", "",
             "## 最高达标输出 TPM", "",
             "以下列出有达标点的配置。协议指纹相同的行可核对基线后计算收益。"
             "同一模型的 900 秒和 3,600 秒发流分别展示。"
             "三轮确认取预登记三次均通过的 TPM 中位数，三轮状态详见 CSV。", "",
             "| 模型 | 场景 | B200 | 方案 | 优化备注 | 协议 | 达标 C | 最佳 C | 输出 TPM | TTFT P99 s | TPOT P99 ms | 三轮中位 TPM | 正式开始（北京） / Run ID |",
             "| --- | --- | ---: | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    by_key = {p["row_id"]: p for p in points}
    for r in rows:
        if not r["best_row"]:
            continue
        p = by_key[r["best_row"]]
        lines.append("| " + " | ".join(map(md, (
            r["model"], r["load_mode"] if r["scenario"] == "P03" else r["scenario"], r["gpu_count"],
            r["configuration"], r["optimization_note"], r["protocol_id"][:8], r["qualified_c"], int(r["best_c"]),
            show(r["best_output_tpm"]), show(r["ttft_p99_ms"] / 1000, 2),
            show(r["tpot_p99_ms"], 2), show(r["confirmed_tpm"]),
            f"{p['start_cst'][:19].replace('T', ' ')} / `{p['run_id']}`"))) + " |")
    lines.extend(["", "GPU 布局、验证条件或采样缺失的测点都列在正式分表。下面按未入榜原因汇总。", "",
                  "| 原因 | 测点数 |", "| --- | ---: |"])
    lines.extend(f"| `{k}` | {v} |" for k, v in sorted(counts.items()) if k != "eligible")
    return "\n".join(lines) + "\n"


def csv_write(path, rows, lead):
    extra = sorted({key for row in rows for key in row} - set(lead))
    with path.open("w", newline="", encoding="utf-8-sig") as out:
        writer = csv.DictWriter(out, fieldnames=lead + extra)
        writer.writeheader()
        for row in rows:
            # Neutralize formula syntax in optional text originating in manifests.
            writer.writerow({key: ("'" + value if isinstance(value, str) and value.startswith(("=", "+", "-", "@"))
                                   else value) for key, value in row.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    points, hardware = formal_rows()
    specialists, inventory = specialist_data()
    ranks = rank(points)
    notes = optimization_notes()
    for row in ranks:
        row["optimization_note"] = notes.get(row["configuration_id"], "")
    keys = [p["row_id"] for p in points]
    if len(set(keys)) != len(keys):
        raise ValueError(f"Duplicate measurement IDs: {Counter(keys).most_common(3)}")
    if not points or not specialists or not ranks:
        raise ValueError("Input roots or benchmark summaries are missing")
    date = max([row["start_cst"][:10] for row in points]
               + [row["time_cst"][:10] for row in inventory])
    output = args.output.resolve()
    output.mkdir(exist_ok=True, parents=True)
    files = {
        "leaderboard.csv": (ranks, "model scenario load_mode gpu_count configuration optimization_note best_output_tpm best_c confirmed_tpm same_c_output_delta_percent same_c_baseline_row protocol_id configuration_id"),
        "measurements.csv": (points, "row_id run_id point repeat attempt start_cst end_cst time_source model scenario concurrency configuration status validity sla_status rank_reason output_tpm"),
        "hardware.csv": (hardware, "row_id role device window metric samples mean p90 p99 max source_ref"),
        "specialists.csv": (specialists, "experiment_id family section time_cst time_source metric stat value source_ref"),
        "evidence-index.csv": (inventory, "experiment_id family section time_cst time_source index_status numeric_rows source_ref"),
    }
    with tempfile.TemporaryDirectory(prefix=TEMPDIR, dir=output.parent) as temp:
        stage = Path(temp)
        for name, (rows, lead) in files.items():
            csv_write(stage / name, rows, lead.split())
        (stage / "README.md").write_text(
            markdown(ranks, points, specialists, hardware, inventory, date), encoding="utf-8")
        for file in sorted(stage.iterdir()):
            file.replace(output / file.name)
    print(f"{len(points)} standard points, {len(ranks)} variants, {len(hardware)} hardware/stage metrics, "
          f"{len(specialists)} specialist metrics, {len(inventory)} specialist sources")


if __name__ == "__main__":
    main()
