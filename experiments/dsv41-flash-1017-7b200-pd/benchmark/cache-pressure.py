#!/usr/bin/env python3
"""Seed deterministic HiCache prefixes and prove the tier used on a replay."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import time
from urllib.request import Request, urlopen
from uuid import uuid4

from prometheus_client.parser import text_string_to_metric_families
from tokenizers import Tokenizer

from observe import read_block_stats


MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
GIB = 1024 ** 3
EFFECTIVE = "sglang:prefill_effective_tokens_total"
PREFETCHED = "sglang:prefetched_tokens_total"
BACKUP = "sglang:backuped_tokens_total"
QUERY_HIT = "sglang:storage_prefetch_hit_tokens_total"
MODES = ("input", "device_hit", "host_hit", "storage_hit")
TOKEN_RECONCILIATION_SLOP = 64
GAUGES = {"sglang:hicache_host_used_tokens", "sglang:hicache_host_total_tokens"}
COUNTERS = {EFFECTIVE, PREFETCHED, BACKUP, QUERY_HIT,
            "sglang:storage_prefetch_unfulfilled_tokens_total"}


def digest(value):
    return hashlib.sha256(value).hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def prompt_for(tokenizer, namespace, group, index, tokens):
    key = digest(f"{namespace}/{group}/{index}".encode())
    prefix = f"Record {key}\nSummarize the synthetic records briefly.\n"
    lines = (f"Record {n}: {digest(f'{key}/{n}'.encode())}\n" for n in range(tokens // 16 + 64))
    ids = tokenizer.encode(prefix + "".join(lines), add_special_tokens=False).ids
    if len(ids) < tokens:
        raise ValueError(f"Tokenizer produced only {len(ids)} of {tokens} required tokens")
    expected = ids[:tokens]
    prompt = tokenizer.decode(expected, skip_special_tokens=False)
    if tokenizer.encode(prompt, add_special_tokens=False).ids != expected:
        raise ValueError("Prompt token IDs changed when decoded and re-encoded")
    return prompt, {"group": group, "index": index, "tokens": tokens,
                    "prompt_sha256": digest(prompt.encode()), "first_page_sha256": digest(str(expected[:64]).encode())}


def with_suffix(tokenizer, namespace, group, index, prompt, item, suffix_tokens):
    suffix, _ = prompt_for(tokenizer, namespace + "/probe-suffix", group, index, suffix_tokens)
    base_ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    for separator in ("\n\n", "\n", " ", ""):
        extended = prompt + separator + suffix
        ids = tokenizer.encode(extended, add_special_tokens=False).ids
        if ids[:len(base_ids)] == base_ids and len(ids) > len(base_ids):
            return extended, item | {"tokens": len(ids), "shared_prefix_tokens": len(base_ids),
                                     "prompt_sha256": digest(extended.encode())}
    raise ValueError("Probe suffix changed the encoded token IDs of the seed prefix")


def remaining(deadline, maximum):
    seconds = min(maximum, deadline - time.monotonic())
    if seconds <= 0:
        raise TimeoutError("Stage time budget exhausted")
    return seconds


def stream(args, prompt, item, deadline):
    request_id = uuid4().hex
    body = {
        "model": args.model, "messages": [{"role": "user", "content": prompt}],
        "temperature": 0, "seed": 261126, "stream": True,
        "stream_options": {"include_usage": True}, "max_tokens": 2, "min_tokens": 2,
        "ignore_eos": True, "chat_template_kwargs": {"thinking": False},
        "return_cached_tokens_details": True,
    }
    request = Request(args.router.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(),
                      {"Content-Type": "application/json", "x-correlation-id": request_id})
    start = time.monotonic()
    start_utc = time.time_ns()
    usage = details = finish = response_id = first_token = None
    done = False
    with urlopen(request, timeout=remaining(deadline, args.request_timeout)) as response:
        for line in response:
            remaining(deadline, args.request_timeout)
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                done = True
                break
            event = json.loads(payload)
            if error := event.get("error"):
                raise RuntimeError(f"Request {request_id} failed: {error}")
            usage = event.get("usage") or usage
            details = (event.get("sglext") or {}).get("cached_tokens_details") or details
            response_id = event.get("id") or response_id
            for choice in event.get("choices", []):
                finish = choice.get("finish_reason") or finish
                delta = choice.get("delta") or {}
                if first_token is None and (delta.get("content") or delta.get("reasoning_content")):
                    first_token = time.monotonic()
    if not (done and usage and finish):
        raise RuntimeError(f"Incomplete SSE response {request_id}")
    if not item["tokens"] <= usage["prompt_tokens"] <= item["tokens"] + 128:
        raise RuntimeError(f"Observed prompt token count is outside the expected template range: {usage}")
    return item | {
        "request_id": request_id, "response_id": response_id, "request_start_utc_ns": start_utc,
        "request_end_utc_ns": time.time_ns(), "ttft_seconds": first_token - start if first_token else None,
        "wall_seconds": time.monotonic() - start, "usage": usage,
        "cached_tokens_details": details, "finish_reason": finish,
    }


def storage_state(directory, devices):
    state = {"file_store": None, "block_devices": {}}
    if directory:
        files = allocated = length = 0
        with os.scandir(directory) as entries:
            for entry in entries:
                if entry.name.endswith(".bin") and entry.is_file(follow_symlinks=False):
                    metadata = entry.stat(follow_symlinks=False)
                    files += 1
                    length += metadata.st_size
                    allocated += metadata.st_blocks * 512
        fs = os.statvfs(directory)
        dev = directory.stat().st_dev
        state["file_store"] = {"path": str(directory), "files": files, "file_bytes": length,
                               "allocated_bytes": allocated, "free_bytes": fs.f_bavail * fs.f_frsize,
                               "filesystem_device": f"{os.major(dev)}:{os.minor(dev)}"}
    state["block_devices"] = {device: read_block_stats(device) for device in devices}
    return state


def drop_file_pages(directory, deadline):
    """Flush and advise away just the dedicated file store's page cache."""
    count = size = 0
    started = time.monotonic()
    dir_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with os.scandir(dir_fd) as entries:
            for entry in entries:
                if not entry.name.endswith(".bin") or not entry.is_file(follow_symlinks=False):
                    continue
                remaining(deadline, 1)
                fd = os.open(entry.name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=dir_fd)
                try:
                    metadata = os.fstat(fd)
                    if not stat.S_ISREG(metadata.st_mode):
                        raise RuntimeError(f"Cache page is no longer a regular file: {entry.name}")
                    os.fsync(fd)
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    count += 1
                    size += metadata.st_size
                finally:
                    os.close(fd)
    finally:
        os.close(dir_fd)
    return {"files_advised": count, "file_bytes_advised": size, "seconds": time.monotonic() - started}


def snapshot(args, output, name, deadline):
    with urlopen(args.metrics_url, timeout=remaining(deadline, 10)) as response:
        raw = response.read().decode()
    (output / f"{name}.prom").write_text(raw, encoding="utf-8")
    samples = {}
    for family in text_string_to_metric_families(raw):
        for sample in family.samples:
            if sample.name in COUNTERS | GAUGES and math.isfinite(sample.value):
                samples[sample.name, tuple(sorted(sample.labels.items()))] = sample.value
    return {"samples": samples, "storage": storage_state(args.storage_dir, args.block_device), "utc_ns": time.time_ns()}


def diff(before, after):
    totals = defaultdict(float)
    deltas = []
    for key, value in after["samples"].items():
        name, labels = key
        if name not in COUNTERS:
            continue
        prior = before["samples"].get(key, 0)
        if value < prior:
            raise RuntimeError(f"Prefill counter reset during the stage: {name} {dict(labels)}")
        sample_delta = value - prior
        mode = dict(labels).get("mode")
        totals[f"{name}/{mode}" if mode else name] += sample_delta
        deltas.append({"metric": name, "labels": dict(labels), "delta": sample_delta})
    lost = {key for key in before["samples"] if key[0] in COUNTERS} - after["samples"].keys()
    if lost:
        raise RuntimeError("Prefill counter series disappeared during the stage")
    disk = {}
    for device, values in after["storage"]["block_devices"].items():
        disk[device] = {key: value - before["storage"]["block_devices"][device][key]
                        for key, value in values.items()}
    return {"totals_across_series": dict(totals), "series": deltas,
            "block_device_delta": disk, "file_store_before": before["storage"]["file_store"],
            "file_store_after": after["storage"]["file_store"],
            "before_utc_ns": before["utc_ns"], "after_utc_ns": after["utc_ns"]}


def check_space(args, state):
    if (files := state["file_store"]) is None:
        return
    if files["allocated_bytes"] > args.disk_budget_gib * GIB:
        raise RuntimeError("File-store allocation exceeded the stage disk budget")
    if files["free_bytes"] < args.min_free_gib * GIB:
        raise RuntimeError("File-store filesystem is below the configured free-space floor")


def cache_counts(record):
    details = record["cached_tokens_details"] or {}
    return {tier: int(details.get(tier) or 0) for tier in ("device", "host", "storage")}


def total_cached(record):
    reported = (record["usage"].get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    return max(reported, sum(cache_counts(record).values()))


def coherent_usage(records, evidence):
    """Reconcile isolated Prefill counter windows with gateway prompt Usage."""
    totals = evidence["totals_across_series"]
    modes = {mode: totals.get(f"{EFFECTIVE}/{mode}") for mode in MODES}
    if any(tokens is None for tokens in modes.values()):
        return False
    allowance = TOKEN_RECONCILIATION_SLOP * len(records)
    observed_prompt = sum(record["usage"]["prompt_tokens"] for record in records)
    observed_cached = sum(total_cached(record) for record in records)
    return (abs(sum(modes.values()) - observed_prompt) <= allowance
            and abs(sum(modes[mode] for mode in MODES[1:]) - observed_cached) <= allowance)


def gateway_request_evidence(args, before, record, index, deadline):
    """Wait briefly for this sequential request's metrics to reach Prefill."""
    until = min(deadline, time.monotonic() + args.settle_seconds)
    while True:
        after = snapshot(args, args.output, f"request-{index:02d}-after", deadline)
        evidence = diff(before, after)
        storage = evidence["totals_across_series"].get(f"{EFFECTIVE}/storage_hit")
        if (storage is not None and storage >= args.min_hit_tokens) or time.monotonic() >= until:
            evidence["coherent_prompt_and_cache_counts"] = coherent_usage([record], evidence)
            return evidence
        time.sleep(min(0.5, remaining(deadline, 0.5)))


def verify_cold_control(args, config):
    control = json.loads((args.cold_control_run / "summary.json").read_text(encoding="utf-8"))
    if control["status"] != "pass" or control["stage"] != "probe" or control["expected_tier"] != "cold":
        raise ValueError("The comparison requires a passing cold probe")
    control_seed = json.loads((Path(control["seed_run"]) / "summary.json").read_text(encoding="utf-8"))
    if control_seed["status"] != "pass" or control_seed["stage"] != "seed" or control_seed["expected_tier"] != "l2":
        raise ValueError("The cold probe must be seeded in the L2 arm")
    for key in ("namespace", "tokens", "hot_count", "model", "tokenizer_sha256", "probe_suffix_tokens"):
        if config.get(key, 0) != control["configuration"].get(key, 0):
            raise ValueError(f"Cold control and L3 probe mismatch: {key}")
    if control["router"] != args.router or control["prefill_metrics_url"] != args.metrics_url:
        raise ValueError("Cold control and L3 probe must use the same endpoint URLs")
    totals = control["evidence"]["totals_across_series"]
    if (totals.get(f"{EFFECTIVE}/storage_hit") != 0 or totals.get(PREFETCHED, 0) != 0
            or not coherent_usage(control["requests"], control["evidence"])
            or any(total_cached(record) > args.cold_max_tokens for record in control["requests"])):
        raise ValueError("The cold probe did not reconcile to isolated cold Prefill traffic")
    return control


def evaluate(args, records, evidence):
    counts = [cache_counts(record) for record in records]
    totals = evidence["totals_across_series"]
    l3_effective = totals.get(f"{EFFECTIVE}/storage_hit")
    host_effective = totals.get(f"{EFFECTIVE}/host_hit")
    fetched = totals.get(PREFETCHED, 0)
    no_l3 = l3_effective == 0 and fetched == 0 and all(item["storage"] == 0 for item in counts)
    if args.stage == "seed":
        cold = all(total_cached(record) <= args.cold_max_tokens for record in records)
        if args.expect == "l2":
            return {"cold_seed_requests": cold, "no_l3_hits": no_l3}
        before, after = evidence["file_store_before"], evidence["file_store_after"]
        return {"cold_seed_requests": cold, "l3_backup_counter": totals.get(BACKUP, 0) > 0,
                "file_growth": after["files"] > before["files"] and after["allocated_bytes"] > before["allocated_bytes"]}
    if args.expect == "l3":
        checks = {"prefill_l3_effective_counter": l3_effective is not None and l3_effective > 0,
                  "prefill_l3_transfer_counter": fetched > 0,
                  "persistent_file_store": evidence["file_store_before"]["files"] > 0}
        if args.gateway_aggregate_tier:
            deltas = [record["prefill_window"]["totals_across_series"].get(f"{EFFECTIVE}/storage_hit", 0)
                      for record in records]
            reported = [(record["usage"].get("prompt_tokens_details") or {}).get("cached_tokens")
                        for record in records]
            checks.update(
                per_request_gateway_cache_floor=all(value is not None and value >= args.min_hit_tokens
                                                    for value in reported),
                sequential_prefill_storage_floor=all(value >= args.min_hit_tokens for value in deltas),
                sequential_windows_match_gateway_usage=all(record["prefill_window"]["coherent_prompt_and_cache_counts"]
                                                           for record in records),
                whole_stage_matches_gateway_usage=coherent_usage(records, evidence),
                l3_storage_totals_reconcile=(l3_effective is not None
                                              and abs(l3_effective - sum(deltas)) <= TOKEN_RECONCILIATION_SLOP
                                              and fetched + TOKEN_RECONCILIATION_SLOP >= l3_effective),
            )
        else:
            checks["per_request_l3_hit"] = all(item["storage"] >= args.min_hit_tokens for item in counts)
        if args.require_block_read:
            checks["positive_block_read"] = any(device["read_bytes"] > 0
                                                for device in evidence["block_device_delta"].values())
        return checks
    if args.expect == "l2":
        return {"per_request_l2_hit": all(item["host"] >= args.min_hit_tokens for item in counts),
                "prefill_l2_effective_counter": host_effective is not None and host_effective > 0,
                "no_l3_hits": no_l3}
    if args.expect == "local":
        return {"per_request_l1_or_l2_hit": all(item["device"] + item["host"] >= args.min_hit_tokens for item in counts),
                "no_l3_hits": no_l3}
    return {"cold_requests": all(total_cached(record) <= args.cold_max_tokens for record in records),
            "no_l3_hits": no_l3}


def run(args):
    tokenizer_sha = digest(args.tokenizer.read_bytes())
    config = {"namespace": args.namespace, "tokens": args.tokens, "hot_count": args.hot_count,
              "fill_count": args.fill_count, "model": args.model, "tokenizer_sha256": tokenizer_sha}
    if args.probe_suffix_tokens:
        config["probe_suffix_tokens"] = args.probe_suffix_tokens
    source = None
    if args.seed_run:
        source = json.loads((args.seed_run / "summary.json").read_text(encoding="utf-8"))
        if source["status"] != "pass" or source["stage"] != "seed":
            raise ValueError("Probe requires a passing seed stage")
        for key in ("namespace", "tokens", "hot_count", "model", "tokenizer_sha256"):
            if config[key] != source["configuration"][key]:
                raise ValueError(f"Seed and probe mismatch: {key}")
        if args.expect == "l3" and source["expected_tier"] != "l3":
            raise ValueError("An L3 probe requires a passing L3 seed")
        if args.expect == "l3" and source["evidence"]["file_store_after"]["path"] != str(args.storage_dir):
            raise ValueError("L3 probe must use the same file store as its seed")
        if args.drop_file_page_cache and source["evidence"]["file_store_before"]["files"] != 0:
            raise ValueError("File-page eviction requires a dedicated store that was empty before the seed")
    count = args.hot_count + args.fill_count
    cold = verify_cold_control(args, config) if args.gateway_aggregate_tier else None
    if (args.tokens + args.probe_suffix_tokens + 128) * count > args.input_token_budget:
        raise ValueError("Configured requests and template allowance exceed the input token budget")
    args.output.mkdir(parents=True, exist_ok=False)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    report = {"status": "incomplete", "stage": args.stage, "expected_tier": args.expect,
              "configuration": config, "router": args.router, "prefill_metrics_url": args.metrics_url,
              "seed_run": str(args.seed_run.resolve()) if source else None,
              "proof_mode": "gateway_usage_and_sequential_prefill_metrics" if cold else "request_tier_extension",
              "cold_control_run": str(args.cold_control_run.resolve()) if cold else None,
              "isolation_confirmed_by_operator": args.isolated,
              "limits": {"stage_seconds": args.stage_seconds, "request_timeout": args.request_timeout,
                         "input_token_budget": args.input_token_budget, "disk_budget_gib": args.disk_budget_gib,
                         "min_free_gib": args.min_free_gib, "settle_seconds": args.settle_seconds,
                         "require_block_read": args.require_block_read}, "requests": []}
    deadline = time.monotonic() + args.stage_seconds
    try:
        if args.drop_file_page_cache:
            check_space(args, storage_state(args.storage_dir, []))
            report["file_page_cache_advice"] = drop_file_pages(args.storage_dir, deadline)
        start_metrics = snapshot(args, args.output, "before", deadline)
        check_space(args, start_metrics["storage"])
        seen_pages = set()
        for index in range(count):
            group = "hot" if index < args.hot_count else "pressure"
            prompt, item = prompt_for(tokenizer, args.namespace, group, index, args.tokens)
            if item["first_page_sha256"] in seen_pages:
                raise ValueError("Synthetic prompts share an identical first page")
            seen_pages.add(item["first_page_sha256"])
            if source and item["prompt_sha256"] != source["requests"][index]["prompt_sha256"]:
                raise ValueError(f"Regenerated prompt {index} differs from the seed request")
            if args.probe_suffix_tokens:
                prompt, item = with_suffix(tokenizer, args.namespace, group, index, prompt, item, args.probe_suffix_tokens)
            if cold and item["prompt_sha256"] != cold["requests"][index]["prompt_sha256"]:
                raise ValueError(f"Regenerated prompt {index} differs from the cold control")
            per_request = snapshot(args, args.output, f"request-{index:02d}-before", deadline) if cold else None
            record = stream(args, prompt, item, deadline)
            if per_request:
                record["prefill_window"] = gateway_request_evidence(args, per_request, record, index, deadline)
            report["requests"].append(record)
            check_space(args, storage_state(args.storage_dir, []))
            write_json(args.output / "summary.json", report)
        if args.settle_seconds:
            time.sleep(remaining(deadline, args.settle_seconds))
        end_metrics = snapshot(args, args.output, "after", deadline)
        check_space(args, end_metrics["storage"])
        report["evidence"] = diff(start_metrics, end_metrics)
        report["requests_without_cache_tier_extension"] = sum(
            record["cached_tokens_details"] is None for record in report["requests"]
        )
        report["checks"] = evaluate(args, report["requests"], report["evidence"])
        report["status"] = "pass" if all(report["checks"].values()) else "inconclusive"
    except (OSError, ValueError, RuntimeError) as error:
        report["error"] = str(error)
    write_json(args.output / "summary.json", report)
    print(f"{report['status']} {args.stage}/{args.expect}. {args.output / 'summary.json'}")
    return 0 if report["status"] == "pass" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("seed", "probe"))
    parser.add_argument("--expect", required=True, choices=("l3", "l2", "local", "cold"))
    parser.add_argument("--namespace", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed-run", type=Path)
    parser.add_argument("--router", default="http://127.0.0.1:32300")
    parser.add_argument("--metrics-url", default="http://127.0.0.1:32301/metrics")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--tokenizer", type=Path, default=Path.home() / "Benchmark/tokenizer/tokenizer.json")
    parser.add_argument("--tokens", type=int, default=16384)
    parser.add_argument("--probe-suffix-tokens", type=int, default=0)
    parser.add_argument("--hot-count", type=int, default=2)
    parser.add_argument("--fill-count", type=int, default=0)
    parser.add_argument("--input-token-budget", type=int, default=65536)
    parser.add_argument("--min-hit-tokens", type=int, default=1024)
    parser.add_argument("--cold-max-tokens", type=int, default=64)
    parser.add_argument("--request-timeout", type=float, default=120)
    parser.add_argument("--stage-seconds", type=float, default=480)
    parser.add_argument("--settle-seconds", type=float, default=20)
    parser.add_argument("--storage-dir", type=Path)
    parser.add_argument("--block-device", action="append", default=[])
    parser.add_argument("--require-block-read", action="store_true")
    parser.add_argument("--drop-file-page-cache", action="store_true")
    parser.add_argument("--gateway-aggregate-tier", action="store_true")
    parser.add_argument("--isolated", action="store_true", help="confirm exclusive access during the probe and the cold control")
    parser.add_argument("--cold-control-run", type=Path)
    parser.add_argument("--disk-budget-gib", type=float, default=16)
    parser.add_argument("--min-free-gib", type=float, default=10)
    args = parser.parse_args()
    if args.stage == "seed" and (args.seed_run or args.expect not in {"l3", "l2"}):
        parser.error("Seed requires --expect l3 or l2")
    if args.stage == "probe" and (not args.seed_run or args.fill_count):
        parser.error("Probe requires --seed-run and replays only the hot prompts")
    if args.probe_suffix_tokens < 0 or (args.probe_suffix_tokens and args.stage != "probe"):
        parser.error("A nonnegative divergent suffix applies only to a probe")
    if args.expect == "l3" and not args.storage_dir:
        parser.error("L3 evidence requires the host --storage-dir")
    if args.require_block_read and (args.stage != "probe" or args.expect != "l3" or not args.block_device):
        parser.error("--require-block-read requires an L3 probe and at least one --block-device")
    if args.drop_file_page_cache and (args.stage != "probe" or args.expect != "l3"):
        parser.error("--drop-file-page-cache requires an L3 probe")
    if args.gateway_aggregate_tier and (args.stage != "probe" or args.expect != "l3"
                                        or not args.isolated or not args.cold_control_run):
        parser.error("--gateway-aggregate-tier requires an isolated L3 probe and --cold-control-run")
    if args.cold_control_run and not args.gateway_aggregate_tier:
        parser.error("--cold-control-run requires --gateway-aggregate-tier")
    if not (1 <= args.tokens <= 131072 and 1 <= args.hot_count <= 32 and 0 <= args.fill_count <= 256
            and 1 <= args.min_hit_tokens <= args.tokens and args.cold_max_tokens >= 0
            and args.input_token_budget > 0 and args.request_timeout > 0
            and args.stage_seconds > args.settle_seconds >= 0 and args.disk_budget_gib > 0 and args.min_free_gib >= 0):
        parser.error("Invalid request, token, time, or disk bounds")
    if any(Path(device).name != device or device in {".", ".."} for device in args.block_device):
        parser.error("Block devices must be simple sysfs names such as nvme0n1")
    if args.storage_dir:
        args.storage_dir = args.storage_dir.resolve(strict=True)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
