#!/usr/bin/env python3
"""Join vLLM scheduler samples to fixed client stream IDs on one host clock."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

from readout import read_jsonl


def group(path):
    by_id = defaultdict(dict)
    if path.is_file():
        for row in read_jsonl(path):
            name = row["event"]
            if name == "kv_fetch_stage":
                name += ":" + (row["stage"] or "cleared")
            by_id[row["request_id"]].setdefault(name, row)
    return by_id


def timestamp(events, event):
    return events.get(event, {}).get("unix_ns")


def milliseconds(begin, end):
    return round((end - begin) / 1e6, 3) if begin is not None and end is not None and end >= begin else None


def summarize(p_trace, d_trace, requests):
    pairs = []
    decoded = set()
    by_external_id = defaultdict(set)
    for request_id in d_trace:
        by_external_id[request_id].add(request_id)
        # vLLM appends an eight-hex engine suffix to this pinned router's SSE ID.
        # Accept only a unique exact external ID after removing that suffix.
        if request_id.startswith("cmpl-___prefill_addr_") and re.search(r"-[0-9a-f]{8}$", request_id):
            by_external_id[request_id[:-9]].add(request_id)
    for client in requests:
        candidates = set(filter(None, (client["stream_id"], client["server_request_id"], client["request_id"])))
        exact = {internal for candidate in candidates for internal in by_external_id.get(candidate, ())}
        if len(exact) != 1:
            continue
        d_id = exact.pop()
        decoded.add(d_id)
        d = d_trace[d_id]
        remote = d.get("admitted", {})
        p_id = remote.get("remote_request_id")
        p = p_trace.get(p_id, {})
        p_admitted = p.get("admitted", {})
        same_engine = p_admitted.get("engine_id") == remote.get("remote_engine_id")
        if not same_engine:
            p = {}
            p_admitted = {}
        p_submit, p_scheduled, p_first = (timestamp(p, key) for key in ("admitted", "scheduled", "first_engine_token"))
        d_begin, d_transfer, d_ready, d_scheduled, d_first, d_end = (timestamp(d, key) for key in (
            "admitted", "kv_fetch_stage:in_progress", "kv_fetch_stage:completed_waiting", "scheduled",
            "first_engine_token", "engine_finished"))
        pairs.append({
            "condition": client.get("probe_state", "fixed"),
            "client_ttf_ms": client["ttft_ms"], "client_tpot_ms": client["tpot_ms"],
            "p_dp_rank": p_admitted.get("dp_rank"), "p_engine_joined": bool(p),
            "client_to_p_admission_ms": milliseconds(client["start_unix_ns"], p_submit),
            "p_admission_to_schedule_ms": milliseconds(p_submit, p_scheduled),
            "p_schedule_to_first_engine_token_ms": milliseconds(p_scheduled, p_first),
            "p_first_engine_token_to_d_admission_ms": milliseconds(p_first, d_begin),
            "d_admission_to_kv_start_ms": milliseconds(d_begin, d_transfer),
            "d_scheduler_kv_inflight_ms": milliseconds(d_transfer, d_ready),
            "d_ready_to_schedule_ms": milliseconds(d_ready, d_scheduled),
            "d_schedule_to_first_engine_token_ms": milliseconds(d_scheduled, d_first),
            "d_first_engine_token_to_finish_ms": milliseconds(d_first, d_end),
            "d_local_cached_tokens": d.get("prefill_accounted", {}).get("local_cached_tokens"),
            "d_external_cached_tokens": d.get("prefill_accounted", {}).get("external_cached_tokens"),
        })
    return {"client_requests": len(requests), "p_scheduler_ids": len(p_trace), "d_scheduler_ids": len(d_trace),
            "client_decode_joins": len(decoded), "full_pd_joins": sum(item["p_engine_joined"] for item in pairs),
            "p_ranks_joined": sorted({item["p_dp_rank"] for item in pairs if item["p_dp_rank"] is not None}),
            "rows": pairs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace_dir", type=Path)
    parser.add_argument("client_run", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    paths = list(args.client_run.glob("fixed/P*/C*/formal.jsonl"))
    if (prefix := args.client_run / "prefix" / "requests.jsonl").is_file():
        paths.append(prefix)
    requests = [row for file in paths for row in read_jsonl(file)]
    result = summarize(group(args.trace_dir / "prefill.jsonl"), group(args.trace_dir / "decode.jsonl"), requests)
    result["client_run"] = args.client_run.name
    result["trace_directory"] = args.trace_dir.name
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
