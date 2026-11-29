#!/usr/bin/env python3
"""Archive timestamped worker logs and match request-stage evidence for one P03 point."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from request_id import normalized_response_rid
from summarize import NS, describe, first, json_lines, read_json, read_summary, result_path
from trace import check_identity, helper, write_json


ROLES = ("prefill", "decode", "decode-secondary", "router")
REQUEST_FIELDS = (
    "x_request_id", "x_correlation_id", "root_correlation_id", "source_trace_id", "source_outer_idx",
    "source_inner_idx", "request_start_ns", "request_ack_ns", "request_end_ns",
)
REQUEST_METRICS = ("time_to_first_token", "time_to_first_output_token", "full_response_inter_token_latency",
                   "http_req_chunks_received", "request_latency")


def utc_ns(value):
    seconds, fraction = divmod(value, NS)
    return datetime.fromtimestamp(seconds, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S") + f".{fraction:09d}Z"


def locate(args, notes):
    if args.finite:
        result = args.evidence / "replay"
        deployment = read_json(args.evidence / "deployment.json", notes)
        coverage = read_json(result / "coverage.json", notes)
        start, end, completed = None, None, 0
        for record in json_lines(result / "formal/profile_export.jsonl", notes):
            meta = record.get("metadata") or {}
            if (meta.get("benchmark_phase") or meta.get("phase_kind")) != "profiling":
                continue
            t0, t1 = meta.get("request_start_ns"), meta.get("request_end_ns")
            if type(t0) is int and type(t1) is int and 0 < t0 <= t1:
                start = min(start, t0) if start is not None else t0
                end = max(end, t1) if end is not None else t1
                if not (record.get("error") or meta.get("was_cancelled") or meta.get("context_overflow_skip")):
                    completed += 1
        if start is None or end <= start:
            raise ValueError(f"No usable finite replay request window in {result}")
        row = {"point_dir": "finite", "status": coverage.get("status", "unknown"),
               "completed_requests": completed, "artifact_dir": "formal"}
        return result, row, deployment, (start, end, end)
    plan = read_json(args.evidence / "plan.json", notes)
    outcome = read_json(args.evidence / "outcome.json", notes)
    if args.result_dir:
        result = args.result_dir.resolve()
    elif outcome.get("result_dir"):
        result = Path(outcome["result_dir"])
    else:
        result = result_path(args.evidence, plan)
    manifest = read_json(result / "manifest.json", notes)
    deployment = read_json(args.evidence / "deployment.json", notes) or manifest.get("deployment", {})
    summary = [row for row in read_summary(result / "summary.csv", notes) if row.get("experiment") == "P03"]
    if args.point:
        summary = [row for row in summary if row.get("point_dir") == args.point]
    if len(summary) != 1:
        raise ValueError(f"Expected one finished P03 result in {result}; select one with --point")
    row = summary[0]
    point = row["point_dir"]
    phase_file = result / (row.get("phase_summary") or str(Path(point) / "phase-summary.json"))
    formal = read_json(phase_file, notes).get("formal", {})
    start, cutoff, end = (first(formal.get(key), row.get(key))
                          for key in ("profile_start_ns", "send_end_ns", "requests_end_ns"))
    if any(type(value) is not int for value in (start, cutoff, end)) or not 0 < start < cutoff <= end:
        raise ValueError(f"No usable formal send/drain window for {result}/{point}")
    return result, row, deployment, (start, cutoff, end)


def existing_log(directories, role):
    for directory in directories:
        for suffix in (".docker.log.gz", ".docker.log", ".log.gz", ".log"):
            path = directory / f"{role}{suffix}"
            if path.is_file():
                return path
    return None


def fetch_log(arm, start, end, destination):
    if arm.get("started_at"):
        check_identity(arm)
    argv = ["docker", "logs", "--timestamps", "--since", utc_ns(start), "--until", utc_ns(end), arm["container"]]
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with tempfile.TemporaryFile() as spool:
        process = subprocess.run(argv, stdout=spool, stderr=subprocess.STDOUT, check=False, timeout=120)
        spool.seek(0)
        if process.returncode != 0:
            raise RuntimeError(spool.read(4096).decode("utf-8", errors="replace").strip())
        with gzip.open(temporary, "wb", compresslevel=5) as archive:
            shutil.copyfileobj(spool, archive)
    temporary.replace(destination)
    return argv


def gather_logs(args, archive, arms, start, end):
    locations = {}
    directories = [args.logs_dir] if args.logs_dir else [archive, args.evidence]
    for role in ROLES:
        arm = arms.get(role)
        path = existing_log(directories, role)
        if path is not None:
            locations[role] = {"status": "available", "path": str(path), "source": "existing log"}
        elif arm and not args.offline and not args.logs_dir:
            path = archive / f"{role}.docker.log.gz"
            try:
                command = fetch_log(arm, start, end, path)
                locations[role] = {"status": "available", "path": str(path), "source": "windowed Docker log",
                                   "command": command, "container_started_at": arm.get("started_at")}
            except (OSError, RuntimeError, subprocess.SubprocessError) as error:
                locations[role] = {"status": "unavailable", "error": str(error)}
        elif role in ("prefill", "decode") or arm:
            locations[role] = {"status": "unavailable", "error": "No stored log for this role"}
    return locations


def read_stages(tool, log, start, end):
    malformed = Counter()
    observed_rooms = set()

    def valid_lines(stream):
        for line in stream:
            if "ReqTimeStats(" not in line:
                continue
            try:
                row = tool.parse_line(line)
                if row is not None:
                    if (start - 500_000 <= row.entry_ns <= end + 500_000
                            and (row.log_ns is None or row.log_ns <= end + 2_000_000)):
                        observed_rooms.add(row.room)
                    yield line
            except (ValueError, KeyError, OverflowError):
                malformed["ignored_malformed_request_lines"] += 1

    opener = gzip.open if log.suffix == ".gz" else open
    with opener(log, "rt", encoding="utf-8", errors="replace") as stream:
        rows, coverage = tool.read_formal_rows(valid_lines(stream), start, end)
    return rows, {**coverage, **malformed, "unique_rooms": len(rows)}, observed_rooms


def read_sse_id_evidence(tool, path, notes):
    rows = []
    for row in json_lines(path, notes):
        request_id = row.get("x_request_id")
        response_id = row.get("response_id")
        rid = normalized_response_rid(response_id)
        if not isinstance(request_id, str) or normalized_response_rid(request_id) is None or rid is None:
            continue
        rows.append((tool.canonical_id(request_id), rid, {
            "x_request_id": request_id, "response_id": response_id,
            "sse_perf_ns": row.get("sse_perf_ns"), "sse_utc_ns": row.get("sse_utc_ns"),
        }))
    by_request = Counter(request_id for request_id, _, _ in rows)
    by_rid = Counter(rid for _, rid, _ in rows)
    unique = {rid: (request_id, row) for request_id, rid, row in rows
              if by_request[request_id] == 1 and by_rid[rid] == 1}
    return unique, {"path": str(path), "present": path.is_file(), "valid_rows": len(rows),
                    "unique_pairs": len(unique), "ambiguous_rows_excluded": len(rows) - len(unique)}


def exact_clients(tool, pairs, raw, id_log, notes):
    """Use a unique direct ID or a unique first-SSE-to-Decode RID link."""
    engine_ids = {d.room: {tool.canonical_id(p.rid), tool.canonical_id(d.rid)}
                  for p, d in pairs}
    occurrences = Counter(identifier for ids in engine_ids.values() for identifier in ids)
    sse_ids, evidence = read_sse_id_evidence(tool, id_log, notes)
    decode_ids = {decode.room: normalized_response_rid(decode.rid) for _, decode in pairs}
    decode_occurrences = Counter(decode_ids.values())
    direct_ids = {identifier for identifier, count in occurrences.items() if identifier and count == 1}
    sse_request_ids = {request_id for request_id, _ in sse_ids.values()}
    interested = direct_ids | sse_request_ids
    candidates = defaultdict(list)
    for record in json_lines(raw, notes):
        meta = record.get("metadata") or {}
        metrics = record.get("metrics") or {}
        identifier = tool.canonical_id(meta.get("x_request_id"))
        if ((meta.get("benchmark_phase") or meta.get("phase_kind")) != "profiling" or record.get("error")
                or meta.get("was_cancelled") or identifier not in interested):
            continue
        values = {key: meta[key] for key in REQUEST_FIELDS if key in meta}
        values["metrics"] = {key: metrics[key] for key in REQUEST_METRICS if key in metrics}
        gaps = metrics.get("inter_chunk_latency", {}).get("value")
        if isinstance(gaps, list):
            values["inter_chunk_latency_ms"] = describe(gaps)
        candidates[identifier].append(values)
    by_room = {}
    for room, identifiers in engine_ids.items():
        links = {identifier: ("direct_engine_rid", None) for identifier in identifiers & direct_ids
                 if len(candidates[identifier]) == 1}
        rid = decode_ids[room]
        if rid is not None and decode_occurrences[rid] == 1 and rid in sse_ids:
            identifier, row = sse_ids[rid]
            if len(candidates[identifier]) == 1:
                source = "direct_and_decode_sse_id" if identifier in links else "decode_sse_id"
                links[identifier] = (source, row)
        if len(links) == 1:
            identifier, (source, row) = next(iter(links.items()))
            by_room[room] = (identifier, source, row)
    client_occurrences = Counter(identifier for identifier, _, _ in by_room.values())
    joined = {room: {**candidates[identifier][0], "match_source": source, "sse_id_evidence": row}
              for room, (identifier, source, row) in by_room.items() if client_occurrences[identifier] == 1}
    return joined, evidence


def write_pairs(path, pairs, clients, decode_roles):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(temporary, "wt", compresslevel=5, encoding="utf-8") as archive:
        for prefill, decode in pairs:
            row = {"bootstrap_room": decode.room, "decode_replica": decode_roles[decode.room],
                   "prefill": asdict(prefill), "decode": asdict(decode), "client": clients.get(decode.room)}
            archive.write(json.dumps(row, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def stages(args, output, result, row, locations, window, notes):
    tool = helper("sglang-request-stages.py", args.helper)
    start, cutoff, end = window
    records, coverage, observed_rooms = {}, {}, {}
    for role in ("prefill", "decode", "decode-secondary"):
        location = locations.get(role, {})
        if location.get("status") == "available":
            try:
                records[role], coverage[role], observed_rooms[role] = read_stages(
                    tool, Path(location["path"]), start, end)
            except (OSError, ValueError, EOFError) as error:
                notes.append(f"{role} log: {error}")
                location["status"] = "unreadable"
    prefill = records.get("prefill", {})
    all_decode = defaultdict(list)
    for role in ("decode", "decode-secondary"):
        for room, record in records.get(role, {}).items():
            all_decode[room].append((role, record))
    ambiguous = observed_rooms.get("decode", set()) & observed_rooms.get("decode-secondary", set())
    decode = {room: pair[0] for room, pair in all_decode.items() if room not in ambiguous and len(pair) == 1}
    pairs = [(prefill[room], decode[room][1]) for room in sorted(prefill.keys() & decode.keys())]
    decode_roles = {room: role for room, (role, _) in decode.items()}
    artifact = row.get("artifact_dir") or str(Path(row["point_dir"]) / "formal")
    raw = result / artifact / "profile_export.jsonl"
    id_log = args.sse_id_log or args.evidence / "response-ids.jsonl"
    clients, sse_identity_evidence = exact_clients(tool, pairs, raw, id_log, notes)
    exact_ttft = {room: ttft["value"] for room, client in clients.items()
                  if (ttft := client["metrics"].get("time_to_first_token", {})).get("unit") == "ms"}
    client_tail = tool.top_decile([pair for pair in pairs if pair[1].room in exact_ttft],
                                  key=lambda pair: exact_ttft[pair[1].room])
    wait_pairs = [pair for pair in pairs if {"transfer_duration", "queue_duration"} <= pair[1].timing_ms.keys()]
    wait_tail = tool.top_decile(wait_pairs, key=lambda pair: tool.decode_wait_ms(pair[1]))
    pair_path = output / "request-stages.jsonl.gz"
    write_pairs(pair_path, pairs, clients, decode_roles)

    def aggregate(group):
        complete = [pair for pair in group if {"transfer_duration", "queue_duration"} <= pair[1].timing_ms.keys()]
        result = tool.summarize_pairs(complete, exact_ttft)
        result.update(room_pairs=len(group), pairs_with_decode_wait_fields=len(complete))
        return result

    return {
        "status": "available" if pairs and all(loc["status"] == "available" for loc in locations.values()) else
                  "partial" if records else "unavailable",
        "run": result.name, "point": row["point_dir"], "concurrency": row.get("concurrency"),
        "benchmark_status": row.get("status"), "formal_completed_requests": row.get("completed_requests"),
        "formal_window_ns": {"profile_start": start, "send_end": cutoff, "requests_end": end},
        "formal_window_utc": {"profile_start": utc_ns(start), "send_end": utc_ns(cutoff), "requests_end": utc_ns(end)},
        "logs": locations, "client_records": str(raw), "paired_records": str(pair_path),
        "request_log_coverage": coverage, "cross_replica_ambiguous_rooms_excluded": len(ambiguous),
        "unique_unpaired_prefill_rooms": len(prefill.keys() - decode.keys()),
        "unique_unpaired_decode_rooms": len(decode.keys() - prefill.keys()),
        "matched_client_request_ids": len(clients), "matched_client_ttft": len(exact_ttft),
        "client_join_source_counts": dict(Counter(client["match_source"] for client in clients.values())),
        "sse_id_evidence": sse_identity_evidence,
        "matched_by_bootstrap_room": aggregate(pairs),
        "by_decode_replica": {role: aggregate([pair for pair in pairs if decode_roles[pair[1].room] == role])
                              for role in ("decode", "decode-secondary") if role in records},
        "slowest_decile_by_exact_client_ttft": aggregate(client_tail),
        "slowest_decile_by_decode_wait_proxy": aggregate(wait_tail),
        "interpretation": {
            "request_window": "Formal start through requests drain end. The historical parser accounts for rounded engine entry time.",
            "bootstrap_room": "Prefill and Decode are joined only by a unique room, excluding ambiguous rooms within or across replicas.",
            "decode_wait_proxy": "Decode bootstrap/KV allocation, transfer queue, and scheduler queue through first Decode forward.",
            "timing_overlap": "P and D stages can overlap. Transfer can include time waiting for Prefill.",
            "client_join": ("Unique exact x_request_id to worker rid, or the same x_request_id to recorded first SSE ID "
                            "and then to Decode rid after UUID and optional chatcmpl- prefix normalization. "
                            "Conflicting or nonunique links are excluded. No time-based matching."),
            "sse": "Client summary includes acknowledgement, end, and exported inter-chunk statistics when same-request evidence is available.",
        },
        "notes": list(dict.fromkeys(notes)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path, help="selected timed attempt or historical attempt")
    parser.add_argument("--result-dir", type=Path, help="override Benchmark result path for copied evidence")
    parser.add_argument("--point", help="select one P03 point by its relative path when a manifest contains several")
    parser.add_argument("--finite", action="store_true", help="use the finite replay's first and last request clocks")
    parser.add_argument("--logs-dir", type=Path, help="analyze supplied .log or .log.gz files without Docker access")
    parser.add_argument("--offline", action="store_true", help="do not call Docker; only use stored logs")
    parser.add_argument("--output-dir", type=Path, help="defaults to evidence directory")
    parser.add_argument("--sse-id-log", type=Path, help="ID-only SSE bridge; defaults to EVIDENCE/response-ids.jsonl")
    parser.add_argument("--helper", type=Path, help="override the legacy sglang-request-stages.py helper location")
    args = parser.parse_args()
    args.evidence = args.evidence.resolve()
    if not args.evidence.is_dir():
        parser.error("evidence must be an existing directory")
    notes = []
    try:
        result, row, deployment, window = locate(args, notes)
        output = (args.output_dir or args.evidence).resolve()
        archive = output / "server-logs"
        archive.mkdir(parents=True, exist_ok=True)
        locations = gather_logs(args, archive, deployment.get("arms", {}), window[0], window[2])
        report = stages(args, output, result, row, locations, window, notes)
        destination = output / "request-stages.json"
        write_json(destination, report)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(destination)


if __name__ == "__main__":
    main()
