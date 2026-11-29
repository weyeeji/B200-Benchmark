#!/usr/bin/env python3
"""Measure the P01/P02 fixed shapes through the streaming Completions API."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.client import HTTPException
import json
import math
import random
import re
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path


SHAPES = {"P01": (8192, 1024), "P02": (1024, 4096)}
TOKENIZER = Path("/mnt/data/models/GLM-5.3-Flash-modelscope/tokenizer.json")
PERCENTILES = (50, 90, 99)


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="http://127.0.0.1:32500/v1")
    parser.add_argument("--model", default="GLM-5.3-Flash")
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER)
    parser.add_argument("--experiment", nargs="+", choices=SHAPES, default=tuple(SHAPES))
    parser.add_argument("--concurrency", nargs="+", type=positive, default=[16])
    parser.add_argument("--requests-per-concurrency", type=positive, default=3)
    parser.add_argument("--max-requests", type=positive, help="optional formal request cap per point")
    parser.add_argument("--warmup", type=int, default=10, help="warmup requests per point, 0 disables")
    parser.add_argument("--request-timeout", type=positive, default=600, help="HTTP socket timeout in seconds")
    parser.add_argument("--request-id-field", choices=("rid", "request_id"),
                        help="also send the request ID as the selected server-specific JSON field")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--nonce", help="reuse to replay the same token IDs")
    parser.add_argument("--deployment-info", type=Path, help="JSON deployment metadata")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.warmup < 0:
        parser.error("--warmup must be nonnegative")
    if len(set(args.concurrency)) != len(args.concurrency):
        parser.error("concurrency values must be unique")
    if len(set(args.experiment)) != len(args.experiment):
        parser.error("experiments must be unique")
    return args


def prompt_vocabulary(path):
    if path.is_dir():
        path /= "tokenizer.json"
    with path.open(encoding="utf-8") as source:
        tokenizer = json.load(source)
    reserved = {token["id"] for token in tokenizer.get("added_tokens", []) if token.get("special")}
    vocabulary = [
        token_id
        for token, token_id in tokenizer["model"]["vocab"].items()
        if token_id not in reserved and re.fullmatch(r"[Ġ▁][a-z]{2,10}", token)
    ]
    if len(vocabulary) < 32:
        raise ValueError(f"{path} does not have enough ordinary word tokens")
    return sorted(vocabulary)


def stream_events(response):
    data_lines = []
    for raw_line in response:
        line = raw_line.decode("utf-8").rstrip("\r\n")
        if not line and data_lines:
            yield "\n".join(data_lines)
            data_lines.clear()
        elif line.startswith("data:"):
            data_lines.append(line[5:].lstrip(" "))
    if data_lines:
        yield "\n".join(data_lines)


def send_request(args, endpoint, task, prompt, expected_output):
    request_id = "glm-fixed-" + uuid.uuid4().hex
    body = {
        "model": args.model,
        "prompt": prompt,
        "max_tokens": expected_output,
        "temperature": 0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if args.request_id_field:
        body[args.request_id_field] = request_id
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(body, separators=(",", ":")).encode(),
        headers={
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "X-Request-Id": request_id,
        },
        method="POST",
    )
    row = {
        "sequence": task,
        "request_id": request_id,
        "expected_input_tokens": len(prompt),
        "expected_output_tokens": expected_output,
        "start_unix_ns": time.time_ns(),
        "stream_id": None,
        "server_request_id": None,
        "http_status": None,
        "finish_reason": None,
        "usage": None,
        "done": False,
        "error": None,
    }
    begin = time.perf_counter_ns()
    chunk_times = []
    try:
        with urllib.request.urlopen(request, timeout=args.request_timeout) as response:
            row["http_status"] = response.status
            row["server_request_id"] = response.headers.get("X-Request-Id")
            for event in stream_events(response):
                event_time = time.perf_counter_ns()
                if event == "[DONE]":
                    row["done"] = True
                    break
                payload = json.loads(event)
                if payload.get("error"):
                    raise ValueError(str(payload["error"]))
                row["stream_id"] = payload.get("id") or row["stream_id"]
                row["usage"] = payload.get("usage") or row["usage"]
                for choice in payload.get("choices", []):
                    if choice.get("text"):
                        chunk_times.append(event_time)
                    if choice.get("finish_reason"):
                        row["finish_reason"] = choice["finish_reason"]
    except urllib.error.HTTPError as exc:
        row["http_status"] = exc.code
        row["error"] = f"HTTP {exc.code}: {exc.read(2048).decode(errors='replace')}"
    except (OSError, HTTPException, ValueError) as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    row["end_unix_ns"] = time.time_ns()
    row["e2e_ms"] = (time.perf_counter_ns() - begin) / 1_000_000
    row["chunk_offsets_us"] = [(stamp - begin) // 1000 for stamp in chunk_times]
    usage = row["usage"] or {}
    output = usage.get("completion_tokens")
    row["input_tokens"] = usage.get("prompt_tokens")
    row["output_tokens"] = output
    row["ttft_ms"] = (chunk_times[0] - begin) / 1_000_000 if chunk_times else None
    row["tpot_ms"] = (
        (chunk_times[-1] - chunk_times[0]) / (output - 1) / 1_000_000
        if len(chunk_times) > 1 and isinstance(output, int) and output > 1
        else None
    )
    if row["error"] is None:
        if not row["done"] or not chunk_times or row["finish_reason"] is None:
            row["error"] = "incomplete stream"
        elif row["input_tokens"] != len(prompt) or output != expected_output:
            row["error"] = "server token counts differ from the fixed shape"
        elif expected_output > 1 and row["tpot_ms"] is None:
            row["error"] = "multiple output chunks required to measure TPOT"
    return row


def percentile(values, percent):
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percent / 100
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def run_phase(args, vocabulary, endpoint, directory, experiment, concurrency, phase, count):
    input_tokens, output_tokens = SHAPES[experiment]
    seed = f"{args.seed}/{args.nonce}/{experiment}/{concurrency}/{phase}"
    generator = random.Random(seed)
    prompts = [generator.choices(vocabulary, k=input_tokens) for _ in range(count)]
    begin = time.perf_counter_ns()
    with (directory / f"{phase}.jsonl").open("w", encoding="utf-8") as raw:
        with ThreadPoolExecutor(max_workers=min(concurrency, count)) as pool:
            tasks = [
                pool.submit(send_request, args, endpoint, sequence, prompt, output_tokens)
                for sequence, prompt in enumerate(prompts, 1)
            ]
            rows = []
            for task in as_completed(tasks):
                row = task.result()
                rows.append(row)
                raw.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                raw.flush()
    elapsed = (time.perf_counter_ns() - begin) / 1_000_000_000
    successes = [row for row in rows if row["error"] is None]
    completed_tokens = sum(row["output_tokens"] for row in successes)
    summary = {
        "experiment": experiment,
        "phase": phase,
        "concurrency": min(concurrency, count),
        "configured_concurrency": concurrency,
        "expected_input_tokens": input_tokens,
        "expected_output_tokens": output_tokens,
        "requests": count,
        "successful": len(successes),
        "failed": count - len(successes),
        "valid": len(successes) == count,
        "seconds": elapsed,
        "output_tokens": completed_tokens,
        "output_tpm": completed_tokens * 60 / elapsed,
    }
    for metric in ("ttft_ms", "tpot_ms", "e2e_ms"):
        values = [row[metric] for row in successes if row[metric] is not None]
        summary[metric] = {f"p{p}": percentile(values, p) for p in PERCENTILES}
    write_json(directory / f"{phase}-summary.json", summary)
    return summary


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    args = parse_args()
    if args.nonce is None:
        args.nonce = uuid.uuid4().hex
    endpoint = args.endpoint.rstrip("/")
    if not endpoint.endswith("/completions"):
        endpoint += "/completions" if endpoint.endswith("/v1") else "/v1/completions"
    vocabulary = prompt_vocabulary(args.tokenizer)
    deployment = None
    if args.deployment_info:
        with args.deployment_info.open(encoding="utf-8") as source:
            deployment = json.load(source)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "manifest.json", {
        **{key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "completions_url": endpoint,
        "workload_shapes": SHAPES,
        "input_construction": "deterministic independent ordinary tokenizer word IDs; no chat template",
        "sse_tp_time": "first to last nonempty completion chunk divided by completion tokens minus one",
        "output_tpm": "server-reported completion tokens from exact-shape successes per formal wall minute",
        "deployment": deployment,
    })
    summaries = []
    for experiment in args.experiment:
        for concurrency in args.concurrency:
            directory = args.output / experiment / f"C{concurrency}"
            directory.mkdir(parents=True)
            count = concurrency * args.requests_per_concurrency
            if args.max_requests is not None:
                count = min(count, args.max_requests)
            if args.warmup:
                warmup = run_phase(
                    args, vocabulary, endpoint, directory, experiment, concurrency, "warmup", args.warmup,
                )
                if not warmup["valid"]:
                    print(json.dumps(warmup), flush=True)
                    continue
            summary = run_phase(args, vocabulary, endpoint, directory, experiment, concurrency, "formal", count)
            print(json.dumps(summary), flush=True)
            summaries.append(summary)
    write_json(args.output / "summary.json", summaries)
    expected = len(args.experiment) * len(args.concurrency)
    return 0 if len(summaries) == expected and all(row["valid"] for row in summaries) else 1


if __name__ == "__main__":
    raise SystemExit(main())
