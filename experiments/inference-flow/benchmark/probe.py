#!/usr/bin/env python3
"""Capture isolated cold/revisit token-ID requests and worker Prometheus deltas."""
import argparse
from datetime import datetime, timezone
from http.client import HTTPException
import json
from pathlib import Path
import random
import re
import subprocess
import sys
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4

EXPERIMENTS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXPERIMENTS / "glm-53-flash-7b200" / "benchmark"))
sys.path.insert(0, str(EXPERIMENTS.parent))
from fixed import prompt_vocabulary, send_request, stream_events

MODELS = {
    "glm": ("GLM-5.3-Flash", 32500, {"prefill": 32501, "decode": 32502}, "request_id",
            Path("/mnt/data/models/GLM-5.3-Flash-modelscope/tokenizer.json")),
    "deepseek": ("deepseek-ai/DeepSeek-V4.1-Flash-1017", 32300,
                 {"prefill": 32301, "decode0": 32302, "decode1": 32305}, "rid",
                 Path("/home/user/Benchmark/tokenizer/tokenizer.json")),
}
SERIES = re.compile(r'^([:\w]+)(\{[^}]*\})?\s+([-+0-9.eE]+)(?:\s|$)')
FIELDS = ("kv_transfer", "transfer_kv", "nixl_", "prefix_cache", "tokens_cached",
          "generation_tokens", "request_success", "kv_cached")


def counters(source):
    chosen = {}
    for line in source.splitlines():
        match = SERIES.match(line)
        if not match:
            continue
        name, labels, value = match.groups()
        # Historical SGLang metric units are preserved verbatim.
        if any(field in name for field in FIELDS) and name.endswith(("_count", "_sum", "_total")):
            chosen[(name, labels or "")] = float(value)
    return chosen


def snapshot(ports, root, suffix):
    values = {}
    for role, port in ports.items():
        with urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5) as response:
            sample = response.read().decode()
        (root / f"{suffix}-{role}.prom").write_text(sample, encoding="utf-8")
        values[role] = counters(sample)
    try:
        result = subprocess.run(["nvidia-smi", "nvlink", "-gt", "d"], capture_output=True, text=True,
                                timeout=5, check=False)
        (root / f"{suffix}-nvlink.txt").write_text(result.stdout + result.stderr, encoding="utf-8")
    except (OSError, subprocess.TimeoutExpired) as error:
        (root / f"{suffix}-nvlink.txt").write_text(str(error), encoding="utf-8")
    return values


def differences(before, after):
    return {
        role: [{"name": name, "labels": labels, "delta": value-old}
               for (name, labels), value in sorted(records.items())
               if (old := before[role].get((name, labels), 0)) < value]
        for role, records in after.items()
    }


def deepseek_chat(args, port, prompt, length):
    rid = "cq-flow-" + uuid4().hex
    body = {"model": args.model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": args.output_tokens, "temperature": 0, "ignore_eos": True,
            "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"thinking": True, "reasoning_effort": "high"}}
    request = Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                      data=json.dumps(body).encode(), method="POST",
                      headers={"Content-Type": "application/json", "X-Request-Id": rid})
    first = last = None
    started, before = time.time_ns(), time.perf_counter_ns()
    row = {"request_id": rid, "start_unix_ns": started, "error": None}
    done = False
    try:
        with urlopen(request, timeout=args.request_timeout) as response:
            for event in stream_events(response):
                if event == "[DONE]":
                    done = True
                    break
                item = json.loads(event)
                if item.get("error"):
                    raise ValueError(str(item["error"]))
                row["stream_id"] = item.get("id") or row.get("stream_id")
                row["usage"] = item.get("usage") or row.get("usage")
                if any(choice.get("delta", {}).get(k) for choice in item.get("choices", ())
                       for k in ("content", "reasoning_content", "tool_calls")):
                    last = time.perf_counter_ns()
                    first = first or last
    except HTTPError as exc:
        row["error"] = f"HTTP {exc.code}: {exc.read(2048).decode(errors='replace')}"
    except (OSError, ValueError, HTTPException) as exc:
        row["error"] = str(exc)
    usage = row.get("usage") or {}
    row.update(end_unix_ns=time.time_ns(), input_tokens=usage.get("prompt_tokens"),
               output_tokens=usage.get("completion_tokens"),
               ttft_ms=(first-before)/1e6 if first is not None else None,
               tpot_ms=(last-first)/1e6/(args.output_tokens-1) if first is not None else None)
    if not row["error"] and (not done or first is None or row["input_tokens"] != length
                             or row["output_tokens"] != args.output_tokens):
        row["error"] = "stream end or actual Usage differs from the fixed case"
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_key", choices=MODELS)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--lengths", nargs="+", type=int, default=[1000])
    parser.add_argument("--output-tokens", type=int, default=32)
    args = parser.parse_args()
    args.model, port, workers, args.request_id_field, tokenizer = MODELS[args.model_key]
    args.request_timeout = 90
    if min(args.lengths) < 1 or args.output_tokens < 2:
        parser.error("positive prompts and at least two output tokens are required")
    args.output.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()
    if args.model_key == "deepseek":
        from synthetic import _fit_prompt, _load_tokenizer
        encode, pool, _, overhead = _load_tokenizer(tokenizer.parent)
        vocabulary = [word for _, word in pool]
    else:
        vocabulary = prompt_vocabulary(tokenizer)
    endpoint = f"http://127.0.0.1:{port}/v1/completions"
    rows = []
    for length in args.lengths:
        rng = random.Random(f"cq-b200-flow:{args.model_key}:{length}:{started}")
        if args.model_key == "deepseek":
            prompt, _ = _fit_prompt(encode, rng.choices(vocabulary, k=max(1,length-overhead)), vocabulary, rng, length)
        else:
            prompt = rng.choices(vocabulary, k=length)
        for case in ("cold", "revisit"):
            stem = f"{length}-{case}"
            before = snapshot(workers, args.output, f"{stem}-before")
            client = (deepseek_chat(args, port, prompt, length) if args.model_key == "deepseek"
                      else send_request(args, endpoint, 1, prompt, args.output_tokens))
            time.sleep(1.2)
            after = snapshot(workers, args.output, f"{stem}-after")
            row = {"condition": case, "length": length, "client": {key: client.get(key) for key in
                   ("request_id", "stream_id", "input_tokens", "output_tokens", "ttft_ms",
                    "tpot_ms", "usage", "start_unix_ns", "end_unix_ns", "error")},
                   "metrics": differences(before, after)}
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    summary = {"model": args.model, "created_utc": started,
               "scope": "Isolated loopback request. Metric deltas are labelled process counters, not physical NVLink bytes. A scrape does not prove a rank's transfer unless the series provides a rank label.",
               "rows": rows}
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                               encoding="utf-8")
    return int(any(row["client"]["error"] for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
