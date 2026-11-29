#!/usr/bin/env python3
"""Compare cold and immediate prefix reuse using exactly the same native GLM token IDs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random

from fixed import TOKENIZER, positive, prompt_vocabulary, send_request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="http://127.0.0.1:32500/v1/completions")
    parser.add_argument("--model", default="GLM-5.3-Flash")
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER)
    parser.add_argument("--request-timeout", type=positive, default=300)
    parser.add_argument("--request-id-field", choices=("rid", "request_id"), required=True)
    parser.add_argument("--length", nargs="+", type=positive, default=[8192, 32768, 131072])
    parser.add_argument("--output-tokens", type=positive, default=64)
    parser.add_argument("--concurrency", type=positive, default=1)
    parser.add_argument("--nonce", default="glm53-layer-reuse-v1")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    vocabulary = prompt_vocabulary(args.tokenizer)
    rows = []
    with (args.output / "requests.jsonl").open("w", encoding="utf-8") as raw:
        for length in args.length:
            generator = random.Random(f"{args.nonce}:{length}")
            prompts = [generator.choices(vocabulary, k=length) for _ in range(args.concurrency)]
            for state in ("cold", "revisit"):
                with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                    pending = [pool.submit(send_request, args, args.endpoint, index, prompt, args.output_tokens)
                               for index, prompt in enumerate(prompts, 1)]
                    for future in pending:
                        row = future.result()
                        row.update(probe_state=state, probe_input_tokens=length)
                        raw.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                        raw.flush()
                        usage = row["usage"] or {}
                        partial = {key: row[key] for key in ("sequence", "probe_state", "probe_input_tokens", "error", "ttft_ms", "tpot_ms")}
                        partial["usage"] = usage
                        rows.append(partial)
                        print(json.dumps(partial, ensure_ascii=False), flush=True)
    (args.output / "summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return int(any(row["error"] is not None for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
