#!/usr/bin/env python3
"""Summarize finite coverage and client metrics without copying raw records."""

import argparse
import json
from pathlib import Path

from summarize import count_metrics, duration, formal_rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("evidence", type=Path)
    args = cli.parse_args()
    replay = args.evidence / "replay"
    coverage = json.loads((replay / "coverage.json").read_text(encoding="utf-8"))
    notes = []
    records = list(formal_rows(replay / "formal/profile_export.jsonl", notes))
    starts = [record["start"] for record in records if record["start"] is not None]
    ends = [record["end"] for record in records if record["end"] is not None]
    seconds = duration(min(starts), max(ends)) if starts and ends else None
    result = {
        "status": coverage["status"],
        "dataset": coverage["dataset"],
        "complete_roots": len(coverage["complete_roots"]),
        "selected_roots": len(coverage["selected_roots"]),
        "corpus_roots": len(coverage["corpus_roots"]),
        "expected_requests": coverage["expected_requests"],
        "observed_requests": coverage["distinct_observed_requests"],
        "successful_requests": coverage["distinct_successful_requests"],
        "failed_requests": len(coverage["failed_requests"]),
        "missing_requests": len(coverage["missing_requests"]),
        "duplicates": len(coverage["duplicate_requests"]),
        "unexpected": len(coverage["unexpected_records"]),
        "first_to_last_wire_seconds": seconds,
        "aggregate": count_metrics(records, seconds) if records else None,
        "notes": notes,
    }
    output = args.evidence / "finite-summary.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
