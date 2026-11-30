#!/usr/bin/env python3
"""Compare paired AgentX source requests from two existing P/D stage archives."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

from summarize import describe


def read_unique(path):
    records = defaultdict(list)
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            record = json.loads(line)
            client = record['client']
            if not client or not client.get('source_trace_id') or client.get('source_outer_idx') is None:
                continue
            key = (client['source_trace_id'], client['source_outer_idx'], client.get('source_inner_idx'))
            records[key].append(record)
    return {key: rows[0] for key, rows in records.items() if len(rows) == 1}, sum(
        len(rows) for rows in records.values() if len(rows) > 1)


def metrics(row):
    client = row['client']['metrics']
    prefill = row['prefill']['timing_ms']
    decode = row['decode']['timing_ms']

    def client_ms(name):
        metric = client.get(name, {})
        return metric.get('value') if metric.get('unit') == 'ms' else None

    return {
        'ttft_ms': client_ms('time_to_first_token'),
        'full_response_tpot_ms': client_ms('full_response_inter_token_latency'),
        'prefill_queue_ms': prefill.get('queue_duration'),
        'prefill_forward_ms': prefill.get('forward_duration'),
        'decode_transfer_interval_ms': decode.get('transfer_duration'),
        'decode_ready_queue_ms': decode.get('queue_duration'),
    }


def summarize_pairs(pairs):
    values = defaultdict(list)
    for before, after in pairs:
        right = metrics(after)
        for name, value in metrics(before).items():
            if isinstance(value, (int, float)) and isinstance(right[name], (int, float)):
                values[name].append((value, right[name]))
    return {'pairs': len(pairs), 'metrics': {
        name: {'baseline': describe(left for left, _ in rows),
               'candidate': describe(right for _, right in rows),
               'paired_delta': describe(right - left for left, right in rows)}
        for name, rows in values.items()
    }}


def compare(baseline_path, candidate_path):
    baseline, baseline_duplicates = read_unique(baseline_path)
    candidate, candidate_duplicates = read_unique(candidate_path)
    common = [(baseline[key], candidate[key]) for key in baseline.keys() & candidate.keys()]
    matched = [(left, right) for left, right in common
               if left['prefill']['input_tokens'] == right['prefill']['input_tokens']]
    cache_matched = [(left, right) for left, right in matched
                     if left['prefill']['cached_tokens'] is not None
                     and left['prefill']['cached_tokens'] == right['prefill']['cached_tokens']]
    return {
        'baseline': str(baseline_path), 'candidate': str(candidate_path),
        'unique_source_requests': [len(baseline), len(candidate)],
        'duplicate_rows_excluded': [baseline_duplicates, candidate_duplicates],
        'common_source_requests': len(common),
        'same_prefill_input_length': summarize_pairs(matched),
        'same_prefill_input_and_cache_lengths': summarize_pairs(cache_matched),
        'matching': 'Exact source trace/outer/inner identifiers, unique in each run. Engine input and cache lengths are '
                    'recorded counters, and equal lengths do not imply identical token sequences or scheduler load.',
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.baseline, args.candidate)
    temp = args.output.with_suffix(args.output.suffix + '.tmp')
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(args.output)
    print(args.output)


if __name__ == '__main__':
    main()
