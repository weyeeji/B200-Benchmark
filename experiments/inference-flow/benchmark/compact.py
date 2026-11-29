#!/usr/bin/env python3
"""Aggregate exact worker and device counter deltas for the offline visualization."""
import argparse
import json
from pathlib import Path
import re

GPU = re.compile(r"^GPU (\d+):")
LINK = re.compile(r"^\s*Link (\d+): Data (Tx|Rx): ([0-9,]+) KiB")
REQUEST = re.compile(r"ReqTimeStats\(rid=([^,]+), bootstrap_room=(\d+), input_len=(\d+), cached_input_len=(\d+), output_len=(\d+).*?\): (.*)")
STAGES = re.compile(r"\b(\w+)=([\d.]+)ms")


def read_links(path):
    result = {}
    gpu = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if match := GPU.match(line):
            gpu = int(match[1])
        elif gpu is not None and (match := LINK.match(line)):
            result[(gpu, int(match[1]), match[2].lower())] = int(match[3].replace(",", ""))
    return result


def link_deltas(before, after):
    devices = {}
    lost, reset = 0, 0
    for key, old in sorted(before.items()):
        current = after.get(key)
        if current is None:
            lost += 1
            continue
        if current < old:
            reset += 1
            continue
        gpu, link, direction = key
        per_gpu = devices.setdefault(gpu, {})
        per_gpu.setdefault(link, {})[direction] = (current-old)*1024
    return {"gpu": [{"index":gpu, "links":[{"index":link,**values} for link,values in links.items()]}
                    for gpu,links in devices.items()], "lost":lost, "reset":reset}


def read_stage_logs(run):
    stages=[]
    for role in ("prefill","decode","decode-secondary"):
        source=run/f"{role}-stages.log"
        if not source.is_file():
            continue
        for line in source.read_text(encoding="utf-8").splitlines():
            if match:=REQUEST.search(line):
                rid, room, input_len, cached, output_len, fields=match.groups()
                stages.append({"rid":rid,"room":room,"role":role,"input_tokens":int(input_len),
                               "cached_tokens":int(cached),"engine_output_tokens":int(output_len),
                               **{key:float(value) for key,value in STAGES.findall(fields)}})
    return stages


def match_stage_logs(stages, row):
    decode=[r for r in stages if r["role"]!="prefill" and r["rid"]==row["client"].get("stream_id")
            and r["input_tokens"]==row["length"]]
    if len(decode)!=1:
        return None
    prefill=[r for r in stages if r["role"]=="prefill" and r["room"]==decode[0]["room"]
             and r["input_tokens"]==row["length"]]
    if len(prefill)!=1:
        return None
    return {record["role"]:{k:v for k,v in record.items() if k not in ("rid","room","role")}
            for record in [prefill[0],decode[0]]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    doc = json.loads((args.run/"summary.json").read_text(encoding="utf-8"))
    doc["runName"] = args.run.name
    stages=read_stage_logs(args.run)
    for row in doc["rows"]:
        stem = f"{row['length']}-{row['condition']}"
        row["linkDelta"] = link_deltas(read_links(args.run/f"{stem}-before-nvlink.txt"),
                                       read_links(args.run/f"{stem}-after-nvlink.txt"))
        if matched:=match_stage_logs(stages,row):
            row["matchedStages"]=matched
        row["client"].pop("stream_id", None)
        row["client"].pop("request_id", None)
    args.output.write_text(json.dumps(doc, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
