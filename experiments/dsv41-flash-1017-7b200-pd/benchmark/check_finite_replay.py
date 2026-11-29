"""Exercise finite scheduling and coverage against a loopback-only chat API."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
import threading

from finite_replay import audit, audit_batches, read_json


def turn(content, **fields):
    return {"messages": [{"role": "user", "content": content}], "max_tokens": 2, **fields}


class ChatHandler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_GET(self):
        payload = json.dumps({"object": "list", "data": [{"id": "fixture", "object": "model"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        if self.server.fail_requests:
            self.send_error(400, "intentional fixture error")
            return
        common = {"id": "fixture", "object": "chat.completion.chunk", "created": 0, "model": "fixture"}
        chunks = [
            common | {"choices": [{"index": 0, "delta": {"role": "assistant", "content": "ok"}, "finish_reason": None}]},
            common | {"choices": [{"index": 0, "delta": {"content": " done"}, "finish_reason": "stop"}]},
            common | {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}},
        ]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for chunk in chunks:
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    fixture = args.output / "fixture.jsonl"
    fixture.write_text("".join(json.dumps(row) + "\n" for row in [
        {"session_id": "root-a", "turns": [turn("a-start", spawns=["child-a"]), turn("a-join")]},
        {"session_id": "child-a", "turns": [turn("child-a-start"), turn("child-a-end", delay=180)]},
        {"session_id": "root-b", "turns": [turn("b-start", forks=[{"child": "child-b", "background": True}]),
                                          turn("b-end")]},
        {"session_id": "child-b", "turns": [turn("child-b-start"), turn("child-b-end", delay=220)]},
        {"session_id": "root-c", "turns": [turn("c-start")]},
    ]), encoding="utf-8")
    root_file = args.output / "failed-roots.txt"
    root_file.write_text("root-c\n", encoding="utf-8")
    with ThreadingHTTPServer(("127.0.0.1", 0), ChatHandler) as server:
        server.fail_requests = False
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base_command = [sys.executable, str(Path(__file__).with_name("finite_replay.py")), "run",
                        "--fixture", str(fixture), "--url", f"http://127.0.0.1:{server.server_port}",
                        "--tokenizer", "builtin", "--model", "fixture", "--concurrency", "1",
                        "--request-timeout", "10"]
        try:
            success = args.output / "success"
            subprocess.run(base_command + ["--output", str(success)], check=True, timeout=90)
            plan_only = args.output / "plan"
            subprocess.run(base_command + ["--output", str(plan_only), "--plan-only"], check=True, timeout=90)
            assert (plan_only / "plan-only-confirmed.txt").is_file()
            server.fail_requests = True
            failed = args.output / "failed"
            result = subprocess.run(base_command + ["--output", str(failed), "--roots-file", str(root_file)],
                                    check=False, timeout=90)
        finally:
            server.shutdown()
            thread.join()
    success_report = audit(success)
    assert set(success_report["complete_roots"]) == {"root-a", "root-b", "root-c"}, success_report
    assert success_report["expected_requests"] == success_report["distinct_successful_requests"] == 9
    assert not success_report["duplicate_requests"] and not success_report["unexpected_records"]
    assert audit_batches([success])["status"] == "pass"
    assert audit_batches([success, failed])["duplicated_selection"] == ["root-c"]
    records_path = success / "formal" / "profile_export.jsonl"
    records = {}
    for line in records_path.read_text(encoding="utf-8").splitlines():
        metadata = json.loads(line)["metadata"]
        records[metadata["conversation_id"], metadata["turn_index"]] = metadata
    assert records["root-a", 1]["request_start_ns"] >= records["child-a", 1]["request_end_ns"]
    assert records["root-b", 0]["request_start_ns"] >= records["root-a", 1]["request_end_ns"]
    assert records["root-c", 0]["request_start_ns"] >= records["child-b", 1]["request_end_ns"]
    assert records["child-b", 1]["request_start_ns"] - records["child-b", 0]["request_end_ns"] >= 150_000_000
    failed_report = read_json(failed / "coverage.json")
    assert result.returncode != 0 and failed_report["status"] == "incomplete"
    assert failed_report["incomplete_roots"] == ["root-c"] and not failed_report["complete_roots"]
    print("Verified turn 0, distinct roots, child join, child delay, complete-tree lane reuse, and failed-run coverage")


if __name__ == "__main__":
    main()
