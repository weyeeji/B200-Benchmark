"""Opt-in AIPerf SSE IDs for a configured private Chat endpoint."""

from collections.abc import Mapping
from functools import wraps
import json
import os
from pathlib import Path
import re
from urllib.parse import urlsplit
from uuid import UUID
import warnings


LOG_ENV = "CQ_B200_SSE_ID_LOG"
DEFAULT_TARGET = "http://127.0.0.1:32300/v1/chat/completions"
UUID_ID = re.compile(r"(?:[0-9a-f]{32}|[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})", re.IGNORECASE)
MAX_PRELUDE_EVENTS = 8


def normalized_response_rid(value):
    """Normalize the installed SGLang's hex UUID or optional chatcmpl- wrapper."""
    if isinstance(value, str) and UUID_ID.fullmatch(value := value.removeprefix("chatcmpl-")):
        return UUID(value).hex
    return None


def matches_target(url, expected=DEFAULT_TARGET):
    target = urlsplit(url)
    expected = urlsplit(expected)
    return (target.scheme, target.netloc, target.path) == (expected.scheme, expected.netloc, expected.path)


def first_response_id(responses, sse_message_type, *, accept_raw_id=False):
    for response in responses[:MAX_PRELUDE_EVENTS]:
        if not isinstance(response, sse_message_type):
            continue
        data = response.extract_data_content()
        if not data.startswith("{"):
            continue
        try:
            content = json.loads(data)
        except (ValueError, UnicodeError):
            continue
        if isinstance(content, Mapping) and content.get("object") == "chat.completion.chunk":
            response_id = content.get("id")
            valid_raw_id = accept_raw_id and isinstance(response_id, str) and 0 < len(response_id) <= 256
            if valid_raw_id or normalized_response_rid(response_id) is not None:
                return response_id, response.perf_ns
    return None


def append_id(output, request_id, response_id, perf_ns, utc_ns):
    row = {
        "x_request_id": request_id, "response_id": response_id,
        "sse_perf_ns": perf_ns, "sse_utc_ns": utc_ns,
    }
    line = (json.dumps(row, separators=(",", ":")) + "\n").encode("ascii")
    # A single O_APPEND write of one short line on the local run filesystem.
    descriptor = os.open(output, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    try:
        if os.write(descriptor, line) != len(line):
            raise OSError("short SSE ID log write")
    finally:
        os.close(descriptor)


def install(output, *, target=DEFAULT_TARGET, accept_raw_id=False):
    """Install in an AIPerf child process. The original requests are left intact."""
    from aiperf.common.models import SSEMessage
    from aiperf.common.monotonic_clock import process_clock
    from aiperf.transports.aiohttp_transport import AioHttpTransport

    original = AioHttpTransport.send_request
    output = Path(output)
    installed_path = getattr(original, "_cq_b200_sse_id_log", None)
    if installed_path is not None:
        if installed_path != output:
            raise ValueError("SSE ID capture already enabled for another file in this process")
        return

    warned = False

    @wraps(original)
    async def send_request(self, request_info, payload, *, first_token_callback=None):
        nonlocal warned
        record = await original(self, request_info, payload, first_token_callback=first_token_callback)
        request_id = request_info.x_request_id
        if not (isinstance(request_id, str) and UUID_ID.fullmatch(request_id) and record.responses
                and matches_target(self.get_url(request_info), target)):
            return record
        if match := first_response_id(record.responses, SSEMessage, accept_raw_id=accept_raw_id):
            response_id, perf_ns = match
            try:
                append_id(output, request_id, response_id, perf_ns, process_clock().wall_ns_at(perf_ns))
            except OSError as error:
                if not warned:
                    warnings.warn(f"SSE ID evidence write failed (errno {error.errno})", RuntimeWarning, stacklevel=2)
                    warned = True
        return record

    send_request._cq_b200_sse_id_log = output
    AioHttpTransport.send_request = send_request


def install_from_env():
    """Call from the run-local sitecustomize in each AIPerf subprocess."""
    if output := os.environ.get(LOG_ENV):
        install(output, target=os.environ.get("CQ_B200_SSE_ENDPOINT", DEFAULT_TARGET),
                accept_raw_id=os.environ.get("CQ_B200_SSE_RAW_RESPONSE_ID") == "1")
