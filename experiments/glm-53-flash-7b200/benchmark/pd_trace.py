"""Opt-in vLLM 0.34 scheduler trace for small GLM P/D samples.

Add the module directory to PYTHONPATH and pass --scheduler-cls pd_trace.TraceScheduler.
CQ_PD_TRACE_PATH names a writable, per-role JSONL file. CQ_PD_TRACE_LIMIT limits
admissions per scheduler process, and CQ_PD_TRACE_ARM_FILE can gate the capture
until a file exists. CQ_PD_TRACE_MATCH can restrict it to matching request IDs.
Use the default vLLM log-stats setting to capture queued and scheduled timestamps.
"""

import json
import logging
import os
import time

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler


logger = logging.getLogger(__name__)


class _Trace:
    def __init__(self, vllm_config, *args, **kwargs):
        super().__init__(vllm_config, *args, **kwargs)
        transfer = vllm_config.kv_transfer_config
        self._trace_engine = transfer.engine_id if transfer else None
        parallel = vllm_config.parallel_config
        self._trace_dp_rank = parallel.data_parallel_index
        self._trace_role = os.environ.get("CQ_PD_TRACE_ROLE", "engine")
        self._trace_budget = int(os.environ.get("CQ_PD_TRACE_LIMIT", "8"))
        self._trace_match = os.environ.get("CQ_PD_TRACE_MATCH", "")
        self._trace_arm_file = os.environ.get("CQ_PD_TRACE_ARM_FILE")
        self._trace_requests = {}
        self._trace_fd = os.open(
            os.environ["CQ_PD_TRACE_PATH"], os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o640,
        )

    def _trace_event(self, request_id, event, timestamp=None, **details):
        if self._trace_fd is None:
            return
        monotonic_ns = time.monotonic_ns()
        unix_ns = time.time_ns()
        event_mono_ns = monotonic_ns if timestamp is None else round(timestamp * 1e9)
        row = {
            "event": event,
            "request_id": request_id,
            "role": self._trace_role,
            "engine_id": self._trace_engine,
            "dp_rank": self._trace_dp_rank,
            "pid": os.getpid(),
            "monotonic_ns": event_mono_ns,
            "unix_ns": unix_ns - (monotonic_ns - event_mono_ns),
            **details,
        }
        try:
            os.write(self._trace_fd, (json.dumps(row, separators=(",", ":")) + "\n").encode())
        except OSError:
            logger.exception("GLM P/D trace write failed, disabling capture in this process")
            os.close(self._trace_fd)
            self._trace_fd = None
            self._trace_budget = 0

    def add_request(self, request):
        request_id = request.request_id
        if (
            self._trace_budget > 0
            and request_id not in self.requests
            and self._trace_match in request_id
            and (self._trace_arm_file is None or os.path.isfile(self._trace_arm_file))
        ):
            self._trace_budget -= 1
            self._trace_requests[request_id] = {"output_tokens": 0, "kv_stage": None}
            transfer = request.kv_transfer_params or {}
            self._trace_event(
                request_id, "admitted",
                prompt_tokens=request.num_prompt_tokens,
                frontend_arrival_unix_ns=round(request.arrival_time * 1e9),
                remote_request_id=transfer.get("remote_request_id"),
                remote_engine_id=transfer.get("remote_engine_id"),
                remote_port=transfer.get("remote_port"),
                remote_prompt_tokens=transfer.get("remote_num_tokens"),
                transfer_eligible=bool(transfer.get("do_remote_prefill")),
            )
        return super().add_request(request)

    def _set_kv_fetch_stage(self, request, stage):
        super()._set_kv_fetch_stage(request, stage)
        state = self._trace_requests.get(request.request_id)
        if state is not None and state["kv_stage"] != stage:
            state["kv_stage"] = stage
            self._trace_event(
                request.request_id, "kv_fetch_stage",
                stage=stage, computed_tokens=request.num_computed_tokens,
            )

    def update_from_output(self, scheduler_output, model_runner_output):
        outputs = super().update_from_output(scheduler_output, model_runner_output)
        if not self._trace_requests:
            return outputs
        for batch in outputs.values():
            for output in batch.outputs:
                request_id = output.request_id
                state = self._trace_requests.get(request_id)
                if state is None:
                    continue
                for event in output.events or ():
                    self._trace_event(request_id, event.type.name.lower(), event.timestamp)
                token_count = len(output.new_token_ids)
                if token_count and not state["output_tokens"]:
                    self._trace_event(request_id, "first_engine_token", batch.timestamp)
                state["output_tokens"] += token_count
                prefill = output.prefill_stats
                if prefill is not None:
                    self._trace_event(
                        request_id, "prefill_accounted", batch.timestamp,
                        computed_tokens=prefill.num_computed_tokens,
                        local_cached_tokens=prefill.num_local_cached_tokens,
                        external_cached_tokens=prefill.num_external_cached_tokens,
                    )
                if output.finish_reason is not None:
                    self._trace_event(
                        request_id, "engine_finished", batch.timestamp,
                        generated_tokens=state["output_tokens"], reason=str(output.finish_reason),
                    )
                    del self._trace_requests[request_id]
        return outputs


class _TraceSyncScheduler(_Trace, Scheduler):
    pass


class _TraceAsyncScheduler(_Trace, AsyncScheduler):
    pass


class TraceScheduler:
    """Resolve the same scheduler class as the uninstrumented pinned engine."""

    def __new__(cls, vllm_config, *args, **kwargs):
        asynchronous = vllm_config.scheduler_config.async_scheduling
        if not os.environ.get("CQ_PD_TRACE_PATH") or int(os.environ.get("CQ_PD_TRACE_LIMIT", "8")) <= 0:
            factory = AsyncScheduler if asynchronous else Scheduler
        else:
            factory = _TraceAsyncScheduler if asynchronous else _TraceSyncScheduler
        return factory(vllm_config, *args, **kwargs)
