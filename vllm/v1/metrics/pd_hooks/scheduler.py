# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler and KV cache manager: the core_summary[execution] batch, manager call
ranges, execution counts and the D-side kv_ready_wait rounds; on a decode node also the
PD_DIAG_SCHED log line of the steps that are not uniform (see _sched_line).

Called from vllm/v1/core/sched/scheduler.py and vllm/v1/core/kv_cache_manager.py.
"""

from __future__ import annotations

import threading
import time
from functools import wraps

from vllm.logger import init_logger
from vllm.v1.metrics import pd_diagnostics as diag
from vllm.v1.metrics.pd_hooks import request as pd_req

logger = init_logger(__name__)

# PD_DIAG_SCHED: a plain log line (no [PD_DIAG] prefix, so it reaches serving.log and the node filter ignores it),
# written on a decode node before the step runs. A step where a request leaves the KV wait is always written; a step
# written only because its requests do not all have 1 + (speculative tokens of this step) tokens takes a token from
# this bucket. The line stays at INFO: the site's scene check counts WARNING-or-higher lines containing PD_DIAG as
# patch errors.
_SCHED_BUCKET_SIZE = 10.0
_SCHED_BUCKET_RATE = 2.0  # tokens per second
_sched_bucket = [_SCHED_BUCKET_SIZE, time.monotonic(), 0]  # tokens, last refill, suppressed lines
_sched_bucket_lock = threading.Lock()


def _sched_line(sched, output, execution_id: str, kv_ready: int) -> None:
    try:
        if not sched._pd_decode:
            return
        counts = list(output.num_scheduled_tokens.values())
        if not counts:
            return
        uniform = 1 + getattr(output, "num_spec_tokens_to_schedule", sched.num_spec_tokens)
        uneven = any(n != uniform for n in counts)
        if not kv_ready and not uneven:
            return
        with _sched_bucket_lock:
            if not kv_ready:
                now = time.monotonic()
                tokens = min(_SCHED_BUCKET_SIZE,
                             _sched_bucket[0] + (now - _sched_bucket[1]) * _SCHED_BUCKET_RATE)
                _sched_bucket[1] = now
                if tokens < 1.0:
                    _sched_bucket[0] = tokens
                    _sched_bucket[2] += 1
                    return
                _sched_bucket[0] = tokens - 1.0
            suppressed, _sched_bucket[2] = _sched_bucket[2], 0
        logger.info(
            "PD_DIAG_SCHED execution_id=%s dp_rank=%s total=%d reqs=%d min=%d max=%d kv_ready=%d suppressed=%d",
            execution_id, sched.parallel_config.data_parallel_index, output.total_num_scheduled_tokens,
            len(counts), min(counts), max(counts), kv_ready, suppressed,
        )
    except Exception:
        pass


def _status_of(exc: BaseException) -> str:
    return (
        "cancelled"
        if isinstance(exc, (KeyboardInterrupt, GeneratorExit))
        or type(exc).__name__ == "CancelledError"
        else "error"
    )


# ---------------------------------------------------------------- KV cache manager


def pd_range(stage: str):
    """Keep actual manager call ranges separate from scheduler residual time."""

    def decorate(method):
        if diag.hooked_decoration(method):
            return method

        @wraps(method)
        def observed(self, *args, **kwargs):
            outer = self._pd_range_depth == 0
            self._pd_range_depth += 1
            start_ns = time.monotonic_ns()
            status = "ok"
            error_type = None
            try:
                result = method(self, *args, **kwargs)
                if stage == "alloc" and result is None:
                    status = "unavailable"
                return result
            except BaseException as exc:
                status = _status_of(exc)
                error_type = type(exc).__name__
                raise
            finally:
                end_ns = time.monotonic_ns()
                self._pd_range_depth -= 1
                if outer:
                    self.pd_stage_ns[stage] = (
                        self.pd_stage_ns.get(stage, 0) + end_ns - start_ns
                    )
                    batch = diag.current_batch()
                    if batch is not None and stage in ("lookup", "alloc"):
                        batch.add_stage(
                            stage,
                            start_ns=start_ns,
                            end_ns=end_ns,
                            status=status,
                            error_type=error_type,
                        )

        return observed

    return decorate


# ---------------------------------------------------------------- Scheduler


def init_decode(sched, vllm_config) -> None:
    """D only: kv_ready_wait rounds (stages.kv_ready_wait of core_summary[request]).

    Decided once, after the KV connector and vllm-ascend's config are set up.
    """
    # V21 writes no record: _pd_decode, _pd_kv_ready_open and the external lookup counters are the
    # state base every kv_ready point and the lookup stage of this side read, so they are not gated
    # (C35, STAGE_B_GATING). The counters are initialized here and not only at the start of a
    # decorated step: with V20 recording on the node side the step is not decorated here, and the
    # lookup of V29 still runs in the image and still adds to them.
    sched._pd_decode = diag.is_pd_decode(vllm_config)
    sched._pd_kv_ready_open = []
    sched._pd_external_lookup_ns = 0
    sched._pd_external_lookup_calls = 0


def schedule_scope(schedule):
    """Scheduler.schedule: one core_summary[execution] around the whole call."""

    if diag.hooked_decoration(schedule):
        return schedule

    @wraps(schedule)
    def wrapper(sched, *args, **kwargs):
        return _scheduled(sched, schedule, args, kwargs)

    return wrapper


def _scheduled(sched, schedule, args, kwargs):
    execution_id = diag.new_id("execution")
    transfer = sched.vllm_config.kv_transfer_config
    summary = diag.current_batch()
    owned = summary is None
    if owned:
        summary = diag.Batch("core_summary", scope="execution")
    identity = dict(
        request_id=None,
        observation_id=None,
        external_req_id=None,
        parent_request_id=None,
        api_request_id=None,
        prompt_index=None,
        execution_id=execution_id,
        request_ids=[],
        engine_id=sched._pd_engine_id,
        batch_shared=True,
        dp_rank=sched.parallel_config.data_parallel_index,
        kv_role=transfer.kv_role if transfer is not None else None,
        role="unknown",
    )
    summary.update(**identity)
    sched.kv_cache_manager.pd_stage_ns.clear()
    sched._pd_external_lookup_ns = 0
    sched._pd_external_lookup_calls = 0
    start_ns = time.monotonic_ns()
    status = "ok"
    error_type = None
    with diag.scope(**identity), diag.collect(summary):
        try:
            output = schedule(sched, *args, **kwargs)
            kv_ready = 0
            if sched._pd_kv_ready_open:
                kv_ready = kv_ready_scheduled(sched, output, start_ns, execution_id)
            summary.update(
                request_ids=list(output.num_scheduled_tokens),
                num_scheduled_tokens=dict(output.num_scheduled_tokens),
                total_num_scheduled_tokens=output.total_num_scheduled_tokens,
                no_forward=output.total_num_scheduled_tokens == 0,
            )
            _sched_line(sched, output, execution_id, kv_ready)
            return output
        except BaseException as exc:
            status = _status_of(exc)
            error_type = type(exc).__name__
            raise
        finally:
            end_ns = time.monotonic_ns()
            elapsed = end_ns - start_ns
            measured = sum(sched.kv_cache_manager.pd_stage_ns.values())
            summary.add_stage(
                "schedule",
                start_ns=start_ns,
                end_ns=end_ns,
                status=status,
                error_type=error_type,
            )
            summary.add_stage(
                "other",
                duration_ns=elapsed - measured - sched._pd_external_lookup_ns,
                source=(
                    "schedule_minus_nonoverlapping_manager_and_external_lookup_ranges"
                ),
                timing_scope="schedule_residual",
            )
            for stage in ("lookup", "alloc"):
                if stage not in sched.kv_cache_manager.pd_stage_ns and (
                    stage != "lookup" or not sched._pd_external_lookup_calls
                ):
                    summary.add_stage(stage, calls=0, status="skipped")
            if owned or status != "ok":
                summary.finish(
                    status=status, error_type=error_type, complete=status == "ok"
                )


class external_lookup:
    """with-block around connector.get_num_new_matched_tokens: one lookup stage."""

    __slots__ = ("sched", "start")

    def __init__(self, sched):
        self.sched = sched

    def __enter__(self):
        self.start = time.monotonic_ns()

    def __exit__(self, exc_type, exc, tb):
        lookup_status = "ok"
        lookup_error = None
        if exc is not None:
            lookup_status = _status_of(exc)
            lookup_error = type(exc).__name__
        lookup_end = time.monotonic_ns()
        # A scheduler built before this version, or one whose step is not decorated here because
        # V20 records on the node side, has no counters of its own: the lookup still measures, and
        # the step that reads them is not this side's (C35, G4, G5).
        self.sched._pd_external_lookup_ns = (
            getattr(self.sched, "_pd_external_lookup_ns", 0) + lookup_end - self.start
        )
        self.sched._pd_external_lookup_calls = (
            getattr(self.sched, "_pd_external_lookup_calls", 0) + 1
        )
        batch = diag.current_batch()
        if batch is not None:
            batch.add_stage(
                "lookup",
                start_ns=self.start,
                end_ns=lookup_end,
                status=lookup_status,
                error_type=lookup_error,
            )
        return False


def after_schedule(
    sched,
    num_scheduled_tokens,
    scheduled_spec_decode_tokens,
    scheduler_output,
    preempted_reqs,
    total_num_scheduled_tokens,
) -> None:
    """Execution count of each scheduled request, before _update_after_schedule.

    The step's record keeps only the fields it writes (request_ids).
    """
    for request_id, scheduled_tokens in num_scheduled_tokens.items():
        request = sched.requests[request_id]
        request.pd_execution_id = scheduler_output.pd_execution_id
        request.pd_executions += 1
        if (
            scheduled_tokens > 0
            and request.num_computed_tokens >= request.num_prompt_tokens
        ):
            request.pd_decode_steps += 1
    if not diag.point_hooked("V23"):
        batch = diag.current_batch()
        if batch is not None:
            batch.update(request_ids=list(num_scheduled_tokens))


def add_request_identity(sched, request) -> None:
    """Engine, DP rank and KV role join the request's identity at add_request.

    V25 writes no record here: the identity and the queue start of request.queue_transition are the
    state base of every later record of this request, so they are not gated (C35, STAGE_B_GATING).
    """
    transfer = sched.vllm_config.kv_transfer_config
    request.pd_identity = {
        **request.pd_identity,
        "engine_id": sched._pd_engine_id,
        "dp_rank": sched.parallel_config.data_parallel_index,
        "kv_role": transfer.kv_role if transfer is not None else None,
    }


def shutdown(sched) -> None:
    if diag.point_hooked("V20"):
        return
    from vllm.v1.request import RequestStatus

    for request in sched.requests.values():
        if sched._pd_decode:
            kv_ready_finish(sched, request, RequestStatus.FINISHED_ABORTED)
        pd_req.queue_transition(request, "finished", completion="shutdown")


def kv_ready_promoted(sched, request) -> None:
    """D: back to WAITING/PREEMPTED after the KV of a request arrived."""
    if diag.point_hooked("V27"):
        return
    if sched._pd_decode:
        pd_req.kv_ready_transition(
            request,
            "promoted",
            load_failed=request.request_id in sched.failed_recving_kv_req_ids,
        )


def kv_ready_seen(sched, req_id: str, req) -> None:
    """D: KV ready seen while WAITING_FOR_REMOTE_KVS opens a kv_ready_wait round.

    Called before req_id joins finished_recving_kv_req_ids.
    """
    if sched._pd_decode and req_id not in sched.finished_recving_kv_req_ids:
        state = req.pd_kv_ready
        was_open = state is not None and state["open"] is not None
        pd_req.kv_ready_transition(
            req,
            "ready", load_failed=req.request_id in sched.failed_recving_kv_req_ids
        )
        if not was_open:
            sched._pd_kv_ready_open.append(req)


def kv_ready_scheduled(sched, output, start_ns: int, execution_id: str) -> int:
    """Close the rounds of requests this schedule() call runs, at its start; the number closed."""
    from vllm.v1.request import RequestStatus

    scheduled = output.num_scheduled_tokens
    still_open = []
    closed = 0
    for request in sched._pd_kv_ready_open:
        state = request.pd_kv_ready
        if state is None or state["open"] is None:
            continue
        if (
            request.status == RequestStatus.RUNNING
            and request.request_id in scheduled
        ):
            pd_req.kv_ready_transition(
                request,
                "scheduled", now_ns=start_ns, execution_id=execution_id
            )
            closed += 1
        else:
            still_open.append(request)
    sched._pd_kv_ready_open = still_open
    return closed


def kv_load_failed(sched, failed_kv_load_req_ids) -> None:
    if failed_kv_load_req_ids and sched._pd_decode:
        from vllm.v1.request import RequestStatus

        for req_id in failed_kv_load_req_ids:
            request = sched.requests.get(req_id)
            if (
                request is not None
                and request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
            ):
                pd_req.kv_ready_transition(request, "load_failed")


def kv_ready_finish(sched, request, finished_status) -> None:
    if not sched._pd_decode:
        return
    from vllm.v1.request import RequestStatus

    waiting = request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    if waiting or request.pd_kv_ready is not None:
        pd_req.kv_ready_transition(
            request,
            "error"
            if finished_status == RequestStatus.FINISHED_ERROR
            else "cancelled"
            if finished_status == RequestStatus.FINISHED_ABORTED
            else "missing",
            waiting_for_kv=waiting,
            load_failed=request.request_id in sched.failed_recving_kv_req_ids,
        )


def lookup(sched, get_num_new_matched_tokens):
    """``pd_hooks.scheduler.lookup(self, connector.get_num_new_matched_tokens)(...)``:
    one external lookup measured by external_lookup."""

    if diag.point_hooked("V29"):
        return get_num_new_matched_tokens

    def call(*args, **kwargs):
        with external_lookup(sched):
            return get_num_new_matched_tokens(*args, **kwargs)

    return call
