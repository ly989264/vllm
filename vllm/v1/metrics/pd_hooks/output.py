# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Output processor and request statistics: api_summary[request], the detokenize
stage and the request terminal.

Called from vllm/v1/engine/output_processor.py and vllm/v1/metrics/stats.py.
``OutputProcessor.process_outputs`` is decorated with ``outputs_scope``: a request
whose terminal was emitted by ``begin_terminal`` and not yet closed by
``end_terminal`` is recorded as failed and closed if the call raises.
Functions that take ``self`` take the RequestState (init_state) or the
OutputProcessor; ``req_state`` is a RequestState.
"""

from __future__ import annotations

import asyncio
import contextvars
from functools import wraps
from time import monotonic_ns
from typing import Any

from vllm.v1.metrics import pd_diagnostics as diag


def init_state(
    self, request_id, external_req_id, parent_req, request_index, log_stats, pd_identity
) -> None:
    """RequestState.__init__: the request's api_summary[request] batch and counters.

    V58 writes no record: this summary is the state base the terminal points that stay in the image
    for the whole of phase 1 (V60, V61, V62, V64, tier 3) write and close, so it is neither gated
    nor built silent (C35, STAGE_B_GATING). Silencing it here would stop the request's summary
    altogether, since the hook of V58 runs only when the request is created.
    """
    identity = {
        "observation_id": (
            pd_identity.get("observation_id")
            if pd_identity is not None
            else diag.current().get("observation_id")
        ),
        "request_id": request_id,
        "submission_id": (
            pd_identity.get("submission_id")
            if pd_identity is not None
            else diag.current().get("submission_id")
        ),
        "external_req_id": external_req_id,
        "parent_request_id": parent_req.request_id if parent_req else None,
        "choice_index": request_index,
    }
    self.pd_batch = diag.Batch(
        "api_summary",
        scope="request",
        official_status="unavailable" if log_stats else "missing",
        **identity,
    )
    self.pd_batch.add_link(
        "frontend",
        observation_id=identity["observation_id"],
        submission_id=identity["submission_id"],
    )
    self.pd_detokenize_ns = 0
    self.pd_detokenize_calls = 0
    self.pd_detokenize_tokens = 0
    self.pd_detokenize_ranges: list[dict[str, Any]] = []
    self.pd_detokenize_ranges_dropped = 0
    self.pd_terminal_emitted = False
    self.pd_detokenize_errors = 0
    self.pd_detokenize_status = "ok"
    self.pd_terminal_status = None


def link_stats(self) -> None:
    """The request's stats point at the same summary (V58's state base, and the V67 field it is
    written to). Not gated: the summary above goes silent instead (C35, STAGE_B_GATING)."""
    if self.stats is not None:
        self.stats.pd_batch = self.pd_batch


def link_engine_request(request_id, req_state, parent_req, request_index) -> None:
    if diag.point_hooked("V59"):
        return
    owner = diag.current_batch()
    if owner is not None:
        owner.add_link(
            "engine_request",
            request_id=request_id,
            external_req_id=req_state.external_req_id,
            parent_request_id=parent_req.request_id if parent_req else None,
            choice_index=request_index,
        )


class detokenize_span:
    """with-block around one detokenizer update of a request."""

    __slots__ = ("req_state", "output", "new_token_ids", "start")

    def __init__(self, req_state, engine_core_output, new_token_ids):
        self.req_state = req_state
        self.output = engine_core_output
        self.new_token_ids = new_token_ids

    def __enter__(self):
        self.start = monotonic_ns()

    def __exit__(self, exc_type, exc, tb):
        req_state = self.req_state
        engine_core_output = self.output
        new_token_ids = self.new_token_ids
        detokenize_start = self.start
        detokenize_error = None
        if exc is not None:
            detokenize_error = exc
            req_state.pd_detokenize_errors += 1
            req_state.pd_detokenize_status = (
                "cancelled"
                if isinstance(exc, (asyncio.CancelledError, GeneratorExit))
                else "error"
            )
        detokenize_end = monotonic_ns()
        detokenize_duration = detokenize_end - detokenize_start
        req_state.pd_detokenize_ns += detokenize_duration
        if len(req_state.pd_detokenize_ranges) < 64:
            req_state.pd_detokenize_ranges.append(
                {
                    "start_ns": detokenize_start,
                    "end_ns": detokenize_end,
                    "duration_ns": detokenize_duration,
                    "execution_id": engine_core_output.pd_execution_id,
                }
            )
        else:
            req_state.pd_detokenize_ranges_dropped += 1
        req_state.pd_detokenize_calls += 1
        req_state.pd_detokenize_tokens += len(new_token_ids)
        if detokenize_error is not None:
            emit_request_terminal(
                req_state,
                "cancelled"
                if type(detokenize_error).__name__ == "CancelledError"
                or isinstance(detokenize_error, GeneratorExit)
                else "error",
                error_type=type(detokenize_error).__name__,
            )
        return False


def terminal_failed(req_state, exc: BaseException) -> None:
    """Finishing a request raised: its terminal status, set before the batch closes."""
    req_state.pd_terminal_status = (
        "cancelled"
        if type(exc).__name__ == "CancelledError"
        or isinstance(exc, GeneratorExit)
        else "error"
    )
    owner = getattr(req_state, "pd_batch", None)
    if owner is not None:
        owner.update(error_type=type(exc).__name__)


def emit_request_terminal(
    req_state,
    status: str,
    error_type: str | None = None,
    *,
    finish: bool = True,
) -> None:
    owner = getattr(req_state, "pd_batch", None)
    if owner is None or getattr(req_state, "pd_terminal_emitted", True):
        # No state base of V58 in this image, or the terminal was recorded already: with the state
        # gone the node side owns this request's summary, and nothing is written here (C35).
        return
    req_state.pd_terminal_emitted = True
    req_state.pd_terminal_status = status
    owner.add_stage(
        "detokenize",
        duration_ns=req_state.pd_detokenize_ns
        if req_state.pd_detokenize_calls
        else None,
        calls=req_state.pd_detokenize_calls,
        status=req_state.pd_detokenize_status
        if req_state.pd_detokenize_calls
        else "skipped",
        exceptions=req_state.pd_detokenize_errors,
        input_tokens=req_state.pd_detokenize_tokens,
        ranges=req_state.pd_detokenize_ranges,
        dropped_ranges=req_state.pd_detokenize_ranges_dropped,
        complete=not req_state.pd_detokenize_ranges_dropped,
        range_source="incremental_detokenizer_update",
        range_timing_scope="per_call_inside_request_terminal_cumulative",
        source="request_state_terminal_cumulative",
        timing_scope="terminal_cumulative_outside_official_first_token_endpoint",
    )
    owner.update(
        terminal={
            "status": status,
            "error_type": error_type,
            "detokenize_duration_ns": req_state.pd_detokenize_ns,
            "detokenize_calls": req_state.pd_detokenize_calls,
            "detokenize_input_tokens": req_state.pd_detokenize_tokens,
            "source": "request_state",
        },
        error_type=error_type,
        native_stats_available=req_state.stats is not None,
    )
    if finish:
        finish_request(req_state)

def rejected(req_state, error) -> None:
    """process_outputs, a request the engine rejected on arrival (e.g. a paused engine), before _finish_request:
    its terminal record with status error. Nothing was run, so there is no first-token time. Never raises."""
    try:
        emit_request_terminal(req_state, "error", error_type=type(error.to_exception()).__name__)
    except Exception:
        pass


def finish_request(req_state) -> None:
    owner = getattr(req_state, "pd_batch", None)
    if owner is None:
        return
    status = req_state.pd_terminal_status
    owner.finish(
        status=status,
        complete=status not in ("error", "abort", "cancelled"),
        completion="request_state_terminal",
        **diag.diag_level_fields(),
    )


def finished_request_stats(req_stats, request_id, finish_reason, finished_req) -> None:
    """IterationStats.update_from_finished_request: request_summary of a finished request."""
    if diag.point_hooked("V68"):
        return
    if req_stats.pd_batch is not None:
        req_stats.pd_batch.capture(
            "request_summary",
            request_id=request_id,
            source="stats.IterationStats.update_from_finished_request",
            unit="seconds",
            status=str(finish_reason),
            time_to_first_token=req_stats.first_token_latency,
            e2e_latency=finished_req.e2e_latency,
            queued_time=finished_req.queued_time,
            prefill_time=finished_req.prefill_time,
            inference_time=finished_req.inference_time,
            decode_time=finished_req.decode_time,
            mean_time_per_output_token=finished_req.mean_time_per_output_token,
            num_prompt_tokens=finished_req.num_prompt_tokens,
            num_generation_tokens=finished_req.num_generation_tokens,
            num_preemptions=finished_req.num_preemptions,
            num_cached_tokens=finished_req.num_cached_tokens,
            first_token_observed=(
                req_stats.num_generation_tokens > 0
                and req_stats.first_token_ts != 0.0
            ),
            native_ttft_source="frontend_iteration_wall_minus_arrival_wall",
            response_time_to_first_token=finished_req.prefill_time,
            native_response_ttft_source="first_token_ts_minus_scheduled_ts",
        )
        req_stats.pd_batch.update(official_status="complete")


# ---------------------------------------------------------------- process_outputs


def detokenize(req_state, engine_core_output, update):
    """``pd_hooks.output.detokenize(req_state, output, detokenizer.update)(ids, ...)``:
    one detokenizer update measured by detokenize_span."""

    if diag.point_hooked("V63"):
        return update

    def call(new_token_ids, *args, **kwargs):
        with detokenize_span(req_state, engine_core_output, new_token_ids):
            return update(new_token_ids, *args, **kwargs)

    return call


_TERMINAL: contextvars.ContextVar[list | None] = contextvars.ContextVar(
    "pd_output_terminal", default=None
)


def outputs_scope(process_outputs):
    """OutputProcessor.process_outputs: close a request whose finishing raised."""

    if diag.hooked_decoration(process_outputs):
        return process_outputs

    @wraps(process_outputs)
    def wrapper(self, *args, **kwargs):
        pending: list = []
        token = _TERMINAL.set(pending)
        try:
            return process_outputs(self, *args, **kwargs)
        except BaseException as exc:
            if pending:
                req_state = pending.pop()
                try:
                    terminal_failed(req_state, exc)
                    raise
                finally:
                    finish_request(req_state)
            raise
        finally:
            _TERMINAL.reset(token)

    return wrapper


def begin_terminal(req_state, status: str) -> None:
    """process_outputs: the request finished; its terminal, closed by end_terminal."""
    emit_request_terminal(req_state, status, finish=False)
    pending = _TERMINAL.get()
    if pending is not None:
        pending.append(req_state)


def end_terminal(req_state) -> None:
    """process_outputs: the finished request's statistics are done; close it."""
    pending = _TERMINAL.get()
    if pending:
        pending.pop()
    finish_request(req_state)
