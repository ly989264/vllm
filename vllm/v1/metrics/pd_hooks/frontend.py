# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Frontend (AsyncLLM): api_summary per submission or stream input, the add_request
send stage, the request boundary of a request without one, failure terminals.

Called from vllm/v1/engine/async_llm.py. Functions that take ``self`` take the AsyncLLM;
their bodies are the former AsyncLLM methods.
"""

from __future__ import annotations

import asyncio
import time
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from vllm.exceptions import GracefulHTTPError, VLLMClientError
from vllm.v1.metrics import pd_diagnostics as diag

if TYPE_CHECKING:
    from vllm.v1.engine import EngineCoreRequest

_IDENTITY_KEYS = (
    "observation_id",
    "external_req_id",
    "api_request_id",
    "submission_id",
    "parent_request_id",
    "prompt_index",
    "choice_index",
)


@contextmanager
def api_submission(request_id: str, *, stream_input: bool = False):
    """Close only this frontend lifecycle, never await later request evidence."""
    frontend = diag.current_batch()
    submission_id = diag.new_id("api_submission")
    owner = diag.Batch(
        "api_summary",
        scope="engine_input" if stream_input else "engine_submission",
        external_req_id=request_id,
        submission_id=submission_id,
        official_status="pending",
        request_completion="pending",
    )
    if frontend is not None:
        frontend.add_link(
            "engine_input" if stream_input else "engine_submission",
            submission_id=submission_id,
            external_req_id=request_id,
        )
        owner.add_link(
            "frontend",
            observation_id=diag.current().get("observation_id"),
            submission_id=diag.current().get("submission_id"),
        )
    status = "accepted"
    error_type = None
    try:
        with diag.scope(submission_id=submission_id), diag.collect(owner):
            yield owner
    except BaseException as exc:
        status = (
            "cancelled"
            if isinstance(exc, (asyncio.CancelledError, GeneratorExit))
            else "rejected"
            if isinstance(exc, (VLLMClientError, GracefulHTTPError))
            else "error"
        )
        error_type = type(exc).__name__
        raise
    finally:
        if status == "accepted" and owner.fields.get("input_status") is not None:
            status = owner.fields["input_status"]
            error_type = owner.fields.get("input_error_type")
        owner.finish(
            status=status,
            complete=status == "accepted",
            error_type=error_type,
            completion="input_closed" if stream_input else "submission_returned",
        )


def submission_identity(submission: diag.Batch) -> dict[str, Any] | None:
    """Identity of an EngineCoreRequest passed in directly, from its submission."""
    return {
        key: submission.fields[key]
        for key in _IDENTITY_KEYS
        if submission.fields.get(key) is not None
    } or None


def batch_identity(owner: diag.Batch | None) -> dict[str, Any] | None:
    """Identity an EngineCoreRequest built by InputProcessor carries (None without owner)."""
    return {
        key: owner.fields[key]
        for key in _IDENTITY_KEYS
        if owner is not None and owner.fields.get(key) is not None
    } or None


def watch_add_request_send(future) -> None:
    """AsyncMPClient: the add_request send of the observed submission, if any."""
    observation = diag.current_add_request_send()
    if observation is not None:
        observation.watch(future)


def with_context_snapshot(process_in_executor):
    """InputProcessor.process_inputs_async: the diagnostics context and owner are
    snapshotted explicitly before crossing the renderer's executor boundary."""

    async def process_inputs_async(*args, **kwargs):
        # Snapshot explicitly before crossing the executor boundary.
        return await process_in_executor(
            diag.current(), diag.current_batch(), *args, **kwargs
        )

    return process_inputs_async


def link_request_id(request) -> None:
    """InputProcessor.assign_request_id: link the internal id to the submission."""
    owner = diag.current_batch()
    if owner is not None:
        owner.add_link(
            "request_id",
            request_id=request.request_id,
            external_req_id=request.external_req_id,
        )


def child_identity(request, parent_request, idx: int) -> dict[str, Any]:
    """Identity of child ``idx`` of an n>1 fan-out."""
    return {
        **(request.pd_identity or {}),
        "parent_request_id": parent_request.request_id,
        "choice_index": idx,
    }


def link_child(submission, request_id, parent_request, child_request, idx) -> None:
    submission.add_link(
        "request_child",
        request_id=request_id,
        parent_request_id=parent_request.request_id,
        external_req_id=child_request.external_req_id,
        choice_index=idx,
    )


def default_tokenization(request, parent_req) -> None:
    """A request without a tokenizer boundary gets one at local registration.

    n>1 children share the parent's boundary; failures are recorded by the fan-out.
    """
    if parent_req is None and getattr(request, "pd_tokenization", None) is None:
        request.pd_tokenization = {
            **diag.clock_domain(),
            "boundary_id": diag.new_id("request_ready"),
            "end_ns": time.monotonic_ns(),
            "status": "missing",
            "reason": "no_tokenizer_boundary",
            "source": "local_registration_entry",
        }


def input_failed(input_batch: diag.Batch, status: str, error: BaseException) -> None:
    """A stream input ended by cancellation or an error."""
    input_batch.update(
        input_status=status,
        input_error_type=type(error).__name__,
    )


async def send_engine_request(
    self,
    request: EngineCoreRequest,
    owner: diag.Batch | None,
    *,
    accounted: dict[str, int] | None = None,
) -> None:
    """Measure this input through local ZMQ ADD completion, before other work."""
    if owner is None:
        await self.engine_core.add_request_async(request)
        return
    boundary = getattr(request, "pd_tokenization", None) or {}
    valid_domain = all(
        boundary.get(key) == value for key, value in diag.clock_domain().items()
    )
    start = boundary.get("end_ns") if valid_domain else None
    true_boundary = start is not None and boundary.get("status") == "ok"
    reason = boundary.get("reason")
    if start is None:
        start = time.monotonic_ns()
        reason = "foreign_clock_domain" if boundary else "no_tokenizer_boundary"
    scope = (
        "tokenizer_end_to_zmq_send"
        if true_boundary
        else "alternative_boundary_to_zmq_send"
    )
    status, error_type = "ok", None
    try:
        with diag.track_add_request_send() as send:
            await self.engine_core.add_request_async(request)
    except BaseException as exc:
        status = (
            "cancelled"
            if isinstance(exc, (asyncio.CancelledError, GeneratorExit))
            else "error"
        )
        error_type = type(exc).__name__
        raise
    finally:
        end = send.end_ns
        if end is not None:
            # Coordinator/output work can fail after ADD was accepted. That
            # failure belongs to submission, not to this completed send.
            status, error_type = send.status, send.error_type
        else:
            end = time.monotonic_ns()
            scope = (
                "tokenizer_end_to_submission_exit_without_send"
                if true_boundary
                else "alternative_boundary_to_submission_exit_without_send"
            )
            if status == "ok":
                status = "missing"
                reason = "zmq_send_boundary_unavailable"
        boundary_id = boundary.get("boundary_id", request.request_id)
        # n>1 children share preparation. Retain each full range as
        # evidence, but charge only the union to the submission total.
        charged_start = max(start, (accounted or {}).get(boundary_id, start))
        if accounted is not None:
            accounted[boundary_id] = end
        owner.add_stage(
            "add_request",
            start_ns=charged_start,
            end_ns=end,
            status=status,
            error_type=error_type,
            source="AsyncMPClient.input_socket.send_multipart",
            timing_scope=scope,
            send_completed=send.status == "ok",
            aggregation="union_per_input_boundary",
            boundary_status=boundary.get("status", "missing"),
            reason=reason,
        )
        owner.add_link(
            "add_request_send",
            request_id=request.request_id,
            boundary_source=boundary.get("source", "send_entry"),
            boundary_id=boundary_id,
            start_ns=start,
            end_ns=end,
            duration_ns=end - start,
            accounted_start_ns=charged_start,
            accounted_duration_ns=end - charged_start,
            timing_scope=scope,
            send_completed=send.status == "ok",
            status=status,
            error_type=error_type,
            boundary_status=boundary.get("status", "missing"),
            reason=reason,
            shared_preparation=accounted is not None,
        )


def record_failure(self, request_id: str, error: BaseException) -> None:
    """Close existing request owners before the original abort removes them."""
    status = (
        "cancelled"
        if isinstance(error, (asyncio.CancelledError, GeneratorExit))
        else "error"
    )
    parent = self.output_processor.parent_requests.get(request_id)
    request_ids = tuple(parent.child_requests) if parent else (request_id,)
    for internal_id in request_ids:
        state = self.output_processor.request_states.get(internal_id)
        if state is not None:
            self.output_processor._emit_request_terminal(
                state,
                status,
                error_type=type(error).__name__,
            )
