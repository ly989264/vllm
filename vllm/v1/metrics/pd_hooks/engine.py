# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""EngineCore: the PD_DIAG_STARTUP scheduler line, core_summary[execution] per step
(synchronous and batch-queue paths), output identity and output batch ids.

Called from vllm/v1/engine/core.py. Functions that take ``self`` take the EngineCore.

``EngineCore.step`` and ``step_with_batch_queue`` are decorated (``step_scope``,
``batch_queue_scope``). ``schedule`` creates the step's summary and enters its
execution scope; the summary of every scheduled output is kept in a map keyed by
the output object, so the batch queue keeps its upstream tuples. ``resume`` (after
the queue pop) and ``complete_popped`` (after the popped output is processed) move
the execution scope between the queued steps; the decorators close the scope on
return and record the failure of every summary the call holds.
"""

from __future__ import annotations

import contextvars
import sys
from contextlib import ExitStack, contextmanager
from functools import wraps
from typing import TYPE_CHECKING

from vllm.logger import init_logger
from vllm.v1.metrics import pd_diagnostics as diag

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.engine import EngineCoreOutputs

# The startup line keeps the logger of vllm.v1.engine.core.
logger = init_logger("vllm.v1.engine.core")


def _status_of(exc: BaseException) -> str:
    return (
        "cancelled"
        if isinstance(exc, (KeyboardInterrupt, GeneratorExit))
        or type(exc).__name__ == "CancelledError"
        else "error"
    )


_PD_STARTUP_LOGGED = False


def _pd_startup_value(config, *path: str) -> str:
    try:
        value = config
        for name in path:
            value = getattr(value, name)
        return repr(value) if isinstance(value, bool) else "?"
    except Exception:
        return "?"


def _pd_startup_log_scheduler(scheduler: object) -> None:
    """One plain log line per process, not a [PD_DIAG] record: the scheduler class actually
    built, and vllm-ascend's scheduler switches if vllm-ascend is already loaded ("?" if not
    readable). Never raises."""
    global _PD_STARTUP_LOGGED
    try:
        if _PD_STARTUP_LOGGED:
            return
        _PD_STARTUP_LOGGED = True
        cls = type(scheduler)
        config = None
        try:
            ascend_config = sys.modules.get("vllm_ascend.ascend_config")
            if ascend_config is not None:
                config = ascend_config.get_ascend_config().scheduler_config
        except Exception:
            config = None
        logger.info(
            "PD_DIAG_STARTUP scheduler=%s.%s balance=%s recompute=%s dyntra_lb=%s "
            "batch_job=%s profiling_chunk=%s",
            cls.__module__,
            cls.__qualname__,
            _pd_startup_value(config, "enable_balance_scheduling"),
            _pd_startup_value(config, "recompute_scheduler_enable"),
            _pd_startup_value(config, "dyntra_lb_config", "enabled"),
            _pd_startup_value(config, "batch_job_sched_config", "enabled"),
            _pd_startup_value(config, "profiling_chunk_config", "enabled"),
        )
    except Exception:
        pass


def attach_output_identity(
    outputs: dict[int, EngineCoreOutputs], scheduler_output: SchedulerOutput
) -> None:
    # The popped scheduler output owns async results, even when a newer
    # execution has already been submitted on the same core thread.
    for batch in outputs.values():
        if batch.outputs or batch.finished_requests:
            if batch.output_batch_id is None:
                batch.output_batch_id = diag.new_id("output-batch")
            for output in batch.outputs:
                output.pd_execution_id = (
                    scheduler_output.pd_execution_id
                    if output.request_id in scheduler_output.num_scheduled_tokens
                    else None
                )
                output.output_batch_id = batch.output_batch_id


def schedule(self) -> tuple[SchedulerOutput, diag.Batch]:
    summary = diag.Batch(
        "core_summary",
        scope="execution",
        request_id=None,
        observation_id=None,
        external_req_id=None,
        parent_request_id=None,
        api_request_id=None,
        prompt_index=None,
        batch_shared=True,
    )
    try:
        with diag.collect(summary):
            output = self.scheduler.schedule(self._should_throttle_prefills())
        if output.pd_execution_id is None:
            output.pd_execution_id = diag.new_id("execution")
        summary.update(
            execution_id=output.pd_execution_id,
            request_ids=list(output.num_scheduled_tokens),
            engine_id=getattr(self.scheduler, "_pd_engine_id", None),
            dp_rank=self.vllm_config.parallel_config.data_parallel_index,
            no_forward=output.total_num_scheduled_tokens == 0,
        )
        return output, summary
    except BaseException as exc:
        summary.finish(
            status=(
                "cancelled"
                if isinstance(exc, (KeyboardInterrupt, GeneratorExit))
                or type(exc).__name__ == "CancelledError"
                else "error"
            ),
            error_type=type(exc).__name__,
            complete=False,
        )
        raise


@contextmanager
def execution_scope(
    self,
    output: SchedulerOutput,
    summary: diag.Batch,
):
    """Restore ownership from the actual queued execution object."""
    transfer = self.vllm_config.kv_transfer_config
    with (
        diag.collect(summary),
        diag.scope(
            request_id=None,
            observation_id=None,
            external_req_id=None,
            parent_request_id=None,
            api_request_id=None,
            prompt_index=None,
            batch_shared=True,
            execution_id=output.pd_execution_id,
            request_ids=list(output.num_scheduled_tokens),
            engine_id=getattr(self.scheduler, "_pd_engine_id", None),
            dp_rank=self.vllm_config.parallel_config.data_parallel_index,
            kv_role=transfer.kv_role if transfer is not None else None,
            no_forward=output.total_num_scheduled_tokens == 0,
        ),
    ):
        yield


def finish_failed(summary: diag.Batch, exc: BaseException) -> None:
    """EngineCore.step failed: close its execution summary."""
    summary.finish(
        status=_status_of(exc),
        error_type=type(exc).__name__,
        complete=False,
    )


def finish_batch_queue_failed(
    exc: BaseException, submitted_summary, completed_summary, batch_queue
) -> None:
    """EngineCore.step_with_batch_queue failed: close every summary it holds."""
    fields = dict(
        status=_status_of(exc),
        error_type=type(exc).__name__,
        complete=False,
    )
    if submitted_summary is not None:
        submitted_summary.finish(**fields)
    if completed_summary is not None:
        completed_summary.finish(**fields)
    for item in batch_queue:
        if len(item) > 3:
            item[3].finish(**fields)


def finish_queued_on_shutdown(batch_queue) -> None:
    for item in batch_queue or ():
        if len(item) > 3:
            item[3].finish(status="cancelled", completion="shutdown", complete=False)


# ---------------------------------------------------------------- decorated steps


def log_startup(scheduler) -> None:
    """EngineCore.__init__: the PD_DIAG_STARTUP scheduler line and the diag level line."""
    _pd_startup_log_scheduler(scheduler)
    diag.log_diag_level(logger, "engine_core")


class _StepFrame:
    """One decorated step call: the summaries it holds and its open execution scope."""

    __slots__ = ("stack", "submitted", "submitted_key", "completed")

    def __init__(self):
        self.stack = None
        self.submitted = None
        self.submitted_key = None
        self.completed = None


_FRAME: contextvars.ContextVar[_StepFrame | None] = contextvars.ContextVar(
    "pd_engine_step", default=None
)


def _queued(self) -> dict:
    """{id(scheduler_output): (scheduler_output, summary)} of this EngineCore."""
    queued = self.__dict__.get("_pd_queued")
    if queued is None:
        queued = self.__dict__["_pd_queued"] = {}
    return queued


def _enter(frame: _StepFrame, self, output, summary) -> None:
    stack = ExitStack()
    stack.enter_context(execution_scope(self, output, summary))
    frame.stack = stack


def _close(frame: _StepFrame, exc: BaseException | None = None) -> None:
    stack, frame.stack = frame.stack, None
    if stack is not None:
        if exc is None:
            stack.__exit__(None, None, None)
        else:
            stack.__exit__(type(exc), exc, exc.__traceback__)


def scheduled(self) -> SchedulerOutput:
    """Replaces ``self.scheduler.schedule(...)`` in both step functions: the step's
    summary (``schedule``), kept for this output, and its execution scope."""
    output, summary = schedule(self)
    frame = _FRAME.get()
    if frame is not None:
        _queued(self)[id(output)] = (output, summary)
        frame.submitted = summary
        frame.submitted_key = id(output)
        _enter(frame, self, output, summary)
    return output


def resume(self, scheduler_output) -> None:
    """step_with_batch_queue, after the pop: the popped output's execution scope."""
    frame = _FRAME.get()
    _close(frame)
    frame.completed = _queued(self)[id(scheduler_output)][1]
    _enter(frame, self, scheduler_output, frame.completed)


def complete_popped(self, scheduler_output, deferred_scheduler_output) -> None:
    """step_with_batch_queue, after the popped output is processed: its summary is
    complete; a deferred sample runs in the scope of the step just scheduled."""
    frame = _FRAME.get()
    _close(frame)
    frame.completed.finish()
    _queued(self).pop(id(scheduler_output), None)
    if deferred_scheduler_output is not None:
        _enter(frame, self, deferred_scheduler_output, frame.submitted)


def step_scope(step):
    """EngineCore.step: complete the step's summary on return, record it as failed
    on an exception."""

    @wraps(step)
    def wrapper(self, *args, **kwargs):
        frame = _StepFrame()
        token = _FRAME.set(frame)
        try:
            try:
                result = step(self, *args, **kwargs)
            except BaseException as exc:
                _close(frame, exc)
                if frame.submitted is not None:
                    _queued(self).pop(frame.submitted_key, None)
                    finish_failed(frame.submitted, exc)
                raise
            _close(frame)
            if frame.submitted is not None:
                _queued(self).pop(frame.submitted_key, None)
                frame.submitted.finish()
            return result
        finally:
            _FRAME.reset(token)

    return wrapper


def batch_queue_scope(step):
    """EngineCore.step_with_batch_queue: on an exception, record as failed the summary
    scheduled in this call, the popped one and every queued one."""

    @wraps(step)
    def wrapper(self, *args, **kwargs):
        frame = _StepFrame()
        token = _FRAME.set(frame)
        try:
            try:
                result = step(self, *args, **kwargs)
            except BaseException as exc:
                _close(frame, exc)
                fields = dict(
                    status=_status_of(exc),
                    error_type=type(exc).__name__,
                    complete=False,
                )
                if frame.submitted is not None:
                    frame.submitted.finish(**fields)
                if frame.completed is not None:
                    frame.completed.finish(**fields)
                queued = _queued(self)
                for item in self.batch_queue or ():
                    entry = queued.get(id(item[1]))
                    if entry is not None:
                        entry[1].finish(**fields)
                raise
            _close(frame)
            return result
        finally:
            _FRAME.reset(token)

    return wrapper


def shutdown_scope(shutdown):
    """EngineCore.shutdown: steps still queued end as cancelled."""

    @wraps(shutdown)
    def wrapper(self, *args, **kwargs):
        queued = _queued(self)
        for item in self.batch_queue or ():
            entry = queued.get(id(item[1]))
            if entry is not None:
                entry[1].finish(
                    status="cancelled", completion="shutdown", complete=False
                )
        return shutdown(self, *args, **kwargs)

    return wrapper


class _OutputQueue:
    __slots__ = ("core",)

    def __init__(self, core):
        self.core = core

    def put_nowait(self, item) -> None:
        client_index, outputs = item
        enqueue_output(self.core, client_index, outputs)


def output_queue(self) -> _OutputQueue:
    """``pd_hooks.engine.output_queue(self).put_nowait((client_index, outputs))``:
    the output batch id, then the EngineCore output queue."""
    return _OutputQueue(self)


def enqueue_output(self, client_index: int, outputs: EngineCoreOutputs) -> None:
    if (
        client_index != -1
        and outputs.utility_output is None
        and (outputs.outputs or outputs.finished_requests)
        and outputs.output_batch_id is None
    ):
        outputs.output_batch_id = diag.new_id("output-batch")
    for output in outputs.outputs:
        output.output_batch_id = outputs.output_batch_id
    self.output_queue.put_nowait((client_index, outputs))
