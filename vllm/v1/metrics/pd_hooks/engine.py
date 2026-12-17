# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""EngineCore: the PD_DIAG_STARTUP scheduler line, core_summary[execution] per step
(synchronous and batch-queue paths) and output identity.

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
import time
from contextlib import ExitStack, contextmanager
from functools import wraps
from typing import TYPE_CHECKING

from vllm.logger import init_logger
from vllm.v1.metrics import pd_diagnostics as diag
from vllm.v1.metrics.pd_hooks import metrics as step_metrics

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.engine import EngineCoreOutputs

# The startup line keeps the logger of vllm.v1.engine.core.
logger = init_logger("vllm.v1.engine.core")

# The EngineCore cross-layer state: the decorated steps (V44), the scheduling call (V46), the step's
# host duration (V47) and the output identity (V48) all write the step frame and the queued map that
# the permanently in-place resume (V49) and complete_popped (V50) read. They are one coupling group
# (C34 group 6): all of them record on the node side or none of them does, and when the group's
# circuit breaker trips the in-place readers are bypassed with the rest (C35, G5).
GROUP_STEP_FRAME = "group:engine_step_frame"
_GROUP_STEP_FRAME_POINTS = ("V44", "V46", "V47", "V48")
_V49 = "V49"
_V50 = "V50"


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
    frame = _FRAME.get()
    try:
        if frame is not None and frame.step_metric is not None:
            # The step's duration travels with the step's scheduler stats (declared fields of SchedulerStats).
            seconds, kind = frame.step_metric
            frame.step_metric = None
            for batch in outputs.values():
                stats = batch.scheduler_stats
                if stats is not None:
                    stats.pd_step_seconds = seconds
                    stats.pd_step_kind = kind
                    break
    except Exception:
        pass
    # The popped scheduler output owns async results, even when a newer
    # execution has already been submitted on the same core thread.
    for batch in outputs.values():
        for output in batch.outputs:
            output.pd_execution_id = (
                scheduler_output.pd_execution_id
                if output.request_id in scheduler_output.num_scheduled_tokens
                else None
            )


#: How many assembled step records one EngineCore holds for the node side at a time. A step that
#: never reached the wrapper that takes them (a dispatch that failed before the step returned) would
#: otherwise keep its record here for good, so the queue is bounded and the overflow is counted.
_RECORD_QUEUE_LIMIT = 64


def record_queue(self) -> list:
    """The assembled records of this EngineCore's silent step summaries, in the order they were
    finished, waiting for the node side's wrapper of group 6 to take them."""
    queue = self.__dict__.get("_pd_record_queue")
    if queue is None:
        queue = self.__dict__["_pd_record_queue"] = []
    return queue


def _queue_record(self, event: str, values: dict) -> None:
    """Receive one finished silent summary. Never raises: it runs inside Batch.finish."""
    try:
        queue = record_queue(self)
        if len(queue) >= _RECORD_QUEUE_LIMIT:
            self.__dict__["_pd_record_overflow"] = (
                self.__dict__.get("_pd_record_overflow", 0) + 1
            )
            return
        queue.append((event, values))
    except Exception:
        pass


def schedule(self) -> tuple[SchedulerOutput, diag.Batch]:
    summary = diag.Batch(
        "core_summary",
        # P9: with this group moved out, the step's summary is still built and still carries the
        # state the in-place readers need; only its record is left to the node side.
        hooked_point=_GROUP_STEP_FRAME_POINTS,
        hooked_group=GROUP_STEP_FRAME,
        scope="execution",
        request_id=None,
        observation_id=None,
        external_req_id=None,
        parent_request_id=None,
        api_request_id=None,
        prompt_index=None,
        batch_shared=True,
    )
    if summary.silent:
        # The node side's wrapper sits outside the step and cannot reach this summary once the step
        # has returned: _FRAME is reset and _pd_queued popped before that. So the record is handed
        # to a bounded queue on this EngineCore while the summary is still here, and the wrapper
        # writes what it finds there at the end of the step (A of the C19/C20 revision).
        summary.deliver_to(lambda event, values: _queue_record(self, event, values))
    try:
        with diag.collect(summary):
            output = self.scheduler.schedule(self._should_throttle_prefills())
        if output.pd_execution_id is None:
            # Group 6's state base, minted whether or not the group records here (C35).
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
    if diag.point_hooked("V45"):
        return
    _pd_startup_log_scheduler(scheduler)
    diag.log_diag_level(logger, "engine_core")


class _StepFrame:
    """One decorated step call: the summaries it holds and its open execution scope."""

    __slots__ = ("stack", "submitted", "submitted_key", "completed", "step_metric")

    def __init__(self):
        self.stack = None
        self.submitted = None
        self.submitted_key = None
        self.completed = None
        self.step_metric = None


# The state of coupling group 6 is written here without consulting the gate, on purpose: _FRAME,
# the queued map of _queued(), the output's pd_execution_id and the step's _pd_step_t0 are the
# single state base of C35, read by the permanently in-place V49 and V50 and by the step metric.
# Only the record is gated, by the summary that schedule() builds silent (hooked_point/hooked_group,
# P9). A batch 2 node wrapper of the group hooks the record emission alone: it reuses the state
# built here and never writes its own, so that the two sides cannot overwrite each other.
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


def _close(frame: _StepFrame | None, exc: BaseException | None = None) -> None:
    if frame is None:               # no step frame: the callers report the skip, see resume()
        return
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
    try:
        if step_metrics.step_enabled():
            _step_started(self, output)
    except Exception:
        pass
    frame = _FRAME.get()
    if frame is not None:
        _queued(self)[id(output)] = (output, summary)
        frame.submitted = summary
        frame.submitted_key = id(output)
        _enter(frame, self, output, summary)
    return output


_STEP_T0_LIMIT = 64


def _step_started(self, output) -> None:
    """t0 of the step: the scheduler has returned the batch, which is dispatched next."""
    started = self.__dict__.get("_pd_step_t0")
    if started is None:
        started = self.__dict__["_pd_step_t0"] = {}
    if len(started) >= _STEP_T0_LIMIT:  # entries of failed steps, never popped
        started.clear()
    started[id(output)] = time.monotonic()


def step_output_ready(self, scheduler_output) -> None:
    """Both step functions, after the batch's output came back and before update_from_output: the step's host
    duration, t1 - max(t0, previous batch's t1), and vLLM's step kind, kept for attach_output_identity. Empty steps
    are not recorded. Never raises."""
    try:
        started = self.__dict__.get("_pd_step_t0")
        if not started:
            return
        t0 = started.pop(id(scheduler_output), None)
        t1 = time.monotonic()
        previous = self.__dict__.get("_pd_step_last_t1")
        self.__dict__["_pd_step_last_t1"] = t1
        if t0 is None or scheduler_output.total_num_scheduled_tokens == 0:
            return
        frame = _FRAME.get()
        if frame is not None:
            begin = t0 if previous is None else max(t0, previous)
            frame.step_metric = (t1 - begin, step_metrics.step_kind(scheduler_output))
    except Exception:
        pass


def resume(self, scheduler_output) -> None:
    """step_with_batch_queue, after the pop: the popped output's execution scope.

    V49 stays in place in core.py, so it reads state that the rest of its coupling group writes. With
    the frame or the mapping missing it writes a self-check record and skips, instead of raising
    AttributeError or KeyError into the engine step (C35, C34 group 6)."""
    frame = _FRAME.get()
    if frame is None:
        diag.note_selfcheck(_V49, "no step frame")
        return
    _close(frame)
    if diag.bypassed(_V49, GROUP_STEP_FRAME):
        return
    entry = _queued(self).get(id(scheduler_output))
    if entry is None:
        diag.note_selfcheck(_V49, "popped output not registered")
        return
    frame.completed = entry[1]
    _enter(frame, self, scheduler_output, frame.completed)


def complete_popped(self, scheduler_output, deferred_scheduler_output) -> None:
    """step_with_batch_queue, after the popped output is processed: its summary is
    complete; a deferred sample runs in the scope of the step just scheduled.

    V50 stays in place as well, and skips in the same way when what it reads is not there."""
    frame = _FRAME.get()
    if frame is None:
        diag.note_selfcheck(_V50, "no step frame")
        return
    _close(frame)
    queued = _queued(self)
    if diag.bypassed(_V50, GROUP_STEP_FRAME):
        queued.pop(id(scheduler_output), None)
        return
    if frame.completed is not None:
        frame.completed.finish()
    else:
        diag.note_selfcheck(_V50, "no summary for the popped output")
    queued.pop(id(scheduler_output), None)
    if deferred_scheduler_output is not None:
        if frame.submitted is not None:
            _enter(frame, self, deferred_scheduler_output, frame.submitted)
        else:
            diag.note_selfcheck(_V50, "no summary for the deferred output")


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
