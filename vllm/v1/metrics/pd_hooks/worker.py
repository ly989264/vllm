# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker: worker_summary records per execute/sample phase (pd_execution, pd_sample),
finish claims that let a runner hold a phase's record open, the worker context
across execute_model and sample_tokens, and the PD_DIAG_STARTUP worker lines.

Called from vllm/v1/worker/worker_base.py (which re-exports pd_claim_finish,
pd_release_claims, pd_execution and pd_sample for gpu/model_runner.py and
vllm-ascend) and vllm/v1/worker/gpu/{model_runner,kv_connector}.py,
vllm/v1/worker/kv_connector_model_runner_mixin.py.
"""

import atexit
import contextlib
import threading
from collections.abc import Iterator
from functools import wraps
from typing import Any

from vllm.logger import init_logger
from vllm.v1.metrics import pd_diagnostics as diag

# The worker lines keep the logger of vllm.v1.worker.worker_base.
logger = init_logger("vllm.v1.worker.worker_base")


# ---- a runner may take over writing this phase's worker_summary --------------------------------------------------
_PD_CLAIMS_LOCK = threading.Lock()
_PD_CLAIMS: dict[int, "PdFinishClaim"] = {}
_PD_HELD: dict[int, "PdFinishClaim"] = {}


class PdFinishClaim:
    """Holds one worker_summary record open past the wrapped method's return, until release()."""

    def __init__(self, batch: "diag.Batch"):
        self._batch = batch
        self._lock = threading.Lock()
        self._result: tuple[str, str | None] | None = None  # (status, error_type) once the method returned
        self._released = False
        self._written = False

    def set_stage_fields(self, stage: str, **fields: Any) -> bool:
        """Add fields to stages[stage] of the held record; False when the stage is absent or it was written."""
        batch = self._batch
        with batch._lock:
            if batch.closed or stage not in batch.stages:
                return False
            batch.stages[stage].update(fields)
            return True

    def release(self) -> None:
        """Idempotent, any thread. Before the wrapped method returned: written at its return, as without a claim.
        After: written now, with the status the wrapper determined."""
        with self._lock:
            if self._released or self._written:
                return
            self._released = True
            result = self._result
        if result is not None:
            self._write(result)

    def _returned(self, status: str, error_type: str | None) -> None:
        # The held-table entry is made under the claim's lock, so a release() on another thread either sees the
        # result and writes (and removes the entry) after it, or runs before it and leaves the write to us.
        # Lock order: the claim's lock, then _PD_CLAIMS_LOCK; nothing takes them the other way round.
        with self._lock:
            if self._written:
                return
            self._result = (status, error_type)
            write_now = self._released
            if not write_now:
                with _PD_CLAIMS_LOCK:
                    _PD_HELD[id(self)] = self
        if write_now:
            self._write((status, error_type))

    def _write(self, result: tuple[str, str | None]) -> None:
        with self._lock:
            if self._written:
                return
            self._written = True
        with _PD_CLAIMS_LOCK:
            _PD_HELD.pop(id(self), None)
        self._batch.finish(status=result[0], error_type=result[1])


def pd_claim_finish() -> PdFinishClaim | None:
    """Inside a method wrapped by pd_execution or pd_sample (same thread): keep this phase's worker_summary open after
    the method returns, until the returned claim is released. None when no worker_summary record is open here.
    Calling it again for the same record returns the same claim. If the method raises, the record is written at once
    with the error status, as without a claim."""
    batch = diag.current_batch()
    if batch is None or batch.event != "worker_summary":
        return None
    with _PD_CLAIMS_LOCK:
        claim = _PD_CLAIMS.get(id(batch))
        if claim is None:
            claim = _PD_CLAIMS[id(batch)] = PdFinishClaim(batch)
        return claim


def pd_release_claims() -> None:
    """Write every claimed record that is still held (process exit)."""
    with _PD_CLAIMS_LOCK:
        held = list(_PD_HELD.values())
    for claim in held:
        claim.release()


atexit.register(pd_release_claims)


@contextlib.contextmanager
def _pd_worker_batch(phase: str, context: dict[str, Any]) -> Iterator["diag.Batch"]:
    """diag.batch("worker_summary", phase=...) that honours pd_claim_finish(); same record, same statuses."""
    value = diag.Batch("worker_summary", phase=phase, **context)
    status = "ok"
    error_type = None
    try:
        with diag.collect(value):
            yield value
    except BaseException as exc:
        status = (
            "cancelled"
            if isinstance(exc, (KeyboardInterrupt, GeneratorExit))
            or type(exc).__name__ == "CancelledError"
            else "error"
        )
        error_type = type(exc).__name__
        raise
    finally:
        with _PD_CLAIMS_LOCK:
            claim = _PD_CLAIMS.pop(id(value), None)
        if claim is None or status != "ok":
            if claim is not None:
                with claim._lock:
                    claim._written = True
            value.finish(status=status, error_type=error_type)
        else:
            claim._returned(status, error_type)


def pd_execution_context(owner: Any, scheduler_output: Any) -> dict[str, Any]:
    """Snapshot CPU identity, never retain a mutable scheduler/batch object."""
    from vllm.distributed import get_pp_group, get_tp_group

    return {
        "execution_id": scheduler_output.pd_execution_id,
        "request_id": None,
        "request_ids": list(scheduler_output.num_scheduled_tokens),
        "tp_rank": get_tp_group().rank_in_group,
        "pp_rank": get_pp_group().rank_in_group,
        "dp_rank": owner.parallel_config.data_parallel_index,
        "runner": type(owner).__module__ + "." + type(owner).__qualname__,
        "timing_domain": "host_monotonic",
    }


def pd_execution(method):
    """Retain explicit execution identity across the execute/sample split."""

    if diag.hooked_decoration(method):
        return method

    @wraps(method)
    def wrapped(self, scheduler_output, *args, **kwargs):
        dummy_run = kwargs.get("dummy_run", args[1] if len(args) > 1 else False)
        if dummy_run:
            with diag.scope(dummy_run=True):
                return method(self, scheduler_output, *args, **kwargs)
        # An Ascend override can enter the shared method on the same call.
        if getattr(self, "_pd_executing", False):
            return method(self, scheduler_output, *args, **kwargs)
        context = pd_execution_context(self, scheduler_output)
        self._pd_execution_context = context
        self._pd_executing = True
        try:
            with (
                diag.scope(**context),
                _pd_worker_batch("execute", context),
            ):
                return method(self, scheduler_output, *args, **kwargs)
        except BaseException:
            self._pd_execution_context = None
            raise
        finally:
            self._pd_executing = False

    return wrapped


def pd_sample(method):
    """Restore the originating execute identity, including deferred MTP work."""

    if diag.hooked_decoration(method):
        return method

    @wraps(method)
    def wrapped(self, *args, **kwargs):
        if getattr(self, "_pd_sampling", False):
            return method(self, *args, **kwargs)
        context = getattr(self, "_pd_execution_context", None)
        self._pd_sampling = True
        try:
            with (
                diag.scope(**(context or {})),
                _pd_worker_batch("sample", context or {}),
            ):
                return method(self, *args, **kwargs)
        finally:
            self._pd_sampling = False
            self._pd_execution_context = None

    return wrapped


_PD_STARTUP_RUNNER_LOGGED = False
_PD_STARTUP_TIMING_LOGGED = False


def _pd_startup_tp_rank() -> str:
    try:
        from vllm.distributed import get_tp_group

        rank = get_tp_group().rank_in_group
        return str(rank) if isinstance(rank, int) else "?"
    except Exception:
        return "?"


def _pd_startup_log_runner(worker: Any) -> None:
    """Plain startup log line, not a [PD_DIAG] record: the model runner class built by
    init_device. Once per process; never raises."""
    global _PD_STARTUP_RUNNER_LOGGED
    try:
        if _PD_STARTUP_RUNNER_LOGGED:
            return
        _PD_STARTUP_RUNNER_LOGGED = True
        runner = getattr(worker, "model_runner", None)
        name = (
            f"{type(runner).__module__}.{type(runner).__qualname__}"
            if runner is not None
            else "?"
        )
        logger.info(
            "PD_DIAG_STARTUP worker model_runner=%s tp_rank=%s",
            name,
            _pd_startup_tp_rank(),
        )
    except Exception:
        pass


def _pd_startup_runner_stages(timing: Any) -> tuple[str, str] | None:
    """vllm-ascend's DeviceTiming.runner_stages (the stages it times, in order) and
    stages_source ("default" or "env"). vllm-ascend leaves runner_stages empty when this
    instance is not D; on D it lists at least forward and sampling, also with the four
    runner stages off. None when empty or not readable: the line then lists no runner stages."""
    try:
        stages = getattr(timing, "runner_stages", None)
        if not isinstance(stages, (tuple, list)) or not stages:
            return None
        source = getattr(timing, "stages_source", None)
        return ",".join(str(stage) for stage in stages), (
            source if source in ("default", "env") else "?"
        )
    except Exception:
        return None


def _pd_startup_log_timing(worker: Any, context: Any, scheduler_output: Any) -> None:
    """Plain log line, not a [PD_DIAG] record, after the first execute_model of a real request
    returned: whether vllm-ascend's device timing is on ("?" if not readable). vllm-ascend
    decides it in that step; a step that ran no forward and left it undecided does not count.
    Once per process; never raises."""
    global _PD_STARTUP_TIMING_LOGGED
    try:
        if _PD_STARTUP_TIMING_LOGGED:
            return
        timing = getattr(getattr(worker, "model_runner", None), "_pd_device_timing", None)
        if timing is None and not getattr(scheduler_output, "total_num_scheduled_tokens", 0):
            return
        _PD_STARTUP_TIMING_LOGGED = True
        enabled = getattr(timing, "enabled", None)
        tp_rank = context.get("tp_rank") if isinstance(context, dict) else None
        line = "PD_DIAG_STARTUP worker device_timing=%s tp_rank=%s"
        args: list[Any] = [
            "on" if enabled is True else "off" if enabled is False else "?",
            tp_rank if isinstance(tp_rank, int) else "?",
        ]
        stages = _pd_startup_runner_stages(timing)
        if stages is not None:
            line += " runner_stages=%s source=%s"
            args += stages
        logger.info(line, *args)
    except Exception:
        pass


# ---- WorkerWrapperBase: the worker context of one step, from execute to sample ----------


@contextlib.contextmanager
def wrapper_execute(wrapper: Any, scheduler_output: Any) -> Iterator[dict[str, Any]]:
    """WorkerWrapperBase.execute_model: run inside this execution's context and keep
    it for the sample_tokens call that follows; dropped when execute_model raises."""
    context = pd_execution_context(wrapper.worker, scheduler_output)
    wrapper._pd_worker_context = context
    try:
        with diag.scope(**context):
            yield context
    except BaseException:
        wrapper._pd_worker_context = None
        raise


def wrapper_sample(wrapper: Any, grammar_output: Any, *args: Any, **kwargs: Any) -> Any:
    """WorkerWrapperBase.sample_tokens: in the context execute_model kept, then drop it."""
    context = getattr(wrapper, "_pd_worker_context", None)
    try:
        if diag.point_hooked("V78"):
            # The node wrapper of sample_tokens carries the context; the execution's context is
            # still dropped here, since nothing of the node side can reach this attribute.
            return wrapper.worker.sample_tokens(grammar_output, *args, **kwargs)
        with diag.scope(**(context or {})):
            return wrapper.worker.sample_tokens(grammar_output, *args, **kwargs)
    finally:
        wrapper._pd_worker_context = None


# ---- KV connector: context and records around the connector calls of a step ------------


def completion_observed(transfer_results: Any) -> None:
    diag.emit(
        "kv.completion_observed",
        finished_sending=list(transfer_results.finished_sending or ()),
        finished_recving=list(transfer_results.finished_recving or ()),
        failed_recving=list(transfer_results.failed_recving or ()),
        completion_source="get_transfer_results",
    )


def keep_deferred_context(kv_connector: Any, defer_finalize: bool) -> None:
    """The step's context, for the deferred finalize that runs after it returned.

    V74 writes no record: _pd_context and the deferred context are the state base the save and
    transfer records of this side read, so they are not gated (C35, STAGE_B_GATING).
    """
    if defer_finalize:
        kv_connector._pd_deferred_context = diag.current()


@contextlib.contextmanager
def deferred_context(kv_connector: Any) -> Iterator[None]:
    """Run the deferred finalize in the context of its step, then drop that context."""
    context = getattr(kv_connector, "_pd_deferred_context", None)
    try:
        with diag.scope(**(context or {})):
            yield
    finally:
        kv_connector._pd_deferred_context = None


# ---- connector calls of gpu/kv_connector.py ----
def load_submit_scope(start_load_kv):
    """ActiveKVConnector._start_load_kv: the KV load submission in its step's context. The only submission path
    of the worker, both for a load this step waits for and for one started after forward."""

    if diag.hooked_decoration(start_load_kv):
        return start_load_kv

    @wraps(start_load_kv)
    def wrapped(self, *args, **kwargs):
        with diag.scope(**self._pd_context), diag.kv_load_submit_span(self.vllm_config):
            return start_load_kv(self, *args, **kwargs)

    return wrapped


def connector_scope(method):
    """ActiveKVConnector.finish_forward: the connector call in its step's context."""

    if diag.hooked_decoration(method):
        return method

    @wraps(method)
    def wrapped(self, *args, **kwargs):
        with diag.scope(**self._pd_context):
            return method(self, *args, **kwargs)

    return wrapped


def save_wait(connector: Any, wait_for_save, **fields: Any):
    """``save_wait(owner, connector.wait_for_save)()``: the kv.save_wait record.

    ``connector`` is the ActiveKVConnector whose step context applies, or None.
    """

    if diag.point_hooked("V75"):
        return wait_for_save

    def call():
        with contextlib.ExitStack() as stack:
            if connector is not None:
                stack.enter_context(diag.scope(**connector._pd_context))
            stack.enter_context(diag.span("kv.save_wait", **fields))
            return wait_for_save()

    return call


def transfer_results(connector: Any, get_transfer_results):
    """``transfer_results(owner, connector.get_transfer_results)(ids)``: the transfer
    results, with completions observed (in the step context of ``connector``)."""

    def call(*args, **kwargs):
        with contextlib.ExitStack() as stack:
            if connector is not None:
                stack.enter_context(diag.scope(**connector._pd_context))
            results = get_transfer_results(*args, **kwargs)
            completion_observed(results)
            return results

    return call


def finalize_scope(finalize_kv_connector):
    """ActiveKVConnector.finalize_step: the deferred finalize in the context of its step. A step defers when the
    instance has a draft model (the runner passes defer_finalize), so one step takes either this path or the wait
    inside post_forward, never both."""

    if diag.hooked_decoration(finalize_kv_connector):
        return finalize_kv_connector

    @wraps(finalize_kv_connector)
    def wrapped(*args, **kwargs):
        from vllm.distributed.kv_transfer import (
            get_kv_transfer_group,
            has_kv_transfer_group,
        )

        if not has_kv_transfer_group():
            return finalize_kv_connector(*args, **kwargs)
        with deferred_context(get_kv_transfer_group()):
            return finalize_kv_connector(*args, **kwargs)

    return wrapped


# ---- runner calls of gpu/model_runner.py ----
# A runner may carry device timing hooks (vllm-ascend sets them on its V2 runner): _pd_device_measure(stage) and
# _pd_device_stage(name) return context managers; _pd_device_begin(name) / _pd_device_end(token) mark one stage
# without a with block. A runner without them records the host spans only.
def _device_measure(runner: Any, stage: str) -> contextlib.AbstractContextManager:
    try:
        measure = getattr(runner, "_pd_device_measure", None)
        if measure is not None:
            return measure(stage)
    except Exception:
        pass
    return contextlib.nullcontext()


#: The anchors of vllm-ascend that reach the helpers below through the same hook as this side's
#: V82: NPUModelRunner.sample calls them with the same stage names, and one hook covers both
#: repositories, so either key gives way here (C32, STAGE_B_GATING).
_ASCEND_SAMPLING = {"sampler": "model_runner-06", "rejection": "model_runner-07"}
_ASCEND_DEVICE_STAGE = {"lm_head": "model_runner-05"}

#: The forward modes phase 1 moves. The eager call of self.model stays in the image (tier 4), so the
#: gate is asked for the three modes that can move and that one keeps recording here.
_MOVABLE_FORWARD_MODES = ("full_graph", "ubatch", "piecewise_graph")


def sampling(algorithm: str, sampler, runner: Any = None):
    """``sampling(algorithm, sampler, runner)(args)``: one runner.sampling record, and the runner's device timing of
    the "sampling" stage when it has one."""

    if diag.point_hooked("V82", _ASCEND_SAMPLING.get(algorithm)):
        return sampler

    def call(*args, **kwargs):
        with (
            diag.span("runner.sampling", algorithm=algorithm, completion="host_return"),
            _device_measure(runner, "sampling"),
        ):
            return sampler(*args, **kwargs)

    return call


def forward(mode: str, run, runner: Any = None):
    """``forward(mode, run, runner)(args)``: one runner.forward record, and the runner's device timing of the
    "forward" stage when it has one."""

    if mode in _MOVABLE_FORWARD_MODES and diag.point_hooked("V81"):
        return run

    def call(*args, **kwargs):
        with (
            diag.span("runner.forward", mode=mode, completion="host_return"),
            _device_measure(runner, "forward"),
        ):
            return run(*args, **kwargs)

    return call


def device_stage(runner: Any, name: str, fn):
    """``device_stage(runner, name, fn)(args)``: the call as the runner's device-timed stage ``name`` (its host span
    and device events), or the plain call when the runner has no device timing."""
    if diag.point_hooked("V82", _ASCEND_DEVICE_STAGE.get(name)):
        return fn
    stage = getattr(runner, "_pd_device_stage", None)
    if stage is None:
        return fn

    def call(*args, **kwargs):
        with stage(name):
            return fn(*args, **kwargs)

    return call


def stage_begin(runner: Any, name: str) -> None:
    """Start of the runner's device-timed stage ``name`` that stage_end() closes. A step that returns in between
    leaves it open; the next stage_begin() drops it, and nothing of it is written."""
    begin = getattr(runner, "_pd_device_begin", None)
    if begin is None:
        return
    try:
        runner._pd_open_stage = begin(name)
    except Exception:
        runner._pd_open_stage = None


def stage_end(runner: Any) -> None:
    """End of the stage stage_begin() opened on this runner."""
    end = getattr(runner, "_pd_device_end", None)
    if end is None:
        return
    token = getattr(runner, "_pd_open_stage", None)
    runner._pd_open_stage = None
    if token is not None:
        try:
            end(token)
        except Exception:
            pass


# ---- WorkerWrapperBase (worker_base.py) ----
def startup(wrapper: Any, log: Any) -> None:
    """WorkerWrapperBase.init_device: the startup runner line, the diag level line and
    the KV load submission decision."""
    _pd_startup_log_runner(wrapper.worker)
    diag.log_diag_level(log, "worker")
    diag.decide_kv_load_submit(wrapper.vllm_config)


def execute_scope(execute_model):
    """WorkerWrapperBase.execute_model: the execution's context (kept for sample_tokens)
    and the startup timing line of the first execution."""

    if diag.hooked_decoration(execute_model):
        return execute_model

    @wraps(execute_model)
    def wrapped(self, scheduler_output):
        with wrapper_execute(self, scheduler_output) as context:
            output = execute_model(self, scheduler_output)
        _pd_startup_log_timing(self.worker, context, scheduler_output)
        return output

    return wrapped


def init_device_scope(init_device):
    """WorkerWrapperBase.init_device: startup() once the device is initialized."""

    if diag.hooked_decoration(init_device):
        return init_device

    @wraps(init_device)
    def wrapped(self, *args, **kwargs):
        result = init_device(self, *args, **kwargs)
        startup(self, logger)
        return result

    return wrapped
