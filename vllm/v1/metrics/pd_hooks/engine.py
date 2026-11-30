# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""EngineCore: the PD_DIAG_STARTUP scheduler line, core_summary[execution] per step
(synchronous and batch-queue paths), output identity and output batch ids.

Called from vllm/v1/engine/core.py. Functions that take ``self`` take the EngineCore;
their bodies are the former EngineCore methods.
"""

from __future__ import annotations

import sys
from contextlib import contextmanager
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
