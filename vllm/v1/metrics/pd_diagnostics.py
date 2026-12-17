# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounded, process-local TTFT summaries; never synchronize business work."""

import contextlib
import contextvars
import itertools
import json
import logging
import math
import os
import re
import socket
import sys
import threading
import time
import uuid
from collections.abc import Iterator
from typing import Any, NamedTuple

_LOG = logging.getLogger(__name__)
_CONTEXT: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "pd_diagnostics", default=None
)
_BATCH: contextvars.ContextVar["Batch | None"] = contextvars.ContextVar(
    "pd_compact_batch", default=None
)
_ADD_REQUEST_SEND: contextvars.ContextVar["AddRequestSend | None"] = (
    contextvars.ContextVar("pd_add_request_send", default=None)
)
_RUN = uuid.uuid4().hex
_HOST = socket.gethostname()
_COUNTER = itertools.count()
_MAX_ITEMS = 128
_SUMMARIES = {
    "api_summary",
    "core_summary",
    "worker_summary",
    "pool_task",
    "pd_transfer_summary",
}
_SPANS = {
    "api_resolve": "req_resolve",
    "req_resolve": "req_resolve",
    "render": "render",
    "tokenize": "tokenize",
    "add_request": "add_request",
    "scheduler_schedule": "schedule",
    "schedule": "schedule",
    "runner.forward": "forward",
    "forward": "forward",
    "runner.sampling": "sampling",
    "sampling": "sampling",
    "kv.load_submit": "submit",
    "submit": "submit",
    "kv.save_wait": "wait_for_save",
    "wait_for_save": "wait_for_save",
    "wait_for_transfer": "wait_for_transfer",
    "runner.prepare_inputs": "prepare_inputs",
    "runner.lm_head": "lm_head",
    "runner.draft": "draft",
    "runner.bookkeeping": "bookkeeping",
}
_INTERNAL_SPANS = {"scheduler_external_lookup"}
_LINK_FIELDS = {
    "observation_id",
    "api_request_id",
    "external_req_id",
    "request_id",
    "request_ids",
    "parent_request_id",
    "choice_index",
    "prompt_index",
    "execution_id",
    "task_id",
    "store_job_id",
    "engine_id",
    "remote_engine_id",
    "remote_request_id",
    "transfer_request_id",
    "transfer_engine_id",
    "transfer_role",
    "kv_role",
    "dp_rank",
    "pp_rank",
    "tp_rank",
    "finished_sending",
    "finished_recving",
    "failed_recving",
}
_LINK_EVENTS = {
    "api_request_link",
    "request_id_link",
    "request_child_link",
    "frontend_request_registered",
    "pd_request_link",
    "pd_transfer_offer",
    "kv.completion_observed",
    "engine_execution",
    "scheduler_execution",
}


def is_pd_decode(vllm_config: Any) -> bool:
    """Whether this instance is a PD decode instance (D), for the D-only records.

    It judges the configuration: vllm-ascend's own condition
    is_pd_decode_recompute_scheduler_enabled(vllm_config) (top-level KV role
    kv_consumer and not kv_producer, recompute scheduler enabled), the
    condition under which vllm-ascend selects its recompute scheduler. Read
    from vllm_ascend.utils only when that module is already loaded; never
    imports vllm_ascend. Not loaded, or any error: False (not D).
    Call once at initialization and keep the result, never per step.
    """
    try:
        utils = sys.modules.get("vllm_ascend.utils")
        check = getattr(utils, "is_pd_decode_recompute_scheduler_enabled", None)
        return bool(check(vllm_config)) if callable(check) else False
    except Exception:
        return False


class DiagLevel(NamedTuple):
    level: int
    source: str


_DIAG_LEVEL: DiagLevel | None = None
_DIAG_LEVEL_LOGGED: set[str] = set()
_RECORDS_KV_LOAD_SUBMIT: bool | None = None


def parse_diag_level(raw: str | None) -> DiagLevel:
    """PD_DIAG_LEVEL to (level, source). Unset or empty: 3, "default". Exactly
    "1", "2" or "3": that level, "env". Anything else ("0", "4", "abc", " 2 ",
    "2x"): 3, "invalid"."""
    if raw is None or raw == "":
        return DiagLevel(3, "default")
    if raw in ("1", "2", "3"):
        return DiagLevel(int(raw), "env")
    return DiagLevel(3, "invalid")


def diag_level() -> DiagLevel:
    """The diagnostics level in effect in this process, from PD_DIAG_LEVEL.

    3 (the default) records everything; 2 leaves out the level-3 segments and 1
    keeps only the level-1 segments (the scheduler's sub-stages are recorded at
    every level). A component's own switches may record less than the level
    allows, never more. Read on first use and kept for the life of the process:
    a change needs a restart.
    """
    global _DIAG_LEVEL
    value = _DIAG_LEVEL
    if value is None:
        value = _DIAG_LEVEL = parse_diag_level(os.environ.get("PD_DIAG_LEVEL"))
    return value


def diag_level_fields() -> dict[str, int]:
    """The diag_level field for the per-request summaries: written only below
    level 3, so records at the default level are unchanged."""
    level = diag_level().level
    return {"diag_level": level} if level < 3 else {}


def log_diag_level(log: logging.Logger, role: str) -> None:
    """Plain startup log line, not a [PD_DIAG] record: the level in effect. Once
    per process for each role (EngineCore, Worker); never raises."""
    try:
        if role in _DIAG_LEVEL_LOGGED:
            return
        _DIAG_LEVEL_LOGGED.add(role)
        level, source = diag_level()
        log.info("PD_DIAG_STARTUP diag level=%d source=%s", level, source)
    except Exception:
        pass


# ------------------------------------------------------------------ the gate (P9, C35)
#
# PD_DIAG_HOOKED lists the hook identifiers and coupling group numbers whose recording has
# been moved out of these files and into the node side wrapping package in this round. A
# point on that list does not record here: the control flow is unchanged and only the
# record is skipped, so that exactly one of the two sides records it (R4, P6). The
# parsing follows PD_DIAG_LEVEL: read on first use in this process and kept, and anything
# invalid falls back to the default. The default is the empty list, which leaves every
# point recording here, and the node side falls back the same way.
#
# A list that names only part of a coupling group is taken to name the whole group (C34:
# a group is the smallest unit that moves). HOOKED_GROUPS below is this side's single copy
# of the membership table; the node side keeps its own in pd_diag_hooks/groups.py and the
# two are compared by the lab check, since image and node files are delivered apart.

HOOKED_ENV = "PD_DIAG_HOOKED"

#: coupling group identifier -> its members, by anchor identifier. All seven groups of C34 are
#: listed, cross-repository members included: a list that names a member of a group switches the
#: whole group, and a group whose other half lives in vllm-ascend can only be closed over here if
#: that half is named here too. The same table is kept by the node package (pd_diag_hooks/groups.py)
#: and by vllm_ascend.pd_diag_gate; the lab check compares the three.
HOOKED_GROUPS: dict[str, frozenset[str]] = {
    # C34 group 1: the SchedulerOutput.pd_execution_id field, read without a default by
    # pd_hooks/worker.py:149 and by RecomputeScheduler in the Ascend repository.
    "group:scheduler_output_execution_id": frozenset(
        {"V19", "V24", "recompute_scheduler-05"}
    ),
    # C34 group 2: inherit_execution_id in the Ascend pool connector, producer and readers.
    "group:pool_execution_id": frozenset(
        {
            "metadata-06",
            "metadata-07",
            "metadata-08",
            "metadata-09",
            "metadata-10",
            "metadata-11",
            "pool_scheduler-02",
            "pool_scheduler-03",
        }
    ),
    # C34 group 3: the submission start of a streaming input.
    "group:submission_start": frozenset({"V36", "V55"}),
    # C34 group 4: the candidate wait start, whose second reader is the Ascend scheduler.
    "group:candidate_wait": frozenset({"V22", "recompute_scheduler-03"}),
    # C34 group 5, one group per pending table of the Ascend repository.
    "group:pool_pending": frozenset(
        {"kv_transfer-02", "kv_transfer-03", "kv_transfer-04", "kv_transfer-06"}
    ),
    "group:hybrid_request_tasks": frozenset(
        {
            "mooncake_hybrid_connector-04",
            "mooncake_hybrid_connector-05",
            "mooncake_hybrid_connector-13",
            "mooncake_hybrid_connector-18",
        }
    ),
    # C34 group 6: V44, V46, V48 with the in-place V49, V50 and the tier-3 V47 share
    # _FRAME and _pd_queued in pd_hooks/engine.py.
    "group:engine_step_frame": frozenset(
        {"V44", "V46", "V47", "V48", "V49", "V50"}
    ),
    # C34 group 7: V13 writes _HARMONY_RENDER and V14 reads it.
    "group:harmony_render": frozenset({"V13", "V14"}),
}

#: The anchors that the decorators and helpers of pd_hooks implement, as
#: (module, qualified name of the function they are applied to) -> the anchor's gate key.
#: One decorator serves several anchors, and two of them serve anchors of the other repository as
#: well (the Ascend subclasses of ActiveKVConnector), so the gate is decided by which function is
#: being decorated and not by the decorator. The upstream anchor lines are not touched by this
#: table: it only decides whether the patch records at that point or leaves it to the node side.
HOOKED_ANCHORS: dict[tuple[str, str], str] = {
    # V06, the render records (pd_hooks/render.py).
    ("vllm.renderers.base", "BaseRenderer.render_prompts"): "V06",
    ("vllm.renderers.base", "BaseRenderer.render_prompts_async"): "V06",
    ("vllm.renderers.base", "BaseRenderer._build_tokens_prompt"): "V06",
    # V16, the kv cache manager stages (pd_hooks/scheduler.py).
    ("vllm.v1.core.kv_cache_manager", "KVCacheManager.get_computed_blocks"): "V16",
    (
        "vllm.v1.core.kv_cache_manager",
        "KVCacheManager.get_computed_blocks_for_connector",
    ): "V16",
    ("vllm.v1.core.kv_cache_manager", "KVCacheManager.allocate_slots"): "V16",
    ("vllm.v1.core.kv_cache_manager", "KVCacheManager.free"): "V16",
    ("vllm.v1.core.kv_cache_manager", "KVCacheManager.remove_skipped_blocks"): "V16",
    ("vllm.v1.core.kv_cache_manager", "KVCacheManager.pop_blocks_for_free"): "V16",
    # V20, the schedule record itself.
    ("vllm.v1.core.sched.scheduler", "Scheduler.schedule"): "V20",
    # V57, the output processing scope.
    ("vllm.v1.engine.output_processor", "OutputProcessor.process_outputs"): "V57",
    # V70, the block hash span.
    ("vllm.v1.request", "Request.update_block_hashes"): "V70",
    # V73, the worker's connector calls, and the Ascend subclasses that reach the same
    # decorators through their own overrides (pcp-02, pcp-03).
    ("vllm.v1.worker.gpu.kv_connector", "ActiveKVConnector._start_load_kv"): "V73",
    ("vllm.v1.worker.gpu.kv_connector", "ActiveKVConnector.finish_forward"): "V73",
    ("vllm.v1.worker.gpu.kv_connector", "ActiveKVConnector.finalize_step"): "V73",
    ("vllm_ascend.hisparse.pcp", "PCPHiSparseConnector._start_load_kv"): "pcp-02",
    ("vllm_ascend.hisparse.pcp", "PCPHiSparseConnector.finish_forward"): "pcp-03",
    # V77, the worker wrapper's two entry points.
    ("vllm.v1.worker.worker_base", "WorkerWrapperBase.init_device"): "V77",
    ("vllm.v1.worker.worker_base", "WorkerWrapperBase.execute_model"): "V77",
    # V80, the model runner's execution and sampling.
    ("vllm.v1.worker.gpu.model_runner", "GPUModelRunner.execute_model"): "V80",
    ("vllm.v1.worker.gpu.model_runner", "GPUModelRunner.sample_tokens"): "V80",
}

#: Every anchor of phase 1 that stage B deletes from the image, by gate key, and where this side
#: consults the gate for it. The keys are the anchor identifiers of the group table: a point number
#: for an anchor of this repository, an anchor identifier for one of vllm-ascend (the three anchors
#: of NPUModelRunner.sample reach the helpers of pd_hooks/worker.py, so their gate is here).
#:
#: ``gate:`` the construct that produces the record consults the gate and gives way: a decorator
#: returns the function it was applied to, a helper that wraps a call returns the call unchanged,
#: and a helper that only records returns without recording.
#: ``silent:`` the construct builds a summary that other points of this side read, so the state is
#: still built and only the write is skipped (Batch(hooked_point=...), P9). The node side reuses the
#: identity of that summary instead of minting its own. No anchor of phase 1 is answered this way:
#: a summary whose record is written by a point that stays in the image must not be silenced, and
#: one the node side takes over whole is given way instead, so that the stages and links collected
#: during the call reach the summary that is actually written (R4). Coupling group 6, whose points
#: are not of phase 1, is the one place the mechanism is used (pd_hooks/engine.py).
#: ``state:`` the anchor writes nothing but the single state base of C35 (an identifier, a context,
#: a counter, a field declaration). It is not gated: a later batch's node wrapper reads that state
#: instead of writing its own, exactly as C35 rules for coupling group 6, and gating it would leave
#: the patch's own points without their base.
#:
#: HOOKED_ANCHORS resolves one key that is not here, V80: a later phase moves its three anchors, and
#: the gate image is frozen after batch 0 (C20), so its gate is already in place.
STAGE_B_GATING: dict[str, str] = {
    "V06": "gate: render.render_scope, render.with_tokenizer_boundary (by anchor)",
    "V07": "gate: render.tokenize_skipped_if_pretokenized",
    "V08": "gate: render.tokenize, render.tokenize_async",
    "V09": "state: the boundary the engine input carries (render.tokenization_boundary)",
    "V12": "gate: render.reused_prompt_skipped",
    "V16": "gate: scheduler.pd_range (by anchor)",
    "V17": "state: KVCacheManager._pd_range_depth and pd_stage_ns, read by V16",
    "V20": "gate: scheduler.schedule_scope (by anchor), scheduler.shutdown",
    "V21": "state: Scheduler._pd_decode, _pd_engine_id and _pd_kv_ready_open",
    "V22": "gate: the candidate wait of request.queue_transition (group:candidate_wait)",
    "V23": "gate: scheduler.after_schedule, the request_ids of the step record",
    "V25": "state: the request identity and the queue start of Scheduler.add_request",
    "V27": "gate: scheduler.kv_ready_promoted",
    "V29": "gate: scheduler.lookup",
    "V34": "gate: frontend.api_submission; state: frontend.default_tokenization",
    "V35": "state: the identity of frontend.current_submission_identity",
    "V37": "gate: frontend.shared_task",
    "V38": "state: the child identity of frontend.fanout_child",
    "V39": "state: the fan-out accounting of frontend.begin_fanout, read by V40",
    "V40": "gate: frontend.send_engine_request",
    "V45": "gate: engine.log_startup",
    "V52": "gate: frontend.watched_send",
    "V53": "gate: frontend.with_context_snapshot_of",
    "V54": "gate: frontend.link_request_id",
    "V57": "gate: output.outputs_scope (by anchor)",
    "V58": "state: the request's summary, written and closed by the in-place V60, V61, V62, V64",
    "V59": "gate: output.link_engine_request",
    "V63": "gate: output.detokenize",
    "V67": "state: the RequestStateStats.pd_batch field, written by V58",
    "V68": "gate: output.finished_request_stats",
    "V70": "gate: request.hash_scope (by anchor)",
    "V73": "gate: worker.load_submit_scope, connector_scope, finalize_scope (by anchor)",
    "V74": "state: ActiveKVConnector._pd_context and the deferred context",
    "V75": "gate: worker.save_wait",
    "V77": "gate: worker.init_device_scope, execute_scope (by anchor)",
    "V78": "gate: worker.wrapper_sample",
    "V81": "gate: worker.forward, for the three modes phase 1 moves",
    "V82": "gate: worker.sampling, worker.device_stage",
    "model_runner-05": "gate: worker.device_stage, the lm_head stage of NPUModelRunner.sample",
    "model_runner-06": "gate: worker.sampling, the sampler of NPUModelRunner.sample",
    "model_runner-07": "gate: worker.sampling, the rejection sampler of NPUModelRunner.sample",
}

_HOOKED_ENTRY = re.compile(r"\A[A-Za-z0-9_.:-]+\Z")
_HOOKED: frozenset[str] | None = None
_HOOKED_SOURCE = "default"


def parse_hooked_points(raw: str | None) -> tuple[frozenset[str], str]:
    """PD_DIAG_HOOKED to (points, source). Unset or empty: empty, "default". A comma
    separated list of well formed entries: those entries, "env". Anything else: empty,
    "invalid". Empty entries ("a,,b") are left out and do not make the value invalid."""
    if raw is None or raw.strip() == "":
        return frozenset(), "default"
    entries: list[str] = []
    for part in raw.split(","):
        entry = part.strip()
        if entry == "":
            continue
        if not _HOOKED_ENTRY.match(entry):
            return frozenset(), "invalid"
        entries.append(entry)
    if not entries:
        return frozenset(), "default"
    return frozenset(entries), "env"


def hooked_points() -> frozenset[str]:
    """The list in effect in this process, read on first use."""
    global _HOOKED, _HOOKED_SOURCE
    value = _HOOKED
    if value is None:
        try:
            raw = os.environ.get(HOOKED_ENV)
        except Exception:
            raw = None
        value, _HOOKED_SOURCE = parse_hooked_points(raw)
        _HOOKED = value
    return value


def hooked_source() -> str:
    hooked_points()
    return _HOOKED_SOURCE


def point_hooked(*points: str | None, group: str | None = None) -> bool:
    """Whether this point records on the node side instead of here. True when any of the
    identifiers is listed, when its coupling group is listed, or when the list names
    another member of that group (the whole group moves together)."""
    try:
        listed = hooked_points()
        if not listed:
            return False
        for point in points:
            if point and point in listed:
                return True
        if group and group in listed:
            return True
        resolved = group
        if resolved is None:
            for point in points:
                for name, members in HOOKED_GROUPS.items():
                    if point and point in members:
                        resolved = name
                        break
                if resolved is not None:
                    break
        if resolved is None:
            return False
        if resolved in listed:
            return True
        members = HOOKED_GROUPS.get(resolved, frozenset())
        closed = bool(members & listed)
        if closed:
            _note_group_closure(resolved, members & listed)
        return closed
    except Exception:
        return False


_CLOSED_GROUPS: set[str] = set()


def _note_group_closure(group: str, listed) -> None:
    """A list that names part of a coupling group switches the whole group. Recorded once per group
    and per process, so that the three sides can be compared in the lab: the node side writes
    `group_closure` as well."""
    try:
        if group in _CLOSED_GROUPS:
            return
        _CLOSED_GROUPS.add(group)
        note_selfcheck(
            group, "group_closure listed=%s" % ",".join(sorted(listed))
        )
    except Exception:
        pass


def anchor_of(func) -> str | None:
    """The gate key of the anchor a hook is applied to, by the function it is applied to."""
    try:
        return HOOKED_ANCHORS.get(
            (getattr(func, "__module__", ""), getattr(func, "__qualname__", ""))
        )
    except Exception:
        return None


def hooked_decoration(func, group: str | None = None) -> bool:
    """Whether the node side records the anchor this hook is applied to, which makes the hook give
    way: the decorator returns the function unchanged and nothing of this side runs at that point.

    Decided once, when the decorator is applied, because the list is read once per process. An
    anchor that is missing from HOOKED_ANCHORS is recorded here so that the lab sees the hole
    instead of a point that records on both sides (R4).

    Only for an anchor that needs no bypass at run time: one that stands on its own, or one whose
    whole coupling group moves with it. A member of a coupling group that stays on the patch side
    and has to answer a group bypass of the node side's circuit breaker (G5) cannot be decided when
    the decorator is applied: it has to call bypassed(anchor, group) in the body that runs, the way
    the permanently in-place V49 and V50 do (P2-2). A process that changes PD_DIAG_HOOKED after the
    module was imported does not change a decoration decided here either."""
    try:
        if not hooked_points():
            return False
        anchor = anchor_of(func)
        if anchor is None:
            note_selfcheck(
                getattr(func, "__qualname__", "?"), "anchor not in HOOKED_ANCHORS"
            )
            return False
        return point_hooked(anchor, group=group)
    except Exception:
        return False


# The node side hands these two over as soon as this module is imported; without the node
# files they stay None and this module behaves exactly as it did before.
_BYPASS_QUERY = None
_SELFCHECK_SINK = None


def set_bypass_query(query) -> None:
    """Register the node side's coupling group bypass: query(point, group=None) -> bool.
    A point whose group has tripped (G5) stops recording here as well, so that the readers
    of one shared piece of process state are bypassed together (C34 group 6, C35)."""
    global _BYPASS_QUERY
    _BYPASS_QUERY = query


def set_selfcheck_sink(sink) -> None:
    """Register where a silent skip of a permanently in-place point is reported:
    sink(point, reason) -> None. Without it the skip is counted here and logged once."""
    global _SELFCHECK_SINK
    _SELFCHECK_SINK = sink


def bypassed(point: str | None, group: str | None = None) -> bool:
    """Whether this point is bypassed by the node side's circuit breaker."""
    query = _BYPASS_QUERY
    if query is None:
        return False
    try:
        return bool(query(point, group))
    except Exception:
        return False


_SELFCHECK_COUNTS: dict[str, int] = {}


def note_selfcheck(point: str, reason: str) -> None:
    """A permanently in-place point skipped silently: it is reported instead of raising
    into the engine step (C35). Never raises. Without a sink the first occurrence of each
    reason is logged and the rest are counted."""
    try:
        sink = _SELFCHECK_SINK
        if sink is not None:
            sink(point, reason)
            return
        key = f"{point}:{reason}"
        seen = _SELFCHECK_COUNTS.get(key, 0)
        _SELFCHECK_COUNTS[key] = seen + 1
        if seen == 0:
            _LOG.info("PD_DIAG_HOOKS skip %s %s", point, reason)
    except Exception:
        pass


def selfcheck_counts() -> dict[str, int]:
    """The skips counted here, for the lab check."""
    return dict(_SELFCHECK_COUNTS)


def decide_kv_load_submit(vllm_config: Any) -> bool:
    """Decide, for this process, whether the "kv.load_submit" span
    (worker_summary stages.submit) is recorded: not on a PD decode instance
    (is_pd_decode) at level 1, yes everywhere else; any error keeps it. The
    worker calls this once, after init_device."""
    global _RECORDS_KV_LOAD_SUBMIT
    try:
        records = not (diag_level().level == 1 and is_pd_decode(vllm_config))
    except Exception:
        records = True
    _RECORDS_KV_LOAD_SUBMIT = records
    return records


_KV_LOAD_SUBMIT_OPEN: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "pd_kv_load_submit_open", default=False
)


@contextlib.contextmanager
def _kv_load_submit_once() -> Iterator[None]:
    """One submission is one span: a submission inside another one is left to it.

    A connector that adds work around the submission (vllm-ascend's HiSparse
    connector wraps ActiveKVConnector._start_load_kv) carries this span on its
    own method, so the enclosing span measures the whole submission and the
    inner one, on the method it calls through, measures nothing of its own."""
    if _KV_LOAD_SUBMIT_OPEN.get():
        yield
        return
    token = _KV_LOAD_SUBMIT_OPEN.set(True)
    try:
        with span(
            "kv.load_submit", completion="submission_return_not_transfer_completion"
        ):
            yield
    finally:
        _KV_LOAD_SUBMIT_OPEN.reset(token)


def kv_load_submit_span(vllm_config: Any = None) -> contextlib.AbstractContextManager:
    """The "kv.load_submit" span around a KV load submission, or a no-op where
    decide_kv_load_submit() left it out. If the process has not decided yet, it
    decides now from vllm_config."""
    records = _RECORDS_KV_LOAD_SUBMIT
    if records is None:
        records = decide_kv_load_submit(vllm_config)
    if not records:
        return contextlib.nullcontext()
    return _kv_load_submit_once()


def new_id(kind: str) -> str:
    return f"{kind}-{_RUN}-{os.getpid()}-{next(_COUNTER)}"


def clock_domain() -> dict[str, Any]:
    """Identity of the process-local monotonic clock used by frontend carriers."""
    return {"host": _HOST, "pid": os.getpid(), "run_id": _RUN}


def current() -> dict[str, Any]:
    return dict(_CONTEXT.get() or {})


def current_batch() -> "Batch | None":
    value = _BATCH.get()
    return value if value is not None and not value.closed else None


class AddRequestSend:
    """API-local observation of ADD's ZMQ future, never part of the wire request."""

    __slots__ = ("future", "end_ns", "status", "error_type")

    def __init__(self):
        self.future = None
        self.end_ns = None
        self.status = None
        self.error_type = None

    def watch(self, future) -> None:
        self.future = future
        if future.done():
            self._done(future)
        else:
            # DP may await FIRST_REQ before awaiting this future. Observe its
            # completion independently, without moving or wrapping either await.
            future.add_done_callback(self._done)

    def _done(self, future) -> None:
        if self.end_ns is not None:
            return
        self.end_ns = time.monotonic_ns()
        if future.cancelled():
            self.status, self.error_type = "cancelled", "CancelledError"
        else:
            error = future.exception()
            self.status = "ok" if error is None else "error"
            self.error_type = type(error).__name__ if error is not None else None

    def close(self) -> None:
        if self.future is not None:
            # An already-complete future can still have a queued callback.
            if self.future.done():
                self._done(self.future)
            self.future.remove_done_callback(self._done)
            self.future = None


def current_add_request_send() -> AddRequestSend | None:
    return _ADD_REQUEST_SEND.get()


@contextlib.contextmanager
def track_add_request_send() -> Iterator[AddRequestSend]:
    value = AddRequestSend()
    token = _ADD_REQUEST_SEND.set(value)
    try:
        yield value
    finally:
        value.close()
        _ADD_REQUEST_SEND.reset(token)


@contextlib.contextmanager
def scope(**fields: Any) -> Iterator[None]:
    values = current()
    values.update(fields)
    token = _CONTEXT.set(values)
    try:
        yield
    finally:
        _CONTEXT.reset(token)


@contextlib.contextmanager
def collect(value: "Batch | None") -> Iterator["Batch | None"]:
    """Temporarily restore an explicit owner, including a shared output task."""
    token = _BATCH.set(value)
    try:
        yield value
    finally:
        _BATCH.reset(token)


# ---- Fields written (record format 1.7.0) -------------------------------------
# Each record kind keeps the fields in _KEEP and nothing else; _write applies it
# just before the line is written, so values are never changed, only left out.
# _KEEP_ALL keeps a value as it is; a dict keeps the keys it lists (each by its
# own rule); a one-item list applies that rule to every item of a list. The
# pool_task kinds not in _KEEP are no longer written. Other kinds are written
# as they are. A stage keeps its durations (and the times and ranges listed for
# it below); a stage object is written even when none of its fields is.
_KEEP_ALL = True
_STAGE_FIELDS = dict.fromkeys(("duration_ns", "device_duration_ns"), _KEEP_ALL)
_KEEP_STAGES: dict[str, Any] = dict.fromkeys(
    (
        "req_resolve",
        "render",
        "tokenize",
        "add_request",
        "detokenize",
        "queue",
        "hash",
        "kv_ready_wait",
        "lookup",
        "alloc",
        "other",
        "forward",
        "prepare_inputs",
        "lm_head",
        "submit",
        "wait_for_put",
        "sampling",
        "draft",
        "build_key",
        "prepare",
        "sync",
        "put",
        "wait_for_transfer",
    ),
    _STAGE_FIELDS,
)
_KEEP_STAGES["add_request"] = {**_STAGE_FIELDS, "end_ns": _KEEP_ALL}
_KEEP_STAGES["queue"] = {
    **_STAGE_FIELDS,
    "start_ns": _KEEP_ALL,
    "initial_wait_ns": _KEEP_ALL,
    "ranges": [{"execution_id": _KEEP_ALL}],
}
_KEEP_STAGES["hash"] = {
    **_STAGE_FIELDS,
    "dropped_ranges": _KEEP_ALL,
    "ranges": [dict.fromkeys(("execution_id", "start_ns", "end_ns"), _KEEP_ALL)],
}
_KEEP_STAGES["detokenize"] = {
    **_STAGE_FIELDS,
    "dropped_ranges": _KEEP_ALL,
    "ranges": [
        dict.fromkeys(
            ("execution_id", "duration_ns", "start_ns", "end_ns"), _KEEP_ALL
        )
    ],
}
_KEEP_STAGES["kv_ready_wait"] = {
    **_STAGE_FIELDS,
    "ranges": [{"scheduled_execution_id": _KEEP_ALL}],
}
_KEEP_COMMON: dict[str, Any] = dict.fromkeys(
    (
        "event",
        "version",
        "host",
        "pid",
        "native_tid",
        "run_id",
        "timestamp_ns",
        "record_id",
        "status",
        "scope",
        "phase",
        "operation",
        "transfer_role",
        "tp_rank",
        "request_id",
        "request_ids",
        "execution_id",
        "start_ns",
        "end_ns",
        "duration_ns",
        "task_id",
        "request_generation",
        "queued_ns",
        "request_done_ns",
    ),
    _KEEP_ALL,
)
_KEEP_COMMON["stages"] = _KEEP_STAGES
# The request key of the kinds the node filter writes out.
_KEEP_WRITTEN_IDS = dict.fromkeys(
    ("observation_id", "external_req_id", "api_request_id"), _KEEP_ALL
)
_KEEP_POOL = {
    **_KEEP_COMMON,
    **dict.fromkeys(
        ("member_count", "members_dropped", "queue_enter_ns", "counters"),
        _KEEP_ALL,
    ),
}
_KEEP_POOL_WRITTEN = {
    **_KEEP_POOL,
    **_KEEP_WRITTEN_IDS,
    "members": [{"request_id": _KEEP_ALL}],
    "native_calls_dropped": _KEEP_ALL,
    "native_calls": [
        dict.fromkeys(
            (
                "operation",
                "native_tid",
                "start_wall_ns",
                "end_wall_ns",
                "submitted_keys",
                "submitted_bytes",
                "duration_ns",
            ),
            _KEEP_ALL,
        )
    ],
}
# A load task also keeps the duration of its Mooncake read call (the P-side
# start_load_kv split reads it); a save task does not.
_KEEP_POOL_LOAD_WRITTEN = {
    **_KEEP_POOL_WRITTEN,
    "associated_stages": {"backend_mooncake_get": {"duration_ns": _KEEP_ALL}},
}
_KEEP: dict[str, Any] = {
    "api_summary[http]": {
        **_KEEP_COMMON,
        **_KEEP_WRITTEN_IDS,
        "http_status": _KEEP_ALL,
        "links": [dict.fromkeys(("kind", "external_req_id"), _KEEP_ALL)],
    },
    "api_summary[engine_submission]": {
        **_KEEP_COMMON,
        **_KEEP_WRITTEN_IDS,
        "submission_id": _KEEP_ALL,
        "links": [
            dict.fromkeys(("kind", "request_id", "start_ns", "end_ns"), _KEEP_ALL)
        ],
    },
    "api_summary[request]": {
        **_KEEP_COMMON,
        **_KEEP_WRITTEN_IDS,
        "submission_id": _KEEP_ALL,
        "diag_level": _KEEP_ALL,
        "official": dict.fromkeys(
            (
                "e2e_latency",
                "time_to_first_token",
                "mean_time_per_output_token",
                "num_prompt_tokens",
                "num_cached_tokens",
                "num_generation_tokens",
                "status",
                "queued_time",
                "prefill_time",
                "decode_time",
            ),
            _KEEP_ALL,
        ),
        "terminal": dict.fromkeys(("detokenize_duration_ns", "status"), _KEEP_ALL),
    },
    "core_summary[request]": {
        **_KEEP_COMMON,
        **_KEEP_WRITTEN_IDS,
        "diag_level": _KEEP_ALL,
        "members": [dict.fromkeys(("request_id", "executions"), _KEEP_ALL)],
    },
    "core_summary[execution]": _KEEP_COMMON,
    "worker_summary[execute]": {
        **_KEEP_COMMON,
        "no_forward": _KEEP_ALL,
        "cudagraph_runtime_mode": _KEEP_ALL,
    },
    "worker_summary[sample]": _KEEP_COMMON,
    "pool_task[task]:load": _KEEP_POOL_LOAD_WRITTEN,
    "pool_task[task]:save": _KEEP_POOL_WRITTEN,
    "pool_task[task]:load_submit": _KEEP_POOL,
    "pool_task[task]:save_wait": _KEEP_POOL,
    "pool_task[task]:unknown": _KEEP_POOL,
    "pd_transfer_summary[task]": _KEEP_COMMON,
    "pd_transfer_summary[link]": _KEEP_COMMON,
    "pd_transfer_summary[request_generation]": {
        **_KEEP_COMMON,
        **_KEEP_WRITTEN_IDS,
        **dict.fromkeys(
            (
                "error_type",
                "native_calls_dropped",
                "kv_load_envelope_ns",
                "transfer_envelope_ns",
                "task_max_queue_wait_ns",
                "task_max_meta_fetch_ns",
                "task_max_prepare_ns",
                "submitted_tasks",
                "succeeded_tasks",
                "failed_tasks",
                "skipped_tasks",
                "submitted_bytes",
                "succeeded_bytes",
                "failed_bytes",
                "kv_blocks",
            ),
            _KEEP_ALL,
        ),
    },
}


def _kind(values: dict[str, Any]) -> str:
    event = values.get("event")
    sub = values.get("scope")
    if sub is None:
        sub = values.get("phase")
    name = f"{event}[{sub}]" if sub is not None else str(event)
    if event == "pool_task":
        return f"{name}:{values.get('operation')}"
    return name


def _kept(value: Any, rule: Any) -> Any:
    if rule is _KEEP_ALL:
        return value
    if isinstance(rule, list):
        if not isinstance(value, list):
            return value
        return [_kept(item, rule[0]) for item in value]
    if not isinstance(value, dict):
        return value
    return {
        key: _kept(item, rule[key]) for key, item in value.items() if key in rule
    }


def _keep_fields(values: dict[str, Any]) -> dict[str, Any] | None:
    """The record as written: only the fields its kind keeps; None when the
    kind is no longer written (record format 1.7.0)."""
    rule = _KEEP.get(_kind(values))
    if rule is None:
        return None if values.get("event") == "pool_task" else values
    return _kept(values, rule)


def _number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    )


def _write(event: str, fields: dict[str, Any]) -> None:
    try:
        values = dict(fields)
        values.update(
            event=event,
            version=2,
            host=_HOST,
            pid=os.getpid(),
            native_tid=threading.get_native_id(),
            run_id=_RUN,
            timestamp_ns=time.monotonic_ns(),
            record_id=new_id("record"),
        )
        kept = _keep_fields(values)
        if kept is None:
            return
        _LOG.info("[PD_DIAG] %s", json.dumps(kept, separators=(",", ":")))
    except Exception:
        # Diagnostics must not replace a serving failure or fail a response.
        pass


def _no_batch() -> None:
    """What an unpickled Batch becomes (see Batch.__reduce__)."""
    return None


class Batch:
    """One original lifecycle's bounded timing/identity accumulator."""

    def __init__(
        self,
        event: str,
        *,
        hooked_point: tuple[str, ...] | str | None = None,
        hooked_group: str | None = None,
        **identity: Any,
    ):
        if event not in _SUMMARIES:
            raise ValueError(f"Not a compact summary type: {event}")
        self.event = event
        # P9: when the points that produce this summary record on the node side, the summary
        # is still built and still carries the step's state, and only the write is skipped.
        points = (hooked_point,) if isinstance(hooked_point, str) else (hooked_point or ())
        self.silent = bool(
            (points or hooked_group) and point_hooked(*points, group=hooked_group)
        )
        self.fields = {**current(), **identity}
        self.stages: dict[str, dict[str, Any]] = {}
        self.links: list[dict[str, Any]] = []
        self.closed = False
        self._lock = threading.RLock()
        self._dropped = 0
        # Where a silent summary's assembled record goes, if anywhere. Set by deliver_to.
        self.receiver: Any = None

    # A Batch is live diagnostic state with a lock. When an object that refers to it is deep-copied or pickled (for
    # example RequestOutput.metrics, a RequestStateStats), the copy gets None in its place instead of failing.
    def __deepcopy__(self, memo: dict) -> None:
        return None

    def __reduce__(self):
        return (_no_batch, ())

    def deliver_to(self, receiver: Any) -> None:
        """Hand this summary's record to ``receiver(event, values)`` when it is finished instead of
        dropping it, for a summary that is silent because its points record on the node side (P9).

        The node side's wrapper is outside the construct that built the summary and cannot reach it
        once that construct has returned, so the record is delivered while it still can be and the
        wrapper takes it from where the receiver put it. The receiver is called outside this
        object's lock, exactly once, and what it is given is the whole assembled record, the same
        mapping ``_write`` would have been given.
        """
        self.receiver = receiver

    def update(self, **fields: Any) -> None:
        with self._lock:
            if not self.closed:
                self.fields.update(fields)

    def add_stage(
        self,
        name: str,
        *,
        start_ns: int | None = None,
        end_ns: int | None = None,
        duration_ns: int | None = None,
        calls: int = 1,
        status: str = "ok",
        **attributes: Any,
    ) -> None:
        if duration_ns is None and _number(start_ns) and _number(end_ns):
            duration_ns = end_ns - start_ns
        exceptions = attributes.pop("exceptions", None)
        failed = status in ("error", "failed", "cancelled", "exception")
        with self._lock:
            if self.closed:
                return
            if name not in self.stages and len(self.stages) >= _MAX_ITEMS:
                self._dropped += 1
                return
            value = self.stages.setdefault(
                name,
                {
                    "calls": 0,
                    "duration_ns": 0,
                    "start_ns": None,
                    "end_ns": None,
                    "status": status,
                    "exceptions": 0,
                    "measured_calls": 0,
                    "skipped_calls": 0,
                    "unmeasured_calls": 0,
                },
            )
            count = calls if _number(calls) else 1
            value["calls"] += count
            if status in ("skipped", "fused"):
                value["skipped_calls"] += count
                if not value["measured_calls"]:
                    value["status"] = status
                    value["duration_ns"] = None
                elif not value["unmeasured_calls"] and not value["exceptions"]:
                    value["status"] = "mixed"
            elif status in ("missing", "invalid") or not _number(duration_ns):
                value["unmeasured_calls"] += max(count, 1)
                value["status"] = (
                    status
                    if status in ("missing", "invalid")
                    else "invalid"
                    if duration_ns is not None
                    else "missing"
                )
                value["duration_ns"] = None
            else:
                value["measured_calls"] += count
                if not value["unmeasured_calls"]:
                    value["duration_ns"] = (value["duration_ns"] or 0) + duration_ns
                    if failed or not value["exceptions"]:
                        value["status"] = (
                            "mixed"
                            if status == "ok" and value["skipped_calls"]
                            else status
                        )
            if _number(start_ns):
                old = value["start_ns"]
                value["start_ns"] = start_ns if old is None else min(old, start_ns)
            if _number(end_ns):
                old = value["end_ns"]
                value["end_ns"] = end_ns if old is None else max(old, end_ns)
            value["exceptions"] += (
                max(exceptions, int(failed)) if _number(exceptions) else int(failed)
            )
            value.update(attributes)

    def add_link(self, kind: str, **identity: Any) -> None:
        link = {"kind": kind, **identity}
        with self._lock:
            if self.closed or link in self.links:
                return
            if len(self.links) >= _MAX_ITEMS:
                self._dropped += 1
            else:
                self.links.append(link)

    def capture(self, event: str, **fields: Any) -> None:
        """Merge retained observations, not old leaf-record stdout."""
        stage = _SPANS.get(event)
        if stage is not None:
            values = dict(fields)
            values.pop("event", None)
            self.add_stage(stage, **values)
        elif event == "request_summary":
            self.update(official=dict(fields))
        elif event == "frontend_request_terminal":
            duration = fields.get("detokenize_duration_ns")
            if duration is not None:
                calls = fields.get("detokenize_calls", 1)
                self.add_stage(
                    "detokenize",
                    duration_ns=duration,
                    calls=calls,
                    status=(
                        "skipped"
                        if calls == 0
                        else "ok"
                        if fields.get("error_type") is None
                        else "error"
                    ),
                )
            self.update(terminal=dict(fields))
        elif event in _LINK_EVENTS:
            self.add_link(
                event, **{k: v for k, v in fields.items() if k in _LINK_FIELDS}
            )

    def finish(self, status: str = "ok", **fields: Any) -> None:
        with self._lock:
            if self.closed:
                return
            self.closed = True
            values = {
                **self.fields,
                **fields,
                "stages": self.stages,
                "links": self.links,
                "status": status,
                "complete": (
                    fields.get("complete", self.fields.get("complete", True))
                    and not self._dropped
                ),
                "dropped_observations": self._dropped,
            }
        if self.silent:
            receiver = self.receiver
            if receiver is None:
                return              # recorded on the node side in this round (P9)
            try:                    # delivered for the node side to write; never a serving failure
                receiver(self.event, values)
            except Exception:
                pass
            return
        _write(self.event, values)


@contextlib.contextmanager
def batch(event: str, **identity: Any) -> Iterator[Batch]:
    value = Batch(event, **identity)
    status = "ok"
    error_type = None
    try:
        with collect(value):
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
        value.finish(status=status, error_type=error_type)


def emit(event: str, **fields: Any) -> None:
    if event in _SUMMARIES:
        _write(event, {**current(), **fields})
        return
    value = current_batch()
    if value is not None:
        value.capture(event, **fields)


@contextlib.contextmanager
def span(event: str, **fields: Any) -> Iterator[dict[str, Any]]:
    """Measure retained host calls and necessary scheduler formula inputs."""
    if event not in _SPANS and event not in _INTERNAL_SPANS:
        yield {}
        return
    values = dict(fields)
    start = time.monotonic_ns()
    values.update(start_ns=start, status="ok")
    try:
        yield values
    except BaseException as exc:
        values["status"] = (
            "cancelled"
            if isinstance(exc, (KeyboardInterrupt, GeneratorExit))
            or type(exc).__name__ == "CancelledError"
            else "error"
        )
        values["error_type"] = type(exc).__name__
        raise
    finally:
        end = time.monotonic_ns()
        values.update(end_ns=end, duration_ns=end - start)
        value = current_batch()
        if value is not None and event in _SPANS:
            value.capture(event, **values)
