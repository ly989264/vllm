# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The gate of the panel 2 diagnostics and the guards of the two permanently in-place points.

Both modules under test are pure Python and import nothing of vLLM but the logger, so this test
loads them from the source tree under their own names with a stub ``vllm`` package around them: it
runs without vLLM being installed and without pulling in torch. When vLLM is already imported the
module is skipped, because the stub tree cannot then be put in its place; the same ground is covered
in that case by the lab checks of batch 0 (S21, P6, P9).

Run it on a machine without vLLM with::

    python3.12 -m pytest --noconftest tests/v1/metrics/test_pd_diag_hooked_gate.py

The repository's own conftest pulls in the full test dependencies, which that option leaves out.
"""

import importlib.util
import sys
import types
from pathlib import Path

import pytest

if "vllm" in sys.modules:  # pragma: no cover - the installed package is in the way
    pytest.skip(
        "loads vllm.v1.metrics.pd_diagnostics from the source tree with a stub package",
        allow_module_level=True,
    )

_ROOT = Path(__file__).resolve().parents[3]
_METRICS = _ROOT / "vllm" / "v1" / "metrics"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _stub_tree():
    """The least of vLLM the two modules import: a package tree and init_logger."""
    for name in ("vllm", "vllm.v1", "vllm.v1.metrics", "vllm.v1.metrics.pd_hooks"):
        module = types.ModuleType(name)
        module.__path__ = []  # type: ignore[attr-defined]
        sys.modules[name] = module
    logger_module = types.ModuleType("vllm.logger")
    logger_module.init_logger = lambda name: __import__("logging").getLogger(name)
    sys.modules["vllm.logger"] = logger_module

    exceptions = types.ModuleType("vllm.exceptions")

    class _ClientError(Exception):
        pass

    exceptions.GracefulHTTPError = _ClientError
    exceptions.VLLMClientError = _ClientError
    sys.modules["vllm.exceptions"] = exceptions

    step_metrics = types.ModuleType("vllm.v1.metrics.pd_hooks.metrics")
    step_metrics.step_enabled = lambda: False
    step_metrics.step_kind = lambda output: "decode"
    sys.modules["vllm.v1.metrics.pd_hooks.metrics"] = step_metrics


@pytest.fixture
def modules(monkeypatch):
    saved = {
        name: sys.modules.get(name)
        for name in list(sys.modules)
        if name == "vllm" or name.startswith("vllm.")
    }
    _stub_tree()
    diag = _load("vllm.v1.metrics.pd_diagnostics", _METRICS / "pd_diagnostics.py")
    sys.modules["vllm.v1.metrics"].pd_diagnostics = diag
    engine = _load("vllm.v1.metrics.pd_hooks.engine", _METRICS / "pd_hooks" / "engine.py")
    try:
        yield diag, engine
    finally:
        for name in list(sys.modules):
            if name == "vllm" or name.startswith("vllm."):
                del sys.modules[name]
        for name, module in saved.items():
            if module is not None:
                sys.modules[name] = module


def _gate(diag, value):
    if value is None:
        diag._HOOKED = frozenset()
    else:
        diag._HOOKED = diag.parse_hooked_points(value)[0]


# ------------------------------------------------------------------------------- the gate

def test_the_list_is_parsed_as_the_node_side_parses_it(modules):
    diag, _ = modules
    assert diag.parse_hooked_points("V16,V57,group:engine_step_frame") == (
        frozenset({"V16", "V57", "group:engine_step_frame"}),
        "env",
    )
    assert diag.parse_hooked_points(" V16 , ,V57, ") == (frozenset({"V16", "V57"}), "env")
    for raw in (None, "", "   ", ",,"):
        assert diag.parse_hooked_points(raw) == (frozenset(), "default")
    for raw in ("V16;V57", "V 16", "*"):
        assert diag.parse_hooked_points(raw) == (frozenset(), "invalid")


def test_an_invalid_list_leaves_every_point_recording_here(modules, monkeypatch):
    """The fallback of both sides is the same, so exactly one side records (R4, P6)."""
    diag, _ = modules
    monkeypatch.setenv(diag.HOOKED_ENV, "V49;V50")
    assert diag.hooked_points() == frozenset()
    assert diag.hooked_source() == "invalid"
    assert diag.point_hooked("V49") is False


def test_the_value_is_read_once_per_process(modules, monkeypatch):
    diag, _ = modules
    monkeypatch.setenv(diag.HOOKED_ENV, "V16")
    assert diag.hooked_points() == frozenset({"V16"})
    monkeypatch.setenv(diag.HOOKED_ENV, "V16,V57")
    assert diag.hooked_points() == frozenset({"V16"})


def test_a_point_of_a_named_group_is_hooked_with_the_group(modules):
    diag, engine = modules
    _gate(diag, "group:engine_step_frame")
    for point in ("V44", "V46", "V47", "V48", "V49", "V50"):
        assert diag.point_hooked(point) is True, point
    assert diag.point_hooked("V16") is False


def test_naming_part_of_a_group_names_the_whole_group(modules):
    """C34: a group is the smallest unit that moves, so half of it switched is all of it."""
    diag, _ = modules
    _gate(diag, "V46")
    assert diag.point_hooked("V49") is True
    assert diag.point_hooked("V50") is True
    assert diag.point_hooked("V16") is False


def test_the_closure_of_a_group_is_written_to_the_self_check_once(modules):
    """C5: the node side writes `group_closure`, and so does this side, so that the lab can compare
    what the two sides made of one list."""
    diag, _ = modules
    _gate(diag, "V46")
    assert diag.point_hooked("V49") is True
    assert diag.point_hooked("V50") is True
    entries = [key for key in diag.selfcheck_counts() if "group_closure" in key]
    assert entries == ["group:engine_step_frame:group_closure listed=V46"]
    assert diag.selfcheck_counts()[entries[0]] == 1


def test_the_membership_table_matches_the_group_of_the_engine_path(modules):
    diag, engine = modules
    assert engine.GROUP_STEP_FRAME in diag.HOOKED_GROUPS
    members = diag.HOOKED_GROUPS[engine.GROUP_STEP_FRAME]
    assert set(engine._GROUP_STEP_FRAME_POINTS) <= members
    assert {"V49", "V50"} <= members


# -------------------------------------------------------- the record, not the control flow

def test_a_hooked_summary_is_built_but_not_written(modules):
    """P9: the control flow is unchanged and only the record is skipped."""
    diag, engine = modules
    written = []
    diag._write = lambda event, fields: written.append(event)

    _gate(diag, None)
    loud = diag.Batch(
        "core_summary",
        hooked_point=engine._GROUP_STEP_FRAME_POINTS,
        hooked_group=engine.GROUP_STEP_FRAME,
    )
    assert loud.silent is False
    loud.update(execution_id="e1")
    loud.finish()
    assert written == ["core_summary"]
    assert loud.fields["execution_id"] == "e1"

    _gate(diag, "group:engine_step_frame")
    silent = diag.Batch(
        "core_summary",
        hooked_point=engine._GROUP_STEP_FRAME_POINTS,
        hooked_group=engine.GROUP_STEP_FRAME,
    )
    assert silent.silent is True
    silent.update(execution_id="e2")
    silent.add_stage("lookup", start_ns=1, end_ns=2)
    silent.finish()
    assert written == ["core_summary"]                 # nothing new was written
    assert silent.fields["execution_id"] == "e2"       # the state the readers need is still there
    assert silent.closed is True


def test_a_summary_without_the_keywords_is_never_silent(modules):
    diag, _ = modules
    _gate(diag, "group:engine_step_frame")
    assert diag.Batch("api_summary").silent is False


# -------------------------------------------- the guards of the in-place V49 and V50 (C35)

class _Scheduler:
    def schedule(self, throttle=False):
        return _Output()


class _Output:
    num_scheduled_tokens: dict = {}
    total_num_scheduled_tokens = 0
    pd_execution_id = None


class _Parallel:
    data_parallel_index = 0


class _Config:
    kv_transfer_config = None
    parallel_config = _Parallel()


class _Engine:
    def __init__(self):
        self.scheduler = _Scheduler()
        self.vllm_config = _Config()
        self.batch_queue = []

    def _should_throttle_prefills(self):
        return False


def test_resume_without_a_frame_reports_and_skips(modules):
    """V49 is read in core.py:835 in every round: with no frame it used to raise AttributeError."""
    diag, engine = modules
    skips = []
    diag.set_selfcheck_sink(lambda point, reason: skips.append((point, reason)))
    engine.resume(_Engine(), _Output())              # must not raise
    assert skips == [("V49", "no step frame")]


def test_resume_without_the_mapping_reports_and_skips(modules):
    """The second break of C34 group 6: the popped output was never registered (KeyError)."""
    diag, engine = modules
    skips = []
    diag.set_selfcheck_sink(lambda point, reason: skips.append((point, reason)))
    frame = engine._StepFrame()
    token = engine._FRAME.set(frame)
    try:
        engine.resume(_Engine(), _Output())
    finally:
        engine._FRAME.reset(token)
    assert skips == [("V49", "popped output not registered")]


def test_complete_popped_without_a_frame_or_a_summary_reports_and_skips(modules):
    diag, engine = modules
    skips = []
    diag.set_selfcheck_sink(lambda point, reason: skips.append((point, reason)))
    engine.complete_popped(_Engine(), _Output(), None)
    frame = engine._StepFrame()
    token = engine._FRAME.set(frame)
    try:
        engine.complete_popped(_Engine(), _Output(), None)
        engine.complete_popped(_Engine(), _Output(), _Output())
    finally:
        engine._FRAME.reset(token)
    assert skips == [
        ("V50", "no step frame"),
        ("V50", "no summary for the popped output"),
        ("V50", "no summary for the popped output"),
        ("V50", "no summary for the deferred output"),
    ]


def test_the_normal_path_still_records_what_it_did(modules):
    """The guards must not change the normal path: the popped summary is finished there."""
    diag, engine = modules
    written = []
    diag._write = lambda event, fields: written.append(fields)
    _gate(diag, None)

    engine_core = _Engine()
    output = _Output()
    summary = diag.Batch("core_summary", request_id=None)
    frame = engine._StepFrame()
    frame.submitted = summary
    engine._queued(engine_core)[id(output)] = (output, summary)
    token = engine._FRAME.set(frame)
    try:
        engine.resume(engine_core, output)
        assert frame.completed is summary
        engine.complete_popped(engine_core, output, None)
    finally:
        engine._FRAME.reset(token)
    assert len(written) == 1
    assert written[0]["status"] == "ok"
    assert engine._queued(engine_core) == {}


def test_a_tripped_group_bypasses_the_in_place_readers(modules):
    """G5's linkage: the group's breaker is the node side's, asked through set_bypass_query."""
    diag, engine = modules
    written = []
    diag._write = lambda event, fields: written.append(fields)
    diag.set_bypass_query(
        lambda point, group=None: group == engine.GROUP_STEP_FRAME
    )

    engine_core = _Engine()
    output = _Output()
    summary = diag.Batch("core_summary", request_id=None)
    frame = engine._StepFrame()
    engine._queued(engine_core)[id(output)] = (output, summary)
    token = engine._FRAME.set(frame)
    try:
        engine.resume(engine_core, output)
        assert frame.completed is None               # no scope was entered for the popped step
        engine.complete_popped(engine_core, output, None)
    finally:
        engine._FRAME.reset(token)
    assert written == []                             # nothing recorded while the group is bypassed
    assert engine._queued(engine_core) == {}         # and the mapping is still cleaned up


def test_a_skip_without_a_sink_is_counted_here(modules):
    diag, engine = modules
    engine.resume(_Engine(), _Output())
    engine.resume(_Engine(), _Output())
    assert diag.selfcheck_counts()["V49:no step frame"] == 2


# ------------------------------------------------------- the anchor map of the hook decorators

#: The seven coupling groups of C34, group 5 split per pending table. The node package and
#: vllm_ascend keep the same table; any drift between the three breaks this test on one side and
#: the matching test on the other (R4: a group half switched records on neither side).
CANONICAL_GROUPS = {
    "group:scheduler_output_execution_id": {"V19", "V24", "recompute_scheduler-05"},
    "group:pool_execution_id": {
        "metadata-06",
        "metadata-07",
        "metadata-08",
        "metadata-09",
        "metadata-10",
        "metadata-11",
        "pool_scheduler-02",
        "pool_scheduler-03",
    },
    "group:submission_start": {"V36", "V55"},
    "group:candidate_wait": {"V22", "recompute_scheduler-03"},
    "group:pool_pending": {
        "kv_transfer-02",
        "kv_transfer-03",
        "kv_transfer-04",
        "kv_transfer-06",
    },
    "group:hybrid_request_tasks": {
        "mooncake_hybrid_connector-04",
        "mooncake_hybrid_connector-05",
        "mooncake_hybrid_connector-13",
        "mooncake_hybrid_connector-18",
    },
    "group:engine_step_frame": {"V44", "V46", "V47", "V48", "V49", "V50"},
    "group:harmony_render": {"V13", "V14"},
}


def test_the_group_table_holds_all_seven_coupling_groups(modules):
    """C34 and C20: the gate image is frozen in batch 0, so every group of the first round is in
    the table from the start, cross-repository members included."""
    diag, _ = modules
    assert {name: set(members) for name, members in diag.HOOKED_GROUPS.items()} == (
        CANONICAL_GROUPS
    )


def test_an_anchor_is_resolved_by_the_function_the_hook_is_applied_to(modules):
    """One decorator serves several anchors, so the gate is decided by the decorated function."""
    diag, _ = modules

    def fake(self):
        return None

    fake.__module__ = "vllm.v1.worker.gpu.kv_connector"
    fake.__qualname__ = "ActiveKVConnector._start_load_kv"
    assert diag.anchor_of(fake) == "V73"
    fake.__module__ = "vllm_ascend.hisparse.pcp"
    fake.__qualname__ = "PCPHiSparseConnector._start_load_kv"
    assert diag.anchor_of(fake) == "pcp-02"      # the Ascend override of the same decorator


def test_the_hook_gives_way_only_for_the_anchors_that_are_listed(modules):
    diag, _ = modules

    def fake(self):
        return None

    fake.__module__ = "vllm.v1.request"
    fake.__qualname__ = "Request.update_block_hashes"
    _gate(diag, None)
    assert diag.hooked_decoration(fake) is False      # nothing listed: the patch records
    _gate(diag, "V70")
    assert diag.hooked_decoration(fake) is True
    _gate(diag, "V57")
    assert diag.hooked_decoration(fake) is False      # another point of the same process


def test_an_anchor_missing_from_the_map_is_recorded_instead_of_recording_twice(modules):
    """A hole in the map must be visible: without it the point would record on both sides."""
    diag, _ = modules

    def fake(self):
        return None

    fake.__module__ = "vllm.v1.worker.gpu.model_runner"
    fake.__qualname__ = "GPUModelRunner.not_an_anchor"
    _gate(diag, "V70")
    assert diag.hooked_decoration(fake) is False
    assert diag.selfcheck_counts() == {
        "GPUModelRunner.not_an_anchor:anchor not in HOOKED_ANCHORS": 1
    }


def test_every_point_of_the_c32_whitelist_of_this_repository_is_in_the_map(modules):
    """The 16 points of C32 that this repository implements, each with every anchor of it: the
    gate image must cover all of them before it is frozen (C20)."""
    diag, _ = modules
    counted: dict[str, int] = {}
    for anchor in diag.HOOKED_ANCHORS.values():
        counted[anchor] = counted.get(anchor, 0) + 1
    assert counted["V06"] == 3
    assert counted["V16"] == 6
    assert counted["V73"] == 3
    assert counted["V77"] == 2
    for point in ("V57", "V70"):
        assert counted[point] == 1
    assert {"pcp-02", "pcp-03"} <= set(diag.HOOKED_ANCHORS.values())


# ------------------------------------------------------------------ C34 group 7 (V13 and V14)

@pytest.fixture
def render(modules):
    """pd_hooks/render.py on top of the stubbed module tree."""
    diag, _ = modules
    module = _load(
        "vllm.v1.metrics.pd_hooks.render", _METRICS / "pd_hooks" / "render.py"
    )
    return diag, module


def test_group_seven_records_on_one_side_only(render):
    diag, module = render
    _gate(diag, None)
    rendered = module.harmony_render(lambda messages: [1, 2, 3], ["m"])
    assert rendered == [1, 2, 3]
    assert module._HARMONY_RENDER.get() is not None      # the patch keeps the timing

    _gate(diag, "V13")                                    # the group closes over V14 as well
    module._HARMONY_RENDER.set(None)
    rendered = module.harmony_render(lambda messages: [4], ["m"])
    assert rendered == [4]                                # the render itself still runs
    assert module._HARMONY_RENDER.get() is None           # and nothing was recorded here


def test_the_reader_of_group_seven_survives_a_missing_timing(render):
    """C34 group 7: V13 gone and V14 left would read None and raise. With the guard the boundary
    is skipped and the skip is recorded, so the group is a silent one from batch 0 on."""
    diag, module = render
    _gate(diag, None)
    module._HARMONY_RENDER.set(None)
    engine_input: dict = {}
    module.harmony_rendered_boundary(engine_input)
    assert engine_input == {}
    assert diag.selfcheck_counts() == {"V14:no harmony render timing": 1}


def test_the_reader_of_group_seven_is_skipped_when_the_group_is_hooked(render):
    diag, module = render
    _gate(diag, "V14")
    module._HARMONY_RENDER.set({"end_ns": 5})
    engine_input: dict = {}
    module.harmony_rendered_boundary(engine_input)
    assert engine_input == {}                             # the node side writes the boundary
    assert module._HARMONY_RENDER.get() == {"end_ns": 5}  # and the timing is left untouched


def test_the_boundary_is_written_on_the_normal_path(render):
    diag, module = render
    _gate(diag, None)
    module._HARMONY_RENDER.set({"end_ns": 7})
    engine_input: dict = {}
    module.harmony_rendered_boundary(engine_input)
    assert engine_input["pd_tokenization"]["end_ns"] == 7
    assert engine_input["pd_tokenization"]["status"] == "fused"


def test_a_gated_decorator_returns_the_function_unchanged(render):
    """What the gate does at an anchor: the decorator is applied but adds nothing, so the upstream
    anchor line stays and the control flow is the unwrapped one (P9)."""
    diag, module = render

    def render_prompts(self, prompts):
        return list(prompts)

    render_prompts.__module__ = "vllm.renderers.base"
    render_prompts.__qualname__ = "BaseRenderer.render_prompts"

    _gate(diag, None)
    wrapped = module.render_scope("render_prompts")(render_prompts)
    assert wrapped is not render_prompts                  # the patch records here

    _gate(diag, "V06")
    assert module.render_scope("render_prompts")(render_prompts) is render_prompts


# ------------------------------- the point level gate of the remaining stage B anchors (C20, P9)

@pytest.fixture
def hooks(modules):
    """The hook modules whose anchors consult the gate when they run, on the stubbed tree."""
    diag, _ = modules
    package = sys.modules["vllm.v1.metrics.pd_hooks"]
    loaded = {}
    for name in ("request", "render", "scheduler", "output", "worker", "frontend"):
        loaded[name] = _load(
            "vllm.v1.metrics.pd_hooks." + name, _METRICS / "pd_hooks" / (name + ".py")
        )
        setattr(package, name, loaded[name])
    return diag, types.SimpleNamespace(**loaded)


def _written(diag):
    """Collect what this side writes, instead of sending it anywhere."""
    records: list = []
    diag._write = lambda event, fields: records.append(event)
    return records


class _Untouched:
    """An object the patch must not read after it has given way."""

    def __getattr__(self, name):
        raise AssertionError("the patch read %r after giving way" % name)


def test_every_stage_b_anchor_has_one_of_the_three_answers_in_the_table(modules):
    """Phase 1's stage B deletes 73 anchors of this side, 41 gate keys: each one is gated here, is
    built silent, or is named as state of C35. Nothing is left without an answer (C20)."""
    diag, _ = modules
    kinds: dict[str, int] = {}
    for key, note in diag.STAGE_B_GATING.items():
        assert diag._HOOKED_ENTRY.match(key), key
        kind = note.split(":")[0]
        assert kind in ("gate", "silent", "state"), note
        kinds[kind] = kinds.get(kind, 0) + 1
    assert len(diag.STAGE_B_GATING) == 41
    assert kinds == {"gate": 31, "state": 10}
    # The three anchors of NPUModelRunner.sample record through this repository's helpers.
    assert {"model_runner-05", "model_runner-06", "model_runner-07"} <= set(
        diag.STAGE_B_GATING
    )
    # Every anchor the decoration time gate resolves is one of those keys, but for the anchors of
    # the other repository and for V80, whose three anchors a later phase moves: the gate image is
    # frozen after batch 0 (C20), so its gate is in place before the anchors move.
    assert set(diag.HOOKED_ANCHORS.values()) - {"pcp-02", "pcp-03", "V80"} <= set(
        diag.STAGE_B_GATING
    )


def test_the_render_points_give_way_without_touching_the_prompt(hooks):
    diag, hook = hooks
    _written(diag)
    summary = diag.Batch("api_summary")

    _gate(diag, None)
    prompt = {"prompt_token_ids": [1, 2]}
    with diag.collect(summary):
        assert hook.render.tokenize_skipped_if_pretokenized(prompt) is not prompt
    assert list(summary.stages) == ["tokenize"]

    _gate(diag, "V07")
    skipped = diag.Batch("api_summary")
    with diag.collect(skipped):
        assert hook.render.tokenize_skipped_if_pretokenized(prompt) is prompt
    assert skipped.stages == {}                        # the record is the node side's

    _gate(diag, "V12")
    with diag.collect(skipped):
        hook.render.reused_prompt_skipped([1, 2, 3])
    assert skipped.stages == {}
    _gate(diag, None)
    with diag.collect(skipped):
        hook.render.reused_prompt_skipped([1, 2, 3])
    assert set(skipped.stages) == {"render", "tokenize"}


def test_the_tokenizer_call_is_handed_back_unwrapped(hooks):
    diag, hook = hooks

    def tokenize_prompt(prompt, params):
        return {"prompt_token_ids": [1]}

    _gate(diag, None)
    assert hook.render.tokenize("tokenizer_sync", tokenize_prompt) is not tokenize_prompt
    _gate(diag, "V08")
    assert hook.render.tokenize("tokenizer_sync", tokenize_prompt) is tokenize_prompt
    assert (
        hook.render.tokenize_async("tokenizer_async_await", tokenize_prompt)
        is tokenize_prompt
    )


def test_the_scheduler_points_give_way_before_they_read_the_scheduler(hooks):
    diag, hook = hooks
    _gate(diag, "V20")
    hook.scheduler.shutdown(_Untouched())
    _gate(diag, "V27")
    hook.scheduler.kv_ready_promoted(_Untouched(), _Untouched())

    def get_num_new_matched_tokens(request, blocks):
        return 0

    _gate(diag, "V29")
    assert hook.scheduler.lookup(_Untouched(), get_num_new_matched_tokens) is (
        get_num_new_matched_tokens
    )
    _gate(diag, None)
    assert hook.scheduler.lookup(None, get_num_new_matched_tokens) is not (
        get_num_new_matched_tokens
    )


def test_the_execution_count_stays_while_the_step_record_gives_way(hooks):
    """V23: the counters of the request are the state base of C35 and stay; only the field the
    step's record carries is left to the node side."""
    diag, hook = hooks
    _written(diag)

    class _Request:
        pd_execution_id = None
        pd_executions = 0
        pd_decode_steps = 0
        num_computed_tokens = 4
        num_prompt_tokens = 2

    class _Sched:
        requests = {"r1": _Request()}

    sched = _Sched()
    output = types.SimpleNamespace(pd_execution_id="e1")
    summary = diag.Batch("core_summary")

    _gate(diag, "V23")
    with diag.collect(summary):
        hook.scheduler.after_schedule(sched, {"r1": 3}, {}, output, [], 3)
    assert sched.requests["r1"].pd_executions == 1
    assert sched.requests["r1"].pd_execution_id == "e1"
    assert "request_ids" not in summary.fields

    _gate(diag, None)
    with diag.collect(summary):
        hook.scheduler.after_schedule(sched, {"r1": 3}, {}, output, [], 3)
    assert summary.fields["request_ids"] == ["r1"]


def test_the_submission_is_handed_over_whole_when_its_point_is_hooked(hooks):
    """V34: the node side's wrapper of add_request builds the summary and collects it, so this side
    yields that summary instead of building a second, silent one. A second one would take the
    stages and the links of the whole call with it and nothing would be written (R4)."""
    diag, hook = hooks
    written = _written(diag)

    _gate(diag, "V34")
    node_owner = diag.Batch(
        "api_summary",
        scope="engine_submission",
        submission_id="node-1",
        external_req_id="req-1",
    )
    with diag.collect(node_owner):
        with hook.frontend.submission("req-1") as owner:
            assert owner is node_owner                  # no second summary of this side
            assert diag.current_batch() is node_owner    # the stages stay where they are written
            identity = hook.frontend.current_submission_identity()
            assert identity["submission_id"] == "node-1"
            hook.frontend.begin_fanout(types.SimpleNamespace(request_id="req-1"))
            owner.add_stage("add_request", start_ns=1, end_ns=2)
    assert node_owner.links == []                        # no self-link of a second submission
    node_owner.finish(status="accepted")
    assert written == ["api_summary"]
    assert list(node_owner.stages) == ["add_request"]

    _gate(diag, None)
    with hook.frontend.submission("req-2") as owner:
        assert owner.fields["scope"] == "engine_submission"
        assert owner.silent is False
    assert written == ["api_summary", "api_summary"]


def test_the_submission_identity_is_none_without_a_submission_of_this_side(hooks):
    diag, hook = hooks
    _gate(diag, "V34")
    assert hook.frontend.current_submission_identity() is None
    hook.frontend.begin_fanout(types.SimpleNamespace(request_id="req-1"))


def test_the_frontend_points_give_way_one_by_one(hooks):
    diag, hook = hooks
    _written(diag)
    future = object()
    watched: list = []
    hook.frontend.watch_add_request_send = lambda f: watched.append(f)

    _gate(diag, "V52")
    assert hook.frontend.watched_send(True, future) is future
    assert watched == []
    _gate(diag, None)
    assert hook.frontend.watched_send(True, future) is future
    assert watched == [future]

    processor = types.SimpleNamespace(process_inputs_async="upstream's own")
    _gate(diag, "V53")
    assert hook.frontend.with_context_snapshot_of(processor) == "upstream's own"

    summary = diag.Batch("api_summary")
    _gate(diag, "V54")
    with diag.collect(summary):
        hook.frontend.link_request_id(types.SimpleNamespace(request_id="r", external_req_id="e"))
    assert summary.links == []
    _gate(diag, None)
    with diag.collect(summary):
        hook.frontend.link_request_id(types.SimpleNamespace(request_id="r", external_req_id="e"))
    assert [link["kind"] for link in summary.links] == ["request_id"]


def test_the_add_send_stage_gives_way_and_the_request_is_still_sent(hooks):
    """V40: the send itself is upstream's, so giving way measures nothing and sends as before."""
    import asyncio

    diag, hook = hooks
    _written(diag)
    sent: list = []

    class _Client:
        async def add_request_async(self, request):
            sent.append(request)

    engine = types.SimpleNamespace(engine_core=_Client())
    request = types.SimpleNamespace(request_id="r1", pd_tokenization=None)
    summary = diag.Batch("api_summary")

    _gate(diag, "V40")
    asyncio.run(hook.frontend.send_engine_request(engine, request, summary))
    assert sent == [request]
    assert summary.stages == {}

    _gate(diag, None)
    asyncio.run(hook.frontend.send_engine_request(engine, request, summary))
    assert sent == [request, request]
    assert list(summary.stages) == ["add_request"]


def test_the_shared_output_task_is_left_to_the_node_side(hooks):
    """V37: the task is still created, without this side detaching it from the submission."""
    import asyncio

    diag, hook = hooks

    async def _run(point):
        _gate(diag, point)

        async def body():
            return "done"

        task = hook.frontend.shared_task(body())
        return await task

    assert asyncio.run(_run("V37")) == "done"
    assert asyncio.run(_run(None)) == "done"


def test_the_output_points_give_way(hooks):
    diag, hook = hooks
    written = _written(diag)

    def update(new_token_ids, stop):
        return None

    _gate(diag, "V63")
    assert hook.output.detokenize(_Untouched(), _Untouched(), update) is update
    _gate(diag, None)
    assert hook.output.detokenize(None, None, update) is not update

    _gate(diag, "V68")
    hook.output.finished_request_stats(_Untouched(), "r1", "stop", _Untouched())

    summary = diag.Batch("api_summary")
    _gate(diag, "V59")
    with diag.collect(summary):
        hook.output.link_engine_request(
            "r1", types.SimpleNamespace(external_req_id="e"), None, 0
        )
    assert summary.links == []
    assert written == []


def test_the_request_summary_is_still_written_when_v58_is_hooked(hooks):
    """V58 initializes the request's state and records nothing. The terminal points that write and
    close the summary (V60, V61, V62, V64) stay in the image for the whole of phase 1, so listing
    V58 must not silence it: a silent summary would stop api_summary[request] altogether."""
    diag, hook = hooks
    written = _written(diag)
    state = types.SimpleNamespace(stats=None)

    _gate(diag, "V58")
    hook.output.init_state(state, "r1", "e1", None, 0, True, None)
    assert state.pd_batch.silent is False
    hook.output.emit_request_terminal(state, "stream_finished")
    assert written == ["api_summary"]                   # the in-place terminal still writes
    assert state.pd_batch.closed is True


def test_the_terminal_points_do_not_raise_without_the_state_of_v58(hooks):
    """Stage B deletes V58 and V67 and keeps the terminal points: without the state base they write
    nothing instead of raising into the output handler (C35)."""
    diag, hook = hooks
    written = _written(diag)
    _gate(diag, None)
    bare = types.SimpleNamespace(stats=None)

    hook.output.emit_request_terminal(bare, "stream_finished")
    hook.output.finish_request(bare)
    hook.output.terminal_failed(bare, RuntimeError("boom"))
    assert written == []
    assert bare.pd_terminal_status == "error"           # the status of a failure is still kept


def test_the_worker_points_give_way_and_the_call_itself_is_unwrapped(hooks):
    diag, hook = hooks

    def wait_for_save():
        return None

    _gate(diag, "V75")
    assert hook.worker.save_wait(_Untouched(), wait_for_save, deferred=False) is wait_for_save
    _gate(diag, None)
    assert hook.worker.save_wait(None, wait_for_save, deferred=False) is not wait_for_save

    def run(*args, **kwargs):
        return "output"

    _gate(diag, "V81")
    for mode in hook.worker._MOVABLE_FORWARD_MODES:
        assert hook.worker.forward(mode, run) is run
    # The eager call of self.model stays in the image, so it keeps recording here.
    assert hook.worker.forward("eager", run) is not run


def test_the_sampling_points_answer_to_either_repository_s_key(hooks):
    """V82 and the three anchors of NPUModelRunner.sample are one hook each: whichever key the list
    names, this side gives way at the call the two repositories share."""
    diag, hook = hooks

    def sampler(*args, **kwargs):
        return "sampled"

    def compute_logits(*args, **kwargs):
        return "logits"

    runner = types.SimpleNamespace(_pd_device_stage=None)
    for key in ("V82", "model_runner-06"):
        _gate(diag, key)
        assert hook.worker.sampling("sampler", sampler, runner) is sampler
    _gate(diag, "model_runner-07")
    assert hook.worker.sampling("rejection", sampler, runner) is sampler
    assert hook.worker.sampling("sampler", sampler, runner) is not sampler
    for key in ("V82", "model_runner-05"):
        _gate(diag, key)
        assert hook.worker.device_stage(runner, "lm_head", compute_logits) is compute_logits


def test_the_sample_call_still_drops_the_execution_context_after_giving_way(hooks):
    """V78: the scope is the node side's from then on, and the attribute the patch owns is still
    cleared, since nothing of the node side can reach it."""
    diag, hook = hooks
    calls: list = []

    class _Worker:
        def sample_tokens(self, grammar_output, *args, **kwargs):
            calls.append(diag.current().get("execution_id"))
            return "sampled"

    wrapper = types.SimpleNamespace(worker=_Worker(), _pd_worker_context={"execution_id": "e1"})

    _gate(diag, "V78")
    assert hook.worker.wrapper_sample(wrapper, None) == "sampled"
    assert wrapper._pd_worker_context is None
    assert calls == [None]

    wrapper._pd_worker_context = {"execution_id": "e1"}
    _gate(diag, None)
    assert hook.worker.wrapper_sample(wrapper, None) == "sampled"
    assert wrapper._pd_worker_context is None
    assert calls == [None, "e1"]


def test_the_lookup_of_the_image_does_not_raise_when_the_step_is_the_node_side_s(hooks):
    """V20 alone: the step is not decorated here, so nothing of this side initializes the external
    lookup counters, and the lookup of V29 still runs in the image. It must measure and return, not
    raise into Scheduler.schedule (C20 stage A, G4, G5)."""
    diag, hook = hooks

    def schedule(sched, *args, **kwargs):
        return "scheduler output"

    schedule.__module__ = "vllm.v1.core.sched.scheduler"
    schedule.__qualname__ = "Scheduler.schedule"

    _gate(diag, "V20")
    assert hook.scheduler.schedule_scope(schedule) is schedule

    sched = types.SimpleNamespace()                      # a scheduler whose step never ran here
    with hook.scheduler.external_lookup(sched):
        pass
    assert sched._pd_external_lookup_calls == 1
    assert sched._pd_external_lookup_ns >= 0

    # With a summary collected the stage is added as usual, and without one nothing is.
    summary = diag.Batch("core_summary")
    with diag.collect(summary):
        with hook.scheduler.external_lookup(sched):
            pass
    assert list(summary.stages) == ["lookup"]
    assert sched._pd_external_lookup_calls == 2


def test_the_external_lookup_counters_are_initialized_with_the_decode_state(hooks):
    """V21 is the state base: the counters are set up when the scheduler is built, not only at the
    start of a step this side decorates."""
    diag, hook = hooks
    sched = types.SimpleNamespace()
    config = types.SimpleNamespace(kv_transfer_config=None)
    hook.scheduler.init_decode(sched, config)
    assert sched._pd_external_lookup_ns == 0
    assert sched._pd_external_lookup_calls == 0
    assert sched._pd_kv_ready_open == []


def test_the_execution_count_does_not_raise_without_a_summary(hooks):
    """after_schedule runs in the image when V20 is the node side's: no summary is collected then
    and the field it would carry is simply not written."""
    diag, hook = hooks

    class _Request:
        pd_execution_id = None
        pd_executions = 0
        pd_decode_steps = 0
        num_computed_tokens = 4
        num_prompt_tokens = 2

    sched = types.SimpleNamespace(requests={"r1": _Request()})
    output = types.SimpleNamespace(pd_execution_id="e1")
    _gate(diag, "V20")
    hook.scheduler.after_schedule(sched, {"r1": 3}, {}, output, [], 3)
    assert sched.requests["r1"].pd_executions == 1


def test_the_candidate_wait_gives_way_as_a_whole_and_the_terminal_record_still_reads_it(hooks):
    """V22 (group:candidate_wait): the candidate branch writes no record, but its wait accounting is
    not idempotent -- every call appends an episode -- so with the group moved out the branch gives
    way as a whole instead of writing the same wait a second time (R4). The terminal record stays
    here and reads the same attributes, whichever side wrote them (C35)."""
    diag, hook = hooks
    _written(diag)

    class _Request:
        def __init__(self):
            self.request_id = "r1"
            self.pd_terminal_emitted = False
            self.pd_queue_start_ns = None
            self.pd_wait_start_ns = None
            self.pd_queue_valid = True
            self.pd_wait_episode = 0
            self.pd_wait_total_ns = None
            self.pd_initial_wait_ns = None
            self.pd_queue_end_ns = None
            self.pd_queue_ranges: list = []

    _gate(diag, None)
    patched = _Request()
    hook.request.queue_transition(patched, "queued")
    assert patched.pd_queue_start_ns is not None
    hook.request.queue_transition(patched, "candidate")
    assert patched.pd_wait_episode == 1
    assert len(patched.pd_queue_ranges) == 1
    assert patched.pd_queue_ranges[0]["transition"] == "candidate"
    assert patched.pd_wait_start_ns is None

    # The group in the list: the queue start of V25 is still taken here, because V25 is a state
    # answer of its own, and the candidate branch leaves everything to the node side.
    for listed in ("V22", "group:candidate_wait"):
        _gate(diag, listed)
        given_way = _Request()
        hook.request.queue_transition(given_way, "queued")
        assert given_way.pd_queue_start_ns is not None
        start = given_way.pd_wait_start_ns
        hook.request.queue_transition(given_way, "candidate")
        assert given_way.pd_queue_ranges == []        # not one episode of this side
        assert given_way.pd_wait_episode == 0
        assert given_way.pd_wait_start_ns == start    # the wait is still open for the node side
        assert given_way.pd_queue_end_ns is None


def _engine_core(diag, engine, fail: BaseException | None = None):
    """The least of an EngineCore that schedule() reads."""

    class _Scheduler:
        _pd_engine_id = "engine-1"
        calls = 0

        def schedule(self, throttle):
            type(self).calls += 1
            if fail is not None:
                raise fail
            return types.SimpleNamespace(
                pd_execution_id=None, num_scheduled_tokens={"r1": 3}, total_num_scheduled_tokens=3
            )

    class _Core:
        scheduler = _Scheduler()
        vllm_config = types.SimpleNamespace(
            parallel_config=types.SimpleNamespace(data_parallel_index=0)
        )

        def _should_throttle_prefills(self):
            return False

    return _Core()


def test_a_silent_step_summary_is_delivered_to_the_engine_core_instead_of_dropped(modules):
    """group:engine_step_frame, A of the C19/C20 revision: the summary of a step whose group records
    on the node side is built here as before and writes nothing here, and its assembled record waits
    on the engine core for the node side's wrapper. Two executions of one batch queue call keep their
    own records and their own execution ids."""
    diag, engine = modules
    written = _written(diag)
    core = _engine_core(diag, engine)

    _gate(diag, "group:engine_step_frame")
    first_output, first = engine.schedule(core)
    second_output, second = engine.schedule(core)
    assert first.silent and second.silent
    assert first_output.pd_execution_id != second_output.pd_execution_id

    first.finish()
    second.finish()
    assert written == []                                  # nothing of this side is written
    queued = engine.record_queue(core)
    assert [event for event, _ in queued] == ["core_summary", "core_summary"]
    assert [values["execution_id"] for _, values in queued] == [
        first_output.pd_execution_id,
        second_output.pd_execution_id,
    ]
    # The whole assembled record, the same mapping _write would have been given.
    assert {"stages", "links", "status", "complete", "dropped_observations"} <= set(queued[0][1])
    assert queued[0][1]["request_ids"] == ["r1"]
    assert queued[0][1]["status"] == "ok"

    # With the group out of the list the record is written here and nothing is queued.
    _gate(diag, None)
    third_output, third = engine.schedule(core)
    third.finish()
    assert written == ["core_summary"]
    assert len(engine.record_queue(core)) == 2


def test_the_delivered_records_are_capped_and_the_overflow_is_counted(modules):
    """The queue is bounded: a step that never reached the wrapper that takes its record would
    otherwise keep it for good. Past the cap the record is dropped and counted, never the cap."""
    diag, engine = modules
    _written(diag)
    core = _engine_core(diag, engine)
    _gate(diag, "group:engine_step_frame")

    for _ in range(engine._RECORD_QUEUE_LIMIT + 3):
        _, summary = engine.schedule(core)
        summary.finish()

    assert len(engine.record_queue(core)) == engine._RECORD_QUEUE_LIMIT
    assert core.__dict__["_pd_record_overflow"] == 3


def test_a_failed_or_cancelled_step_summary_is_delivered_too(modules):
    """The failing paths: the summary a failed schedule finishes, and the ones a shutdown cancels,
    reach the node side's wrapper with their status, so a step that ended badly is still one record
    and not a hole in the series."""
    diag, engine = modules
    _written(diag)
    core = _engine_core(diag, engine, fail=RuntimeError("no slots"))
    _gate(diag, "group:engine_step_frame")

    with pytest.raises(RuntimeError, match="no slots"):
        engine.schedule(core)
    queued = engine.record_queue(core)
    assert len(queued) == 1
    assert queued[0][1]["status"] == "error"
    assert queued[0][1]["error_type"] == "RuntimeError"
    assert queued[0][1]["complete"] is False

    waiting = _engine_core(diag, engine)
    _, summary = engine.schedule(waiting)
    engine.finish_queued_on_shutdown([(None, None, None, summary)])
    cancelled = engine.record_queue(waiting)
    assert len(cancelled) == 1
    assert cancelled[0][1]["status"] == "cancelled"
    assert cancelled[0][1]["completion"] == "shutdown"
