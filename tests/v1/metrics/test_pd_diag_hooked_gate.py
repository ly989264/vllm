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
