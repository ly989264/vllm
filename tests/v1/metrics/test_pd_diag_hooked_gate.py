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
