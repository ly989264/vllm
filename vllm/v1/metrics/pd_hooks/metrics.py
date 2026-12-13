# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Panel one's engine step duration: the switch, the Prometheus histogram and its observation.

Called from vllm/v1/metrics/loggers.py (PrometheusStatLogger) and from ``pd_hooks.engine``. Opt-in through the node
file ``pd_metrics.json`` in the folder of ``VLLM_LOGGING_CONFIG_PATH``: ``"step_metrics": true``. Without the file,
or with the switch not true, no histogram is registered and the engine records nothing.

``vllm:pd_engine_step_duration_seconds`` (labels model_name, engine, step_kind): host monotonic time of one engine
step, from just after the scheduler returned the batch to just after its output came back, minus the overlap with
the previous batch on the batch-queue path. step_kind is vLLM's own classification (``compute_iteration_details``):
"context" when the batch has a request in its context phase, a request's first scheduled step included, else
"generation". No device synchronisation.
"""

from __future__ import annotations

import json
import os

NODE_FILE = "pd_metrics.json"
STEP_METRIC = "vllm:pd_engine_step_duration_seconds"
STEP_KINDS = ("context", "generation")
STEP_BUCKETS = [0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75,
                1.0, 1.5, 2.0, 3.0, 5.0, 10.0]

_step_enabled: bool | None = None


def step_enabled() -> bool:
    """The node file's step_metrics switch, read once per process; False when the file is absent or unreadable."""
    global _step_enabled
    if _step_enabled is None:
        enabled = False
        cfg = os.environ.get("VLLM_LOGGING_CONFIG_PATH", "")
        path = os.path.join(os.path.dirname(cfg), NODE_FILE) if cfg else ""
        if path and os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as f:
                    enabled = json.load(f).get("step_metrics") is True
            except (OSError, ValueError, AttributeError):
                enabled = False
        _step_enabled = enabled
    return _step_enabled


def step_kind(scheduler_output) -> str:
    """vLLM's classification of the batch, as compute_iteration_details makes it, stopping at the first context
    request."""
    if scheduler_output.scheduled_new_reqs:
        return "context"
    # Every scheduled cached request is in num_scheduled_tokens, so "a scheduled request in its context phase" is
    # "a cached request with no output token yet". A scan of the list, without the per-request dict that
    # is_context_phase() builds (upstream builds it only for iteration-details logging).
    return "context" if 0 in scheduler_output.scheduled_cached_reqs.num_output_tokens else "generation"


def register_step_histogram(stat_logger, labelnames, per_engine_labelvalues) -> None:
    """PrometheusStatLogger.__init__: the histogram per engine and step kind, through the logger's own histogram
    class (so several API server processes are merged as for vLLM's other histograms). Never raises: on any error
    the histogram is not registered and one WARNING line names the error."""
    stat_logger._pd_step_histogram = None
    try:
        if not step_enabled():
            return
        histogram = stat_logger._histogram_cls(
            name=STEP_METRIC,
            documentation="Host time of one engine step (schedule to output, overlap with the previous batch removed).",
            buckets=STEP_BUCKETS,
            labelnames=list(labelnames) + ["step_kind"],
        )
        stat_logger._pd_step_histogram = {
            idx: {kind: histogram.labels(*values, kind) for kind in STEP_KINDS}
            for idx, values in per_engine_labelvalues.items()
        }
    except Exception as exc:
        stat_logger._pd_step_histogram = None
        _warn("PD_METRICS engine step histogram not registered: %r", exc)


def observe_step(stat_logger, scheduler_stats, engine_idx: int) -> None:
    """PrometheusStatLogger.record: one observation per step that carries a duration. Never raises."""
    try:
        per_engine = getattr(stat_logger, "_pd_step_histogram", None)
        seconds = getattr(scheduler_stats, "pd_step_seconds", None)
        if per_engine is None or seconds is None:
            return
        by_kind = per_engine.get(engine_idx)
        kind = getattr(scheduler_stats, "pd_step_kind", None)
        if by_kind is not None and kind in by_kind:
            by_kind[kind].observe(seconds)
    except Exception:
        pass


def _warn(text: str, *args) -> None:
    try:
        import logging

        logging.getLogger("vllm.pd_metrics").warning(text, *args)
    except Exception:
        pass
