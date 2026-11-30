# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tokenizer boundaries and render/tokenize records.

Called from vllm/renderers/base.py and vllm/renderers/online_renderer.py.
"""

from __future__ import annotations

import time
from typing import Any

from vllm.v1.metrics import pd_diagnostics as diag


def tokenizer_boundary() -> dict[str, Any]:
    """Boundary right after the tokenizer returns.

    Captured in the tokenizer's executing thread, before token construction and
    before an async executor delivers its result to the event loop.
    """
    tokenizer_end = time.monotonic_ns()
    return {
        **diag.clock_domain(),
        "boundary_id": diag.new_id("tokenizer_end"),
        "end_ns": tokenizer_end,
        "status": "ok",
        "source": "tokenizer_return",
    }


def tokenize_skipped(prompt):
    """Pretokenized or embeds input: a skipped tokenize record and an input boundary.

    Returns a copy of the prompt so a caller's reusable token input is not mutated.
    """
    diag.emit(
        "tokenize",
        status="skipped",
        reason="pretokenized_or_embeds",
        duration_ns=None,
    )
    prompt = dict(prompt)
    prompt["pd_tokenization"] = {
        **diag.clock_domain(),
        "boundary_id": diag.new_id("input_ready"),
        "end_ns": time.monotonic_ns(),
        "status": "skipped",
        "reason": "pretokenized_or_embeds",
        "source": "tokenizer_skipped",
    }
    return prompt


def tokenization_boundary(prompt) -> dict[str, Any]:
    """The boundary an engine input carries (BaseRenderer._pd_tokenization_boundary)."""
    if "encoder_prompt" in prompt:
        parts = [prompt["encoder_prompt"], prompt["decoder_prompt"]]
        boundaries = [
            part.get("pd_tokenization") for part in parts if part is not None
        ]
        measured = [b for b in boundaries if b and b.get("status") == "ok"]
        if measured:
            return max(measured, key=lambda b: b["end_ns"])
    else:
        boundary = prompt.get("pd_tokenization")
        if boundary is not None:
            return boundary
    return {
        **diag.clock_domain(),
        "boundary_id": diag.new_id("input_ready"),
        "end_ns": time.monotonic_ns(),
        "status": "missing",
        "reason": "no_separate_tokenizer_boundary",
        "source": "rendered_prompt_ready",
    }


def reused_prompt_skipped(reuse_ids) -> None:
    """Decode-side token reuse: render and tokenize are both skipped."""
    diag.emit(
        "render",
        status="skipped",
        reason="reused_prompt_token_ids",
        duration_ns=None,
    )
    diag.emit(
        "tokenize",
        status="skipped",
        reason="reused_prompt_token_ids",
        duration_ns=None,
        num_output_tokens=len(reuse_ids),
    )


def harmony_fused_tokenize() -> None:
    """Harmony renders and tokenizes in one call: the tokenize record is fused."""
    diag.emit(
        "tokenize",
        status="fused",
        reason="harmony_render_for_completion",
        duration_ns=None,
    )


def harmony_fused_boundary(engine_input, timing: dict[str, Any]) -> None:
    """The boundary of a Harmony engine input is the end of the fused render."""
    engine_input["pd_tokenization"] = {
        **diag.clock_domain(),
        "boundary_id": diag.new_id("fused_render_end"),
        "end_ns": timing["end_ns"],
        "status": "fused",
        "reason": "harmony_render_for_completion",
        "source": "fused_render_return",
    }
