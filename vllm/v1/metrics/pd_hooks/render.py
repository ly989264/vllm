# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tokenizer boundaries and render/tokenize records.

Called from vllm/renderers/base.py and vllm/renderers/online_renderer.py.
"""

from __future__ import annotations

import contextvars
import inspect
import time
from functools import wraps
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
    """The boundary an engine input carries (BaseRenderer._pd_tokenization_boundary).

    V09 writes no record: the boundary is the state base the engine input carries from here to the
    send stage of the frontend (V40), so it is not gated (C35, STAGE_B_GATING). A node wrapper of
    process_for_engine(_async) reads the boundary built here instead of building its own.
    """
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
    if diag.point_hooked("V12"):
        return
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


def with_tokenizer_boundary(build_tokens_prompt):
    """Decorator of BaseRenderer._build_tokens_prompt (its only caller is
    BaseRenderer._tokenize_prompt).

    The boundary is taken when the tokenizer has returned, before the token prompt is
    built, and the built prompt carries it.
    """

    if diag.hooked_decoration(build_tokens_prompt):
        return build_tokens_prompt

    @wraps(build_tokens_prompt)
    def call(*args, **kwargs):
        boundary = tokenizer_boundary()
        result = build_tokens_prompt(*args, **kwargs)
        result["pd_tokenization"] = boundary
        return result

    return call


def tokenize(source: str, tokenize_prompt):
    """One synchronous tokenizer call measured as a tokenize record."""

    if diag.point_hooked("V08"):
        return tokenize_prompt

    def call(*args, **kwargs):
        with diag.span("tokenize", source=source) as timing:
            prompt = tokenize_prompt(*args, **kwargs)
            timing["num_output_tokens"] = len(prompt["prompt_token_ids"])
        return prompt

    return call


def tokenize_async(source: str, tokenize_prompt_async):
    """One awaited tokenizer call measured as a tokenize record."""

    if diag.point_hooked("V08"):
        return tokenize_prompt_async

    async def call(*args, **kwargs):
        with diag.span("tokenize", source=source) as timing:
            prompt = await tokenize_prompt_async(*args, **kwargs)
            timing["num_output_tokens"] = len(prompt["prompt_token_ids"])
        return prompt

    return call


def render_scope(source: str):
    """BaseRenderer.render_prompts(_async): one render record for all prompts."""

    def decorate(render_prompts):
        if diag.hooked_decoration(render_prompts):
            return render_prompts
        if inspect.iscoroutinefunction(render_prompts):

            @wraps(render_prompts)
            async def async_wrapper(self, prompts, *args, **kwargs):
                with diag.span("render", source=source, num_inputs=len(prompts)):
                    return await render_prompts(self, prompts, *args, **kwargs)

            return async_wrapper

        @wraps(render_prompts)
        def wrapper(self, prompts, *args, **kwargs):
            with diag.span("render", source=source, num_inputs=len(prompts)):
                return render_prompts(self, prompts, *args, **kwargs)

        return wrapper

    return decorate


def render_all(source: str, num_inputs: int):
    """``render_all(source, n)(render(c) for c in conversations)``: one render record
    for all conversations (render_messages may be overridden per model)."""

    def call(rendered):
        with diag.span("render", source=source, num_inputs=num_inputs):
            return list(rendered)

    return call


async def render_all_async(source: str, num_inputs: int, gathered):
    """One render record for all conversations rendered by one asyncio.gather."""
    with diag.span("render", source=source, num_inputs=num_inputs):
        return await gathered


_HARMONY_RENDER: contextvars.ContextVar[dict[str, Any] | None] = (
    contextvars.ContextVar("pd_harmony_render", default=None)
)

#: C34 group 7: V13 writes _HARMONY_RENDER and V14 reads it, so the two move together.
GROUP_HARMONY_RENDER = "group:harmony_render"


def harmony_render(render_for_completion, messages):
    """Harmony renders and tokenizes in one call: a render record that includes
    tokenization and a fused tokenize record. The timing is kept for the boundary."""
    if diag.point_hooked("V13", group=GROUP_HARMONY_RENDER):
        # The node side records this point and keeps the timing of the group's two halves
        # together; here only the render itself runs.
        return render_for_completion(messages)
    with diag.span(
        "render",
        source="harmony_render_for_completion",
        includes_tokenization=True,
    ) as timing:
        prompt_token_ids = render_for_completion(messages)
        timing["num_output_tokens"] = len(prompt_token_ids)
    harmony_fused_tokenize()
    _HARMONY_RENDER.set(timing)
    return prompt_token_ids


def harmony_rendered_boundary(engine_input) -> None:
    """The boundary of the engine input built from the last harmony_render."""
    if diag.point_hooked("V14", group=GROUP_HARMONY_RENDER):
        return
    timing = _HARMONY_RENDER.get()
    _HARMONY_RENDER.set(None)
    if timing is None:
        # The producer of the group (V13) did not run: without a timing the boundary cannot be
        # built, and reading it would raise. The skip is recorded instead (C34 group 7).
        diag.note_selfcheck("V14", "no harmony render timing")
        return
    harmony_fused_boundary(engine_input, timing)


def tokenize_skipped_if_pretokenized(prompt):
    """BaseRenderer._tokenize_singleton_prompt(_async), before the tokenizer branch: a
    pretokenized or embeds input gets the skipped tokenize record (tokenize_skipped)."""
    if diag.point_hooked("V07"):
        # The node side records this point and puts the skipped boundary into the prompt it
        # returns, so the engine input of V09 carries the same boundary as it does here.
        return prompt
    if "prompt_token_ids" in prompt or "prompt_embeds" in prompt:
        return tokenize_skipped(prompt)
    return prompt
