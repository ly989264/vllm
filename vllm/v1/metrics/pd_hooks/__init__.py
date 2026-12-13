# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PD diagnostics hooks: the logic behind the one-line calls in vLLM files.

Each vLLM file imports only this package (``from vllm.v1.metrics import pd_hooks``)
and calls ``pd_hooks.<module>.<function>``. Each module serves the vLLM files named
in its docstring. Records are written only through ``vllm.v1.metrics.pd_diagnostics``
(``pd_hooks.diag``).
"""

from vllm.v1.metrics import pd_diagnostics as diag


def within(context, function):
    """Call ``function`` inside the context manager ``context``.

    ``pd_hooks.within(cm, f)(args)`` measures one call without moving the call
    into a ``with`` block (the upstream line keeps its indentation).
    """

    def call(*args, **kwargs):
        with context:
            return function(*args, **kwargs)

    return call


from vllm.v1.metrics.pd_hooks import (  # noqa: E402
    engine,
    frontend,
    metrics,
    output,
    render,
    request,
    scheduler,
    worker,
)

__all__ = [
    "diag",
    "engine",
    "frontend",
    "metrics",
    "output",
    "render",
    "request",
    "scheduler",
    "within",
    "worker",
]
