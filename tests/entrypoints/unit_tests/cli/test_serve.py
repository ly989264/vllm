# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the `vllm serve` CLI subcommand."""

import argparse
import os
import subprocess
import sys
from contextlib import contextmanager
from importlib.metadata import EntryPoint
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from vllm.config import ParallelConfig, VllmConfig
from vllm.entrypoints.cli import serve as serve_cli
from vllm.entrypoints.cli.serve import (
    _supports_direct_launch,
    run_headless,
    run_multi_api_server,
)
from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.plugins import STAT_LOGGER_PLUGINS_GROUP
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.v1.executor import UniProcExecutor


class _StopAfterEngineConfig(Exception):
    pass


def test_headless_imports_reasoning_parser_plugin_before_engine_config():
    plugin_path = "/tmp/custom_reasoning_parser.py"
    args = argparse.Namespace(
        api_server_count=0,
        reasoning_parser_plugin=plugin_path,
        data_parallel_hybrid_lb=False,
    )
    engine_args = MagicMock()

    with (
        patch(
            "vllm.entrypoints.cli.serve.vllm.AsyncEngineArgs.from_cli_args",
            return_value=engine_args,
        ),
        patch(
            "vllm.reasoning.ReasoningParserManager.import_reasoning_parser"
        ) as import_plugin,
    ):

        def create_engine_config(**kwargs):
            import_plugin.assert_called_once_with(plugin_path)
            raise _StopAfterEngineConfig

        engine_args.create_engine_config.side_effect = create_engine_config

        with pytest.raises(_StopAfterEngineConfig):
            run_headless(args)


def test_headless_rejects_hybrid_lb_before_building_engine_config():
    args = argparse.Namespace(
        api_server_count=0,
        reasoning_parser_plugin=None,
        data_parallel_hybrid_lb=True,
    )

    with (
        patch(
            "vllm.entrypoints.cli.serve.vllm.AsyncEngineArgs.from_cli_args"
        ) as from_cli_args,
        pytest.raises(ValueError, match="hybrid_lb is not applicable"),
    ):
        run_headless(args)

    from_cli_args.assert_not_called()


@pytest.fixture
def serve_parser():
    return make_arg_parser(FlexibleArgumentParser())


@pytest.fixture
def local_model(tmp_path):
    from transformers import GPT2Config

    GPT2Config(
        n_layer=1,
        n_head=1,
        n_embd=8,
        vocab_size=16,
        bos_token_id=1,
        eos_token_id=2,
    ).save_pretrained(tmp_path)
    return tmp_path


@pytest.mark.parametrize(
    ("argv", "layout"),
    [
        ([], {"nnodes": 2, "tensor_parallel_size": 2}),
        ([], {"data_parallel_size": 2, "data_parallel_size_local": 1}),
        (["--data-parallel-external-lb"], {}),
        (["--data-parallel-hybrid-lb"], {}),
        (["--data-parallel-start-rank", "0"], {}),
        (["--data-parallel-multi-port-external-lb"], {}),
        (["--headless-client-handshake-address", "ipc:///tmp/client"], {}),
        ([], {"distributed_executor_backend": UniProcExecutor}),
        ([], {"numa_bind": True}),
    ],
    ids=[
        "multinode",
        "dp",
        "external",
        "hybrid",
        "explicit-rank-zero",
        "multi-port",
        "client-handshake",
        "custom",
        "numa",
    ],
)
def test_direct_engine_rejects_unsupported_launch(
    serve_parser, monkeypatch, argv, layout: dict[str, Any]
):
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "1")
    layout.setdefault("distributed_executor_backend", "mp")
    config = VllmConfig(parallel_config=ParallelConfig(**layout))
    assert not _supports_direct_launch(serve_parser.parse_args(argv), config)


def test_direct_engine_requires_rust_frontend(serve_parser, monkeypatch):
    monkeypatch.delenv("VLLM_USE_RUST_FRONTEND", raising=False)
    config = VllmConfig(
        parallel_config=ParallelConfig(distributed_executor_backend="mp")
    )
    assert not _supports_direct_launch(serve_parser.parse_args([]), config)


def test_headless_runs_eligible_engine_in_process(monkeypatch, local_model):
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "1")
    # The invalid handshake fails before EngineCore constructs an executor. On
    # the managed path the parent returns instead of seeing this child error.
    script = f"""
import zmq
from vllm.entrypoints.cli import serve
from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.entrypoints.launchers.frontend_selection import select_frontend
from vllm.utils.argparse_utils import FlexibleArgumentParser

args = make_arg_parser(FlexibleArgumentParser()).parse_args(
    ["--model", {str(local_model)!r}, "--skip-tokenizer-init"]
)
args.api_server_count = 0
select_frontend(args, headless=True)
serve.get_tcp_uri = lambda *args: "invalid://endpoint"
try:
    serve.run_headless(args)
except zmq.ZMQError as error:
    assert error.errno == zmq.EPROTONOSUPPORT, error
else:
    raise AssertionError("EngineCore did not attempt the handshake in-process")
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("argv", "frontend_env"),
    [
        ([], None),
        ([], "0"),
        ([], "auto"),
        (["--shutdown-timeout", "1"], "1"),
        (["--data-parallel-size", "2", "--data-parallel-size-local", "1"], "1"),
    ],
    ids=[
        "default-headless",
        "python-headless",
        "auto-headless",
        "graceful-shutdown",
        "ineligible-engine",
    ],
)
def test_headless_uses_manager_without_direct_launch(
    monkeypatch, local_model, argv, frontend_env
):
    if frontend_env is None:
        monkeypatch.delenv("VLLM_USE_RUST_FRONTEND", raising=False)
    else:
        monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", frontend_env)
    model_args = [*argv, "--model", str(local_model), "--skip-tokenizer-init"]

    script = f"""
from vllm.entrypoints.cli import serve
from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.entrypoints.launchers.frontend_selection import select_frontend
from vllm.utils.argparse_utils import FlexibleArgumentParser

class ManagedLaunch(Exception):
    pass

def select_manager(**kwargs):
    raise ManagedLaunch

args = make_arg_parser(FlexibleArgumentParser()).parse_args({model_args!r})
args.api_server_count = 0
select_frontend(args, headless=True)
serve.get_tcp_uri = lambda *args: "invalid://endpoint"
serve.CoreEngineProcManager = select_manager
try:
    serve.run_headless(args)
except ManagedLaunch:
    pass
else:
    raise AssertionError("run_headless did not select CoreEngineProcManager")
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stderr


class _CapturedCollectStats(Exception):
    def __init__(self, collect_stats: bool):
        self.collect_stats = collect_stats


def _stat_logger_ep(name: str = "custom_logger") -> EntryPoint:
    return EntryPoint(
        name=name,
        value="custom_pkg:CustomStatLogger",
        group=STAT_LOGGER_PLUGINS_GROUP,
    )


@pytest.mark.parametrize(
    ("plugins", "allowed", "rust_env", "expected"),
    [
        ([_stat_logger_ep()], None, "0", True),
        ([_stat_logger_ep()], "custom_logger", "0", True),
        ([_stat_logger_ep()], "other", "0", False),
        ([_stat_logger_ep()], "", "0", False),
        # The Rust frontend does not load Python stat-logger plugins.
        ([_stat_logger_ep()], None, "1", False),
        ([], None, "0", False),
    ],
    ids=[
        "plugin-default-allow",
        "plugin-allowlisted",
        "plugin-filtered-out",
        "plugins-disabled",
        "rust-frontend",
        "no-plugin",
    ],
)
def test_headless_collects_stats_for_stat_logger_plugin(
    serve_parser,
    local_model,
    monkeypatch,
    plugins: list[EntryPoint],
    allowed: str | None,
    rust_env: str,
    expected: bool,
):
    """With --disable-log-stats, headless EngineCore must still collect stats
    when a Python stat-logger plugin will load, matching AsyncLLM.__init__."""
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", rust_env)
    if allowed is None:
        monkeypatch.delenv("VLLM_PLUGINS", raising=False)
    else:
        monkeypatch.setenv("VLLM_PLUGINS", allowed)
    monkeypatch.setattr(
        "importlib.metadata.entry_points",
        lambda *, group: plugins if group == STAT_LOGGER_PLUGINS_GROUP else [],
    )
    monkeypatch.setattr(serve_cli, "_supports_direct_launch", lambda *_: False)
    # run_headless installs SIGTERM/SIGINT handlers; keep pytest's intact.
    monkeypatch.setattr(serve_cli.signal, "signal", lambda *_: None)

    def capture_manager(**kwargs):
        raise _CapturedCollectStats(kwargs["collect_stats"])

    monkeypatch.setattr(serve_cli, "CoreEngineProcManager", capture_manager)

    args = serve_parser.parse_args(
        [
            "--model",
            str(local_model),
            "--skip-tokenizer-init",
            "--headless",
            "--disable-log-stats",
        ]
    )
    args.api_server_count = 0

    with pytest.raises(_CapturedCollectStats) as exc_info:
        run_headless(args)
    assert exc_info.value.collect_stats is expected


@pytest.mark.parametrize(
    ("plugins", "allowed", "expected"),
    [
        ([_stat_logger_ep()], None, True),
        ([_stat_logger_ep()], "custom_logger", True),
        ([_stat_logger_ep()], "", False),
        ([], None, False),
    ],
    ids=[
        "plugin-default-allow",
        "plugin-allowlisted",
        "plugins-disabled",
        "no-plugin",
    ],
)
def test_multi_api_server_collects_stats_for_stat_logger_plugin(
    serve_parser,
    local_model,
    monkeypatch,
    plugins: list[EntryPoint],
    allowed: str | None,
    expected: bool,
):
    """With --api-server-count > 1 and --disable-log-stats, the launcher starts
    EngineCore before any AsyncLLM runs; it must still enable collect_stats
    when a stat-logger plugin is configured."""
    # Keep the launcher from creating the Prometheus multiproc dir and from
    # overriding the process's SIGTERM/SIGINT handlers.
    monkeypatch.setattr(serve_cli, "setup_multiprocess_prometheus", lambda: None)
    monkeypatch.setattr(serve_cli.signal, "signal", lambda *_: None)
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "0")
    if allowed is None:
        monkeypatch.delenv("VLLM_PLUGINS", raising=False)
    else:
        monkeypatch.setenv("VLLM_PLUGINS", allowed)
    monkeypatch.setattr(
        "importlib.metadata.entry_points",
        lambda *, group: plugins if group == STAT_LOGGER_PLUGINS_GROUP else [],
    )
    sockets: list[Any] = []
    orig_setup_server = serve_cli.setup_server

    def capture_setup_server(*a, **kw):
        addr, sock = orig_setup_server(*a, **kw)
        sockets.append(sock)
        return addr, sock

    @contextmanager
    def capture_launch(_cfg, _exec_cls, collect_stats, _addrs):
        raise _CapturedCollectStats(collect_stats)
        yield  # pragma: no cover

    # The launcher imports bind_engine_zmq_listeners inside the function, so
    # patch the source module and close every listener it created.
    from vllm.v1.engine import utils as v1_engine_utils

    bound_listeners: list[Any] = []
    orig_bind_listeners = v1_engine_utils.bind_engine_zmq_listeners

    def capture_bind_listeners(cfg, count):
        listeners = orig_bind_listeners(cfg, count)
        bound_listeners.append(listeners)
        return listeners

    monkeypatch.setattr(
        v1_engine_utils, "bind_engine_zmq_listeners", capture_bind_listeners
    )
    monkeypatch.setattr(serve_cli, "setup_server", capture_setup_server)
    monkeypatch.setattr(serve_cli, "launch_core_engines", capture_launch)

    args = serve_parser.parse_args(
        [
            "--model",
            str(local_model),
            "--skip-tokenizer-init",
            "--api-server-count",
            "2",
            "--port",
            "0",
            "--disable-log-stats",
        ]
    )

    try:
        with pytest.raises(_CapturedCollectStats) as exc_info:
            run_multi_api_server(args)
    finally:
        for listeners in bound_listeners:
            for listener in (*listeners.inputs, *listeners.outputs):
                listener.cleanup()
        for sock in sockets:
            sock.close()
    assert "PROMETHEUS_MULTIPROC_DIR" not in os.environ
    assert exc_info.value.collect_stats is expected
