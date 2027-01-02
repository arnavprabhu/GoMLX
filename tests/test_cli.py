# SPDX-License-Identifier: Apache-2.0
"""
CLI tests for oMLX.

Tests CLI argument parsing, command setup, and help text.
Note: Configuration validation tests are in test_config.py.
"""

import argparse
import json
import os
import socket
import ssl
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import uvicorn

from omlx import cli
from omlx._version import __version__
from omlx.cli import (
    _bind_socket,
    _is_local_address,
    _migrate_saved_network_auth,
    serve_command,
)
from omlx.settings import GlobalSettings
from omlx.utils import install
from tests.test_settings import _write_tls_pair


class TestCLIModule:
    """Tests for CLI module existence and basic functionality."""

    def test_cli_module_importable(self):
        """Test that CLI module can be imported."""
        from omlx import cli

        assert hasattr(cli, "main")

    def test_cli_has_serve_command(self):
        """Test that CLI has serve command setup."""
        from omlx import cli

        # The module should have the main entry point
        assert callable(cli.main)

    @pytest.mark.parametrize(
        ("name", "value"),
        [
            ("AGX_RELAX_CDM_CTXSTORE_TIMEOUT", "1"),
            ("MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS", "1000"),
        ],
    )
    def test_package_import_sets_metal_env_defaults(self, name, value):
        code = f"import os, omlx; print(os.environ.get({name!r}))"
        env = {k: v for k, v in os.environ.items() if k != name}
        default = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        explicit = subprocess.run(
            [sys.executable, "-c", code],
            env={**env, name: "0"},
            capture_output=True,
            text=True,
            timeout=30,
        )
        expected = value if sys.platform == "darwin" else "None"
        assert default.stdout.strip() == expected
        assert explicit.stdout.strip() == "0"


class TestCLIHelp:
    """Tests for CLI help functionality."""

    def test_main_help(self):
        """Test main CLI help output."""
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        # Should succeed with help
        assert result.returncode == 0
        # Should show available commands
        assert "serve" in result.stdout.lower()

    def test_main_version(self):
        """Test main CLI version output."""
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "--version"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode == 0
        assert result.stdout.strip() == __version__
        assert result.stderr == ""

    def test_serve_help(self):
        """Test serve command help output."""
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "serve", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        # Should succeed with help
        assert result.returncode == 0
        # Should show serve options
        stdout_lower = result.stdout.lower()
        assert "host" in stdout_lower
        assert "port" in stdout_lower
        assert "model-dir" in stdout_lower

    def test_lifecycle_commands_in_main_help(self):
        """Test start/stop/restart lifecycle commands are exposed."""
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode == 0
        stdout_lower = result.stdout.lower()
        assert "start" in stdout_lower
        assert "stop" in stdout_lower
        assert "restart" in stdout_lower


class TestLifecycleCommand:
    """Tests for managed background server lifecycle commands."""

    @staticmethod
    def _args(command, **overrides):
        values = {"command": command, "timeout": 1.0, "no_wait": False}
        values.update(overrides)
        return SimpleNamespace(**values)

    @pytest.fixture(autouse=True)
    def lifecycle_settings(self, tmp_path, monkeypatch):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        settings = tmp_path / "settings.json"
        settings.write_text(json.dumps({"server": {"port": port}}))
        monkeypatch.setenv("OMLX_BASE_PATH", str(tmp_path))
        monkeypatch.delenv("OMLX_PORT", raising=False)
        monkeypatch.delenv("OMLX_HOST", raising=False)
        return tmp_path

    @pytest.fixture
    def omlx_health_port(self, lifecycle_settings):
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                body = json.dumps({"status": "healthy", "pid": 4242}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        port = server.server_port
        (lifecycle_settings / "settings.json").write_text(
            json.dumps({"server": {"port": port}})
        )
        yield port
        server.shutdown()
        server.server_close()

    @pytest.mark.parametrize(
        "control",
        [{"ok": True, "state": "stopped"}, OSError(), json.JSONDecodeError("", "", 0)],
    )
    def test_app_bundle_stop_fails_while_omlx_still_answers(
        self, monkeypatch, capsys, omlx_health_port, control
    ):
        monkeypatch.setattr(install, "is_app_bundle", lambda: True)
        monkeypatch.setattr(install, "is_homebrew", lambda: False)
        monkeypatch.setattr(cli, "_send_app_control", MagicMock(side_effect=[control]))

        assert cli.lifecycle_command(self._args("stop", timeout=0.2)) == 1
        out = capsys.readouterr().out
        assert f"still running on port {omlx_health_port} (PID 4242)" in out

    @pytest.fixture
    def sock_path(self):
        with tempfile.TemporaryDirectory(prefix="omlx-", dir="/tmp") as tmpdir:
            yield Path(tmpdir) / "c.sock"

    @staticmethod
    def _start_unix_control_server(sock_path, responder):
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(str(sock_path))
        server.listen(8)
        server.settimeout(0.05)
        stop_event = threading.Event()
        received = []

        def serve():
            try:
                while not stop_event.is_set():
                    try:
                        conn, _ = server.accept()
                    except TimeoutError:
                        continue
                    except OSError:
                        break
                    with conn:
                        conn.settimeout(2.0)
                        buf = b""
                        while b"\n" not in buf:
                            chunk = conn.recv(4096)
                            if not chunk:
                                break
                            buf += chunk
                        if not buf:
                            continue
                        req = json.loads(buf.split(b"\n", 1)[0].decode("utf-8"))
                        cmd = req["command"]
                        received.append(cmd)
                        reply = responder(cmd, len(received))
                        if reply is None:
                            continue
                        try:
                            conn.sendall(json.dumps(reply).encode("utf-8") + b"\n")
                        except OSError:
                            continue
            finally:
                server.close()

        thread = threading.Thread(target=serve, daemon=True)
        thread.start()

        def close():
            stop_event.set()
            thread.join(timeout=2.0)

        return received, close

    @staticmethod
    def _patch_app_bundle(monkeypatch, sock_path):
        import omlx.utils.install as install
        from omlx import cli

        monkeypatch.setattr(install, "is_app_bundle", lambda: True)
        monkeypatch.setattr(install, "is_homebrew", lambda: False)
        monkeypatch.setattr(cli, "_app_control_socket_path", lambda: sock_path)
        open_app = MagicMock()
        monkeypatch.setattr(cli, "_open_macos_app", open_app)
        return cli, open_app

    def test_app_bundle_stop_without_running_app_is_success(
        self, monkeypatch, capsys, sock_path
    ):
        """`omlx stop` must not launch the macOS app just to stop it."""
        cli, open_app = self._patch_app_bundle(monkeypatch, sock_path)

        assert cli.lifecycle_command(self._args("stop")) == 0
        assert capsys.readouterr().out.strip() == "GoMLX stopped"
        open_app.assert_not_called()

    def test_app_bundle_stop_waits_for_slow_shutdown_reply(
        self, monkeypatch, capsys, sock_path
    ):
        """`omlx stop` waits past the 2s connect timeout when --timeout allows."""

        release = threading.Event()

        def responder(cmd, _count):
            assert cmd == "stop"
            release.wait(0.2)
            return {"ok": True, "status": "stopped", "state": "stopped"}

        received, close = self._start_unix_control_server(sock_path, responder)
        try:
            cli, open_app = self._patch_app_bundle(monkeypatch, sock_path)
            monkeypatch.setattr(cli, "_APP_CONTROL_CONNECT_TIMEOUT", 0.02)
            assert cli.lifecycle_command(self._args("stop", timeout=5.0)) == 0
            assert capsys.readouterr().out.strip() == "GoMLX stopped"
            assert received == ["stop"]
            open_app.assert_not_called()
        finally:
            close()

    def test_app_bundle_stop_timeout_returns_error(
        self, monkeypatch, capsys, sock_path
    ):
        """`omlx stop` returns exit code 1 when the control socket times out."""

        release = threading.Event()

        def responder(_cmd, _count):
            release.wait()
            return {"ok": True, "status": "stopped", "state": "stopped"}

        _, close = self._start_unix_control_server(sock_path, responder)
        try:
            cli, _ = self._patch_app_bundle(monkeypatch, sock_path)
            assert cli.lifecycle_command(self._args("stop", timeout=0.3)) == 1
            out = capsys.readouterr().out
            assert "Failed to control GoMLX app" in out
            assert "GoMLX stopped" not in out
        finally:
            release.set()
            close()

    def test_app_bundle_stop_post_connect_error_returns_error(
        self, monkeypatch, capsys
    ):
        """Post-connect OSError on `omlx stop` must fail instead of exiting 0."""
        import omlx.utils.install as install
        from omlx import cli

        monkeypatch.setattr(install, "is_app_bundle", lambda: True)
        monkeypatch.setattr(install, "is_homebrew", lambda: False)
        monkeypatch.setattr(
            cli,
            "_send_app_control",
            MagicMock(side_effect=ConnectionResetError("peer reset")),
        )

        assert cli.lifecycle_command(self._args("stop")) == 1
        assert "Failed to control GoMLX app" in capsys.readouterr().out

    def test_app_bundle_restart_slow_handler_sends_single_request(
        self, monkeypatch, capsys, sock_path
    ):
        """`omlx restart` sends one restart request even when shutdown takes >2s."""

        release = threading.Event()

        def responder(cmd, _count):
            if cmd == "restart":
                release.wait(0.2)
                return {
                    "ok": True,
                    "status": "starting",
                    "state": "starting",
                    "port": 8000,
                }
            return {"ok": True, "status": "ok", "state": "running", "port": 8000}

        received, close = self._start_unix_control_server(sock_path, responder)
        try:
            cli, _ = self._patch_app_bundle(monkeypatch, sock_path)
            monkeypatch.setattr(cli, "_APP_CONTROL_CONNECT_TIMEOUT", 0.02)
            assert cli.lifecycle_command(self._args("restart", timeout=6.0)) == 0
            assert received.count("restart") == 1
            assert "restarted on port 8000" in capsys.readouterr().out
        finally:
            close()

    def test_app_bundle_start_does_not_retry_after_read_timeout(
        self, monkeypatch, capsys, sock_path
    ):
        """`_send_app_control_with_launch` must not retry after writing a command."""

        release = threading.Event()

        def responder(_cmd, _count):
            release.wait()
            return {"ok": True, "status": "starting", "state": "starting", "port": 8000}

        received, close = self._start_unix_control_server(sock_path, responder)
        try:
            cli, _ = self._patch_app_bundle(monkeypatch, sock_path)
            assert cli.lifecycle_command(self._args("restart", timeout=0.3)) == 1
            assert received == ["restart"]
            assert "Failed to control GoMLX app" in capsys.readouterr().out
        finally:
            release.set()
            close()

    def test_app_bundle_start_exits_quickly_on_failed_state_with_message(
        self, monkeypatch, capsys, sock_path
    ):
        """`omlx start` exits 1 within 1s and prints the server failure reason."""

        def responder(cmd, _count):
            if cmd == "start":
                return {
                    "ok": True,
                    "status": "starting",
                    "state": "starting",
                    "port": 8000,
                }
            return {
                "ok": True,
                "status": "ok",
                "state": "failed",
                "port": 8000,
                "message": "Port 8000 in use",
            }

        _, close = self._start_unix_control_server(sock_path, responder)
        try:
            cli, _ = self._patch_app_bundle(monkeypatch, sock_path)
            started = time.monotonic()
            rc = cli.lifecycle_command(self._args("start", timeout=10.0))
            elapsed = time.monotonic() - started
            assert rc == 1
            assert elapsed < 1.0
            assert "Port 8000 in use" in capsys.readouterr().out
        finally:
            close()

    def test_app_bundle_start_rejects_unresponsive_as_healthy(
        self, monkeypatch, capsys, sock_path
    ):
        """`omlx start` treats `unresponsive` as unhealthy and exits 1 at timeout."""

        def responder(cmd, _count):
            if cmd == "start":
                return {
                    "ok": True,
                    "status": "starting",
                    "state": "starting",
                    "port": 8000,
                }
            return {
                "ok": True,
                "status": "ok",
                "state": "unresponsive",
                "port": 8000,
            }

        _, close = self._start_unix_control_server(sock_path, responder)
        try:
            cli, _ = self._patch_app_bundle(monkeypatch, sock_path)
            assert cli.lifecycle_command(self._args("start", timeout=0.6)) == 1
            assert "unresponsive" in capsys.readouterr().out
        finally:
            close()

    def test_app_bundle_start_sends_command_and_waits(self, monkeypatch):
        """`omlx start` asks the app to start and waits for a running state."""
        from omlx import cli
        import omlx.utils.install as install

        monkeypatch.setattr(install, "is_app_bundle", lambda: True)
        monkeypatch.setattr(install, "is_homebrew", lambda: False)
        send = MagicMock(return_value={"ok": True, "state": "starting", "port": 8000})
        wait = MagicMock(return_value={"ok": True, "state": "running", "port": 8000})
        monkeypatch.setattr(cli, "_send_app_control_with_launch", send)
        monkeypatch.setattr(cli, "_wait_app_control_state", wait)

        assert cli.lifecycle_command(self._args("start")) == 0
        send.assert_called_once()
        assert send.call_args.args == ("start",)
        assert send.call_args.kwargs["timeout"] == 1.0
        assert "deadline" in send.call_args.kwargs
        wait.assert_called_once()
        assert wait.call_args.args == ({"running"}, 1.0)
        assert wait.call_args.kwargs["deadline"] == send.call_args.kwargs["deadline"]

    def test_homebrew_start_delegates_to_brew_services(self, monkeypatch):
        """Homebrew installs use the Homebrew service supervisor."""
        from omlx import cli
        import omlx.utils.install as install

        monkeypatch.setattr(install, "is_app_bundle", lambda: False)
        monkeypatch.setattr(install, "is_homebrew", lambda: True)
        run_brew = MagicMock(return_value=0)
        monkeypatch.setattr(cli, "_run_brew_services", run_brew)

        assert cli.lifecycle_command(self._args("start")) == 0
        run_brew.assert_called_once_with("start")


class TestCLIEntryPoint:
    """Tests for CLI entry point functionality."""

    def test_module_runnable(self):
        """Test that CLI module is runnable."""
        # Should not crash when running with --help
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode == 0

    def test_invalid_command_error(self):
        """Test error handling for invalid command."""
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "invalid_command"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        # Should fail with non-zero exit code
        assert result.returncode != 0

    def test_no_command_shows_help(self):
        """Test that no command shows help."""
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        # Should exit with non-zero (no command provided)
        assert result.returncode != 0


class TestServeCommandOptions:
    """Tests for serve command options via help output."""

    def test_serve_has_model_dir_option(self):
        """Test that serve command has --model-dir option."""
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "serve", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert "--model-dir" in result.stdout

    def test_serve_has_no_max_memory_options(self):
        """The --max-model-memory and --max-process-memory CLI flags are removed."""
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "serve", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert "--max-model-memory" not in result.stdout
        assert "--max-process-memory" not in result.stdout

    def test_serve_has_memory_guard_options(self):
        """Test that serve command exposes memory guard controls."""
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "serve", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert "--memory-guard" in result.stdout
        assert "--memory-guard-gb" in result.stdout
        assert "safe" in result.stdout
        assert "balanced" in result.stdout
        assert "aggressive" in result.stdout

    def test_serve_no_model_specific_options(self):
        """Test that serve command does not have model-specific options (managed via admin page)."""
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "serve", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        # These options are now managed via admin page, not CLI
        assert "--pin" not in result.stdout
        assert "--default-model" not in result.stdout
        assert "--max-tokens" not in result.stdout
        assert "--temperature" not in result.stdout
        assert "--top-p" not in result.stdout
        assert "--top-k" not in result.stdout
        assert "--force-sampling" not in result.stdout

    def test_serve_has_host_port_options(self):
        """Test that serve command has --host and --port options."""
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "serve", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert "--host" in result.stdout
        assert "--port" in result.stdout

    def test_serve_has_scheduler_options(self):
        """Test that serve command has scheduler options."""
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "serve", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert "--max-concurrent-requests" in result.stdout
        assert "--embedding-batch-size" in result.stdout
        assert "--max-audio-upload-size" in result.stdout
        assert "settings.json" in result.stdout
        assert "Default: 100MB" not in result.stdout

    def test_serve_has_cache_options(self):
        """Test that serve command has cache options."""
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "serve", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert "--paged-ssd-cache-dir" in result.stdout
        assert "--paged-ssd-cache-max-size" in result.stdout
        assert "--no-cache" in result.stdout

    def test_serve_has_mcp_option(self):
        """Test that serve command has --mcp-config option."""
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "serve", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert "--mcp-config" in result.stdout

    def test_serve_has_base_path_option(self):
        """Test that serve command has --base-path option."""
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "serve", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert "--base-path" in result.stdout

    def test_serve_has_api_key_option(self):
        """Test that serve command has --api-key option."""
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "serve", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert "--api-key" in result.stdout


class TestLaunchCommandOptions:
    """Tests for launch command options via help output."""

    def test_launch_has_host_port_options(self):
        """Test that launch command has --host and --port options."""
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "launch", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode == 0
        assert "--host" in result.stdout
        assert "--port" in result.stdout
        assert "OMLX_HOST" in result.stdout
        assert "OMLX_PORT" in result.stdout
        assert "OMLX_API_KEY" in result.stdout

    def test_launch_has_model_option(self):
        """Test that launch command has --model option."""
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "launch", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert "--model" in result.stdout

    def test_launch_has_claude_tier_options(self):
        """Claude tier options should remain accepted for copied app commands."""
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "launch", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert "--opus" in result.stdout
        assert "--sonnet" in result.stdout
        assert "--haiku" in result.stdout

    def test_launch_has_cross_session_option(self):
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "launch", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert "--cross-session" in result.stdout

    def test_launch_lists_hermes(self):
        """Test that launch help lists Hermes as an available integration."""
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "launch", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode == 0
        assert "hermes" in result.stdout
        assert "Hermes Agent" in result.stdout

    def test_launch_lists_codex_app(self):
        """Test that launch help lists the Codex Desktop App target."""
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "launch", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode == 0
        assert "codex_app" in result.stdout
        assert "Codex App" in " ".join(result.stdout.split())

    def test_launch_lists_dsh(self):
        """Test that launch help lists the DeepSeek Harness target."""
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "launch", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode == 0
        assert "dsh" in result.stdout
        assert "DeepSeek Harness" in " ".join(result.stdout.split())


class TestLaunchCommandFunction:
    """Tests for launch command runtime behavior."""

    def test_launch_command_passes_model_type_to_integration(self):
        """VLM model metadata should be forwarded to integrations."""
        from omlx.cli import launch_command

        integration = MagicMock()
        integration.display_name = "OpenCode"
        integration.is_installed.return_value = True

        health_response = MagicMock()
        health_response.raise_for_status.return_value = None

        status_response = MagicMock()
        status_response.status_code = 200
        status_response.ok = True
        status_response.json.return_value = {
            "models": [
                {
                    "id": "qwen2.5-vl",
                    "model_type": "vlm",
                    "max_context_window": 32768,
                    "max_tokens": 8192,
                }
            ]
        }

        settings = MagicMock()
        settings.server.host = "127.0.0.1"
        settings.server.port = 8000
        settings.tls.enabled = False

        args = argparse.Namespace(
            tool="opencode",
            host=None,
            port=None,
            api_key="test-key",
            model="qwen2.5-vl",
            tools_profile="coding",
        )

        with (
            patch("requests.get", return_value=health_response),
            patch("requests.request", side_effect=[status_response]),
            patch("omlx.integrations.get_integration", return_value=integration),
            patch("omlx.settings.GlobalSettings.load", return_value=settings),
        ):
            launch_command(args)

        integration.launch.assert_called_once()
        ctx = integration.launch.call_args.args[0]
        assert ctx.host == "127.0.0.1"
        assert ctx.port == 8000
        assert ctx.api_key == "test-key"
        assert ctx.model == "qwen2.5-vl"
        assert ctx.tools_profile == "coding"
        assert ctx.context_window == 32768
        assert ctx.max_tokens == 8192
        assert ctx.cross_session is False
        assert ctx.model_type == "vlm"
        assert ctx.extra_args == ()

    def test_launch_command_brackets_ipv6_host_in_urls(self):
        from omlx.cli import launch_command

        integration = MagicMock()
        integration.display_name = "OpenCode"
        integration.is_installed.return_value = True

        health_response = MagicMock()
        health_response.raise_for_status.return_value = None

        status_response = MagicMock()
        status_response.status_code = 200
        status_response.ok = True
        status_response.json.return_value = {
            "models": [
                {
                    "id": "qwen3.5",
                    "model_type": "llm",
                    "max_context_window": 32768,
                }
            ]
        }

        settings = MagicMock()
        settings.server.host = "::1"
        settings.server.port = 8000
        settings.tls.enabled = False

        args = argparse.Namespace(
            tool="opencode",
            host=None,
            port=None,
            api_key="test-key",
            model="qwen3.5",
            tools_profile="coding",
        )

        with (
            patch("requests.get", return_value=health_response) as mock_get,
            patch("requests.request", side_effect=[status_response]) as mock_request,
            patch("omlx.integrations.get_integration", return_value=integration),
            patch("omlx.settings.GlobalSettings.load", return_value=settings),
        ):
            launch_command(args)

        called_urls = [call.args[0] for call in mock_get.call_args_list]
        called_urls += [call.args[1] for call in mock_request.call_args_list]
        assert called_urls == [
            "http://[::1]:8000/health",
            "http://[::1]:8000/v1/models/status",
        ]
        ctx = integration.launch.call_args.args[0]
        assert ctx.host == "::1"  # raw host preserved; brackets are URL-only
        assert ctx.base_url == "http://[::1]:8000"

    def test_launch_command_passes_cross_session_flag_to_integration(self):
        from omlx.cli import launch_command

        integration = MagicMock()
        integration.display_name = "Claude Code"
        integration.is_installed.return_value = True

        health_response = MagicMock()
        health_response.raise_for_status.return_value = None

        status_response = MagicMock()
        status_response.status_code = 200
        status_response.ok = True
        status_response.json.return_value = {"models": []}

        settings = MagicMock()
        settings.server.host = "127.0.0.1"
        settings.server.port = 8000
        settings.tls.enabled = False
        settings.claude_code = None

        args = argparse.Namespace(
            tool="claude",
            host=None,
            port=None,
            api_key="test-key",
            model="qwen3.5",
            tools_profile="coding",
            opus_model=None,
            sonnet_model=None,
            haiku_model=None,
            cross_session=True,
        )

        with (
            patch("requests.get", return_value=health_response),
            patch("requests.request", side_effect=[status_response]),
            patch("omlx.integrations.get_integration", return_value=integration),
            patch("omlx.settings.GlobalSettings.load", return_value=settings),
        ):
            launch_command(args)

        ctx = integration.launch.call_args.args[0]
        assert ctx.cross_session is True

    @pytest.mark.parametrize(
        ("tool", "setting"),
        [
            ("dsh", "dsh_model"),
            ("codex_app", "codex_model"),
            ("copilot", "copilot_model"),
        ],
    )
    def test_launch_command_skips_picker_when_integration_registers_catalog(
        self, tool, setting
    ):
        """Tools with requires_model_selection=False never prompt.

        The model comes from the saved per-tool default (or --model) and
        seeds only the tool's own default-model setting.
        """
        from omlx.cli import launch_command

        integration = MagicMock()
        integration.display_name = "DeepSeek Harness"
        integration.is_installed.return_value = True
        integration.requires_model_selection = False

        health_response = MagicMock()
        health_response.raise_for_status.return_value = None
        health_response.json.return_value = {"default_model": "server-default"}

        status_response = MagicMock()
        status_response.status_code = 200
        status_response.ok = True
        status_response.json.return_value = {"models": []}

        settings = MagicMock()
        settings.server.host = "127.0.0.1"
        settings.server.port = 8000
        settings.tls.enabled = False
        settings.claude_code = None
        setattr(settings.integrations, setting, "Qwen3.8-27B-oQ5e-mtp")

        args = argparse.Namespace(
            tool=tool,
            host=None,
            port=None,
            api_key="test-key",
            model=None,
            tools_profile="coding",
        )

        with (
            # Exactly two requests (health + status): the picker's
            # /v1/models call must not happen.
            patch("requests.get", return_value=health_response),
            patch("requests.request", side_effect=[status_response]),
            patch("omlx.integrations.get_integration", return_value=integration),
            patch("omlx.settings.GlobalSettings.load", return_value=settings),
        ):
            launch_command(args)

        integration.launch.assert_called_once()
        ctx = integration.launch.call_args.args[0]
        assert ctx.model == "Qwen3.8-27B-oQ5e-mtp"
        assert ctx.default_model == "server-default"

    def test_launch_command_resolves_alias_status_metadata(self):
        """Alias model IDs should keep status metadata from the real model."""
        from omlx.cli import launch_command

        integration = MagicMock()
        integration.display_name = "OpenCode"
        integration.is_installed.return_value = True

        health_response = MagicMock()
        health_response.raise_for_status.return_value = None

        status_response = MagicMock()
        status_response.status_code = 200
        status_response.ok = True
        status_response.json.return_value = {
            "models": [
                {
                    "id": "qwen2.5-vl-raw",
                    "model_alias": "gpt-4o",
                    "model_type": "vlm",
                    "max_context_window": 32768,
                    "max_tokens": 8192,
                    "enable_thinking": False,
                }
            ]
        }

        settings = MagicMock()
        settings.server.host = "127.0.0.1"
        settings.server.port = 8000
        settings.tls.enabled = False

        args = argparse.Namespace(
            tool="opencode",
            host=None,
            port=None,
            api_key="test-key",
            model="gpt-4o",
            tools_profile="coding",
        )

        with (
            patch("requests.get", return_value=health_response),
            patch("requests.request", side_effect=[status_response]),
            patch("omlx.integrations.get_integration", return_value=integration),
            patch("omlx.settings.GlobalSettings.load", return_value=settings),
        ):
            launch_command(args)

        ctx = integration.launch.call_args.args[0]
        assert ctx.model == "gpt-4o"
        assert ctx.context_window == 32768
        assert ctx.max_tokens == 8192
        assert ctx.model_type == "vlm"
        assert ctx.reasoning is False

    def test_launch_command_forwards_extra_args(self):
        """Unknown CLI tokens (e.g. --resume <id>) should reach integration.launch."""
        from omlx.cli import launch_command

        integration = MagicMock()
        integration.display_name = "Claude Code"
        integration.is_installed.return_value = True

        health_response = MagicMock()
        health_response.raise_for_status.return_value = None

        status_response = MagicMock()
        status_response.status_code = 200
        status_response.ok = True
        status_response.json.return_value = {
            "models": [
                {
                    "id": "qwen2.5-vl",
                    "model_type": "llm",
                    "max_context_window": 65536,
                    "max_tokens": 8192,
                }
            ]
        }

        settings = MagicMock()
        settings.server.host = "127.0.0.1"
        settings.server.port = 8000
        settings.tls.enabled = False

        args = argparse.Namespace(
            tool="claude",
            host=None,
            port=None,
            api_key="test-key",
            model="qwen2.5-vl",
            tools_profile="coding",
        )

        with (
            patch("requests.get", return_value=health_response),
            patch("requests.request", side_effect=[status_response]),
            patch("omlx.integrations.get_integration", return_value=integration),
            patch("omlx.settings.GlobalSettings.load", return_value=settings),
        ):
            launch_command(args, extra_args=["--resume", "abc123"])

        ctx = integration.launch.call_args.args[0]
        assert ctx.extra_args == ("--resume", "abc123")

    def test_launch_command_rejects_small_explicit_claude_model(self, capsys):
        """--model must not bypass Claude Code's minimum context check."""
        from omlx.cli import launch_command

        integration = MagicMock()
        integration.display_name = "Claude Code"
        integration.is_installed.return_value = True

        health_response = MagicMock()
        health_response.raise_for_status.return_value = None

        status_response = MagicMock()
        status_response.status_code = 200
        status_response.ok = True
        status_response.json.return_value = {
            "models": [
                {
                    "id": "qwen-32k",
                    "model_type": "llm",
                    "max_context_window": 32768,
                    "max_tokens": 8192,
                }
            ]
        }

        settings = MagicMock()
        settings.server.host = "127.0.0.1"
        settings.server.port = 8000
        settings.tls.enabled = False

        args = argparse.Namespace(
            tool="claude",
            host=None,
            port=None,
            api_key="test-key",
            model="qwen-32k",
            tools_profile="coding",
            opus_model=None,
            sonnet_model=None,
            haiku_model=None,
        )

        with (
            patch("requests.get", return_value=health_response),
            patch("requests.request", side_effect=[status_response]),
            patch("omlx.integrations.get_integration", return_value=integration),
            patch("omlx.settings.GlobalSettings.load", return_value=settings),
            pytest.raises(SystemExit) as exc,
        ):
            launch_command(args)

        assert exc.value.code == 1
        integration.launch.assert_not_called()
        output = capsys.readouterr().out
        assert "Cannot launch Claude Code with model 'qwen-32k'" in output
        assert "at least 48K" in output

    def test_launch_command_rejects_small_claude_tier_model(self, capsys):
        """Explicit tier flags must all satisfy the same context requirement."""
        from omlx.cli import launch_command

        integration = MagicMock()
        integration.display_name = "Claude Code"
        integration.is_installed.return_value = True

        health_response = MagicMock()
        health_response.raise_for_status.return_value = None

        status_response = MagicMock()
        status_response.status_code = 200
        status_response.ok = True
        status_response.json.return_value = {
            "models": [
                {"id": "opus-32k", "max_context_window": 32768},
                {"id": "sonnet-64k", "max_context_window": 65536},
                {"id": "haiku-64k", "max_context_window": 65536},
            ]
        }

        settings = SimpleNamespace(
            server=SimpleNamespace(host="127.0.0.1", port=8000),
            tls=SimpleNamespace(enabled=False),
            auth=SimpleNamespace(api_key="saved-key"),
            claude_code=SimpleNamespace(
                opus_model=None,
                sonnet_model=None,
                haiku_model=None,
            ),
        )

        args = argparse.Namespace(
            tool="claude",
            host=None,
            port=None,
            api_key=None,
            model=None,
            tools_profile="coding",
            opus_model="opus-32k",
            sonnet_model="sonnet-64k",
            haiku_model="haiku-64k",
        )

        with (
            patch("requests.get", return_value=health_response),
            patch("requests.request", side_effect=[status_response]),
            patch("omlx.integrations.get_integration", return_value=integration),
            patch("omlx.settings.GlobalSettings.load", return_value=settings),
            pytest.raises(SystemExit) as exc,
        ):
            launch_command(args)

        assert exc.value.code == 1
        integration.launch.assert_not_called()
        output = capsys.readouterr().out
        assert "Opus tier model 'opus-32k'" in output
        assert "at least 48K" in output

    def test_launch_command_rejects_small_auto_selected_claude_model(self, capsys):
        """A single available model must not bypass the minimum context check."""
        from omlx.cli import launch_command

        integration = MagicMock()
        integration.display_name = "Claude Code"
        integration.is_installed.return_value = True

        health_response = MagicMock()
        health_response.raise_for_status.return_value = None

        status_response = MagicMock()
        status_response.status_code = 200
        status_response.ok = True
        status_response.json.return_value = {
            "models": [{"id": "only-32k", "max_context_window": 32768}]
        }

        models_response = MagicMock()
        models_response.status_code = 200
        models_response.raise_for_status.return_value = None
        models_response.json.return_value = {
            "data": [{"id": "only-32k", "model_type": "llm"}]
        }

        settings = SimpleNamespace(
            server=SimpleNamespace(host="127.0.0.1", port=8000),
            tls=SimpleNamespace(enabled=False),
            auth=SimpleNamespace(api_key="saved-key"),
            claude_code=SimpleNamespace(
                opus_model=None,
                sonnet_model=None,
                haiku_model=None,
            ),
        )

        args = argparse.Namespace(
            tool="claude",
            host=None,
            port=None,
            api_key=None,
            model=None,
            tools_profile="coding",
            opus_model=None,
            sonnet_model=None,
            haiku_model=None,
        )

        with (
            patch("requests.get", return_value=health_response),
            patch(
                "requests.request",
                side_effect=[status_response, models_response],
            ),
            patch("omlx.integrations.get_integration", return_value=integration),
            patch("omlx.settings.GlobalSettings.load", return_value=settings),
            pytest.raises(SystemExit) as exc,
        ):
            launch_command(args)

        assert exc.value.code == 1
        integration.launch.assert_not_called()
        output = capsys.readouterr().out
        assert "Using model: only-32k" in output
        assert "Cannot launch Claude Code with model 'only-32k'" in output

    def test_launch_command_shows_picker_and_keeps_saved_tiers(self):
        """Bare `omlx launch claude` shows the picker for the default model and keeps the saved tier models (#3543)."""
        from omlx.cli import launch_command

        integration = MagicMock()
        integration.display_name = "Claude Code"
        integration.is_installed.return_value = True
        integration.select_model.return_value = "sonnet-local"

        health_response = MagicMock()
        health_response.raise_for_status.return_value = None

        status_map_response = MagicMock()
        status_map_response.status_code = 200
        status_map_response.ok = True
        status_map_response.json.return_value = {"models": []}

        models_response = MagicMock()
        models_response.status_code = 200
        models_response.raise_for_status.return_value = None
        models_response.json.return_value = {
            "data": [
                {"id": "sonnet-local", "model_type": "llm"},
                {"id": "opus-local", "model_type": "llm"},
            ]
        }

        settings = SimpleNamespace(
            server=SimpleNamespace(host="127.0.0.1", port=8000),
            tls=SimpleNamespace(enabled=False),
            auth=SimpleNamespace(api_key="saved-key"),
            claude_code=SimpleNamespace(
                opus_model="opus-local",
                sonnet_model="sonnet-local",
                haiku_model="haiku-local",
            ),
        )

        args = argparse.Namespace(
            tool="claude",
            host=None,
            port=None,
            api_key=None,
            model=None,
            tools_profile="coding",
            opus_model=None,
            sonnet_model=None,
            haiku_model=None,
        )

        with (
            patch("requests.get", return_value=health_response),
            patch(
                "requests.request",
                side_effect=[status_map_response, models_response],
            ),
            patch("omlx.integrations.get_integration", return_value=integration),
            patch("omlx.settings.GlobalSettings.load", return_value=settings),
        ):
            launch_command(args)

        integration.select_model.assert_called_once()
        ctx = integration.launch.call_args.args[0]
        assert ctx.model == "sonnet-local"
        assert ctx.opus_model == "opus-local"
        assert ctx.sonnet_model == "sonnet-local"
        assert ctx.haiku_model == "haiku-local"
        assert ctx.api_key == "saved-key"

    def test_launch_command_claude_cli_tiers_override_saved_settings(self):
        """Explicit --opus/--sonnet/--haiku should win over saved settings."""
        from omlx.cli import launch_command

        integration = MagicMock()
        integration.display_name = "Claude Code"
        integration.is_installed.return_value = True

        health_response = MagicMock()
        health_response.raise_for_status.return_value = None

        status_response = MagicMock()
        status_response.status_code = 200
        status_response.ok = True
        status_response.json.return_value = {"models": []}

        settings = SimpleNamespace(
            server=SimpleNamespace(host="127.0.0.1", port=8000),
            tls=SimpleNamespace(enabled=False),
            auth=SimpleNamespace(api_key="saved-key"),
            claude_code=SimpleNamespace(
                opus_model="saved-opus",
                sonnet_model="saved-sonnet",
                haiku_model="saved-haiku",
            ),
        )

        args = argparse.Namespace(
            tool="claude",
            host=None,
            port=None,
            api_key=None,
            model=None,
            tools_profile="coding",
            opus_model="cli-opus",
            sonnet_model="cli-sonnet",
            haiku_model="cli-haiku",
        )

        with (
            patch("requests.get", return_value=health_response),
            patch("requests.request", side_effect=[status_response]),
            patch("omlx.integrations.get_integration", return_value=integration),
            patch("omlx.settings.GlobalSettings.load", return_value=settings),
        ):
            launch_command(args)

        ctx = integration.launch.call_args.args[0]
        assert ctx.model == "cli-sonnet"
        assert ctx.opus_model == "cli-opus"
        assert ctx.sonnet_model == "cli-sonnet"
        assert ctx.haiku_model == "cli-haiku"

    def test_launch_command_requires_claude_desktop_toggle(self, capsys):
        from omlx.cli import launch_command

        integration = MagicMock()
        integration.is_installed.return_value = True
        settings = MagicMock()
        settings.server.host = "127.0.0.1"
        settings.server.port = 8000
        settings.tls.enabled = False
        settings.claude_code.desktop_enabled = False
        args = argparse.Namespace(
            tool="claude_desktop",
            host=None,
            port=None,
            api_key=None,
            model=None,
            tools_profile="coding",
        )
        requests_get = MagicMock()
        requests_request = MagicMock()

        with (
            patch("requests.get", requests_get),
            patch("requests.request", requests_request),
            patch("omlx.integrations.get_integration", return_value=integration),
            patch("omlx.settings.GlobalSettings.load", return_value=settings),
            pytest.raises(SystemExit) as exc,
        ):
            launch_command(args)

        assert exc.value.code == 1
        requests_get.assert_not_called()
        requests_request.assert_not_called()
        integration.launch.assert_not_called()
        assert "not enabled" in capsys.readouterr().out

    def test_launch_command_checks_installed_before_server_requests(
        self, capsys, monkeypatch
    ):
        from omlx.cli import launch_command

        monkeypatch.delenv("OMLX_HOST", raising=False)
        monkeypatch.delenv("OMLX_PORT", raising=False)
        monkeypatch.delenv("OMLX_API_KEY", raising=False)

        integration = MagicMock()
        integration.display_name = "OpenCode"
        integration.install_hint = "brew install opencode"
        integration.is_installed.return_value = False

        settings = SimpleNamespace(
            server=SimpleNamespace(host="127.0.0.1", port=8000),
            tls=SimpleNamespace(enabled=False),
            auth=SimpleNamespace(api_key=""),
            claude_code=None,
        )
        args = argparse.Namespace(
            tool="opencode",
            host=None,
            port=None,
            api_key=None,
            model=None,
            tools_profile="coding",
        )
        requests_get = MagicMock()
        requests_request = MagicMock()

        with (
            patch("requests.get", requests_get),
            patch("requests.request", requests_request),
            patch("omlx.integrations.get_integration", return_value=integration),
            patch("omlx.settings.GlobalSettings.load", return_value=settings),
            pytest.raises(SystemExit) as exc,
        ):
            launch_command(args)

        assert exc.value.code == 1
        requests_get.assert_not_called()
        requests_request.assert_not_called()
        integration.select_model.assert_not_called()
        integration.launch.assert_not_called()
        output = capsys.readouterr().out
        assert "OpenCode is not installed." in output
        assert "brew install opencode" in output

    def test_launch_command_surfaces_401_auth_error_without_leaking_key(
        self, capsys, monkeypatch
    ):
        from omlx.cli import launch_command

        monkeypatch.delenv("OMLX_HOST", raising=False)
        monkeypatch.delenv("OMLX_PORT", raising=False)
        monkeypatch.delenv("OMLX_API_KEY", raising=False)

        integration = MagicMock()
        integration.display_name = "Claude Code"
        integration.is_installed.return_value = True
        integration.requires_model_selection = True

        health_response = MagicMock()
        health_response.status_code = 200
        health_response.json.return_value = {"status": "ok"}

        status_response = MagicMock()
        status_response.status_code = 200
        status_response.status_code = 401
        status_response.json.return_value = {"detail": "Invalid API key"}

        models_response = MagicMock()
        models_response.status_code = 200
        models_response.status_code = 401
        models_response.json.return_value = {"detail": "Invalid API key"}

        settings = SimpleNamespace(
            server=SimpleNamespace(host="127.0.0.1", port=8000),
            tls=SimpleNamespace(enabled=False),
            auth=SimpleNamespace(api_key=""),
            claude_code=None,
        )
        secret_key = "super-secret-wrong-key"
        args = argparse.Namespace(
            tool="claude",
            host=None,
            port=None,
            api_key=secret_key,
            model=None,
            tools_profile="coding",
            opus_model=None,
            sonnet_model=None,
            haiku_model=None,
        )

        with (
            patch("requests.get", return_value=health_response),
            patch(
                "requests.request",
                side_effect=[status_response, models_response],
            ),
            patch("omlx.integrations.get_integration", return_value=integration),
            patch("omlx.settings.GlobalSettings.load", return_value=settings),
            pytest.raises(SystemExit) as exc,
        ):
            launch_command(args)

        assert exc.value.code == 1
        integration.launch.assert_not_called()
        captured = capsys.readouterr()
        assert "HTTP 401" in captured.err
        assert "--api-key" in captured.err
        assert "OMLX_API_KEY" in captured.err
        assert "No models available" not in captured.out
        assert "No models available" not in captured.err
        assert secret_key not in captured.out
        assert secret_key not in captured.err

    def test_launch_command_surfaces_500_and_timeout_on_models(
        self, capsys, monkeypatch
    ):
        import requests

        from omlx.cli import launch_command

        monkeypatch.delenv("OMLX_HOST", raising=False)
        monkeypatch.delenv("OMLX_PORT", raising=False)
        monkeypatch.delenv("OMLX_API_KEY", raising=False)

        integration = MagicMock()
        integration.display_name = "Claude Code"
        integration.is_installed.return_value = True
        integration.requires_model_selection = True

        settings = SimpleNamespace(
            server=SimpleNamespace(host="127.0.0.1", port=8000),
            tls=SimpleNamespace(enabled=False),
            auth=SimpleNamespace(api_key=""),
            claude_code=None,
        )
        args = argparse.Namespace(
            tool="claude",
            host=None,
            port=None,
            api_key=None,
            model=None,
            tools_profile="coding",
            opus_model=None,
            sonnet_model=None,
            haiku_model=None,
        )

        health_ok = MagicMock(status_code=200)
        health_ok.json.return_value = {"status": "ok"}
        status_ok = MagicMock(status_code=200)
        status_ok.json.return_value = {"models": []}
        models_500 = MagicMock(status_code=500)
        models_500.json.return_value = {"detail": "backend exploded"}

        with (
            patch("requests.get", return_value=health_ok),
            patch("requests.request", side_effect=[status_ok, models_500]),
            patch("omlx.integrations.get_integration", return_value=integration),
            patch("omlx.settings.GlobalSettings.load", return_value=settings),
            pytest.raises(SystemExit) as exc,
        ):
            launch_command(args)

        assert exc.value.code == 1
        captured = capsys.readouterr()
        assert "HTTP 500" in captured.err
        assert "backend exploded" in captured.err
        assert "No models available" not in captured.out
        assert "No models available" not in captured.err

        with (
            patch("requests.get", return_value=health_ok),
            patch(
                "requests.request",
                side_effect=[
                    status_ok,
                    requests.Timeout("timed out"),
                ],
            ),
            patch("omlx.integrations.get_integration", return_value=integration),
            patch("omlx.settings.GlobalSettings.load", return_value=settings),
            pytest.raises(SystemExit) as exc,
        ):
            launch_command(args)

        assert exc.value.code == 1
        captured = capsys.readouterr()
        assert "Cannot connect to oMLX server" in captured.err
        assert "No models available" not in captured.out
        assert "No models available" not in captured.err

    def test_launch_command_reports_no_models_only_when_empty_200(
        self, capsys, monkeypatch
    ):
        from omlx.cli import launch_command

        monkeypatch.delenv("OMLX_HOST", raising=False)
        monkeypatch.delenv("OMLX_PORT", raising=False)
        monkeypatch.delenv("OMLX_API_KEY", raising=False)

        integration = MagicMock()
        integration.display_name = "Claude Code"
        integration.is_installed.return_value = True
        integration.requires_model_selection = True

        health_ok = MagicMock(status_code=200)
        health_ok.json.return_value = {"status": "ok"}
        status_ok = MagicMock(status_code=200)
        status_ok.json.return_value = {"models": []}
        models_empty = MagicMock(status_code=200)
        models_empty.json.return_value = {"data": []}

        settings = SimpleNamespace(
            server=SimpleNamespace(host="127.0.0.1", port=8000),
            tls=SimpleNamespace(enabled=False),
            auth=SimpleNamespace(api_key=""),
            claude_code=None,
        )
        args = argparse.Namespace(
            tool="claude",
            host=None,
            port=None,
            api_key=None,
            model=None,
            tools_profile="coding",
            opus_model=None,
            sonnet_model=None,
            haiku_model=None,
        )

        with (
            patch("requests.get", return_value=health_ok),
            patch("requests.request", side_effect=[status_ok, models_empty]),
            patch("omlx.integrations.get_integration", return_value=integration),
            patch("omlx.settings.GlobalSettings.load", return_value=settings),
            pytest.raises(SystemExit) as exc,
        ):
            launch_command(args)

        assert exc.value.code == 1
        out = capsys.readouterr().out
        assert "No models installed." in out
        assert "omlx recommended" in out
        assert "omlx pull" in out

    @pytest.mark.parametrize(
        ("cli_host", "env_host", "expected_base_url", "expected_host", "expected_port"),
        [
            ("192.168.1.99", None, "http://192.168.1.99:8000", "192.168.1.99", 8000),
            (None, "192.168.1.50", "http://192.168.1.50:8000", "192.168.1.50", 8000),
            (
                "https://gpu-box.local:8443",
                None,
                "https://gpu-box.local:8443",
                "gpu-box.local",
                8443,
            ),
            (
                None,
                "https://gpu-box.local",
                "https://gpu-box.local",
                "gpu-box.local",
                443,
            ),
        ],
    )
    def test_launch_command_preserves_explicit_remote_host_and_https_under_tls(
        self,
        monkeypatch,
        cli_host,
        env_host,
        expected_base_url,
        expected_host,
        expected_port,
    ):
        from omlx.cli import launch_command

        monkeypatch.delenv("OMLX_HOST", raising=False)
        monkeypatch.delenv("OMLX_PORT", raising=False)
        monkeypatch.delenv("OMLX_API_KEY", raising=False)
        if env_host is not None:
            monkeypatch.setenv("OMLX_HOST", env_host)

        integration = MagicMock()
        integration.display_name = "Codex"
        integration.is_installed.return_value = True
        integration.requires_model_selection = False

        health_ok = MagicMock(status_code=200)
        health_ok.json.return_value = {"status": "ok"}
        status_ok = MagicMock(status_code=200)
        status_ok.json.return_value = {"models": []}

        settings = SimpleNamespace(
            server=SimpleNamespace(host="127.0.0.1", port=8000),
            tls=SimpleNamespace(enabled=True),
            auth=SimpleNamespace(api_key=""),
            claude_code=None,
            integrations=SimpleNamespace(codex_model=""),
        )
        args = argparse.Namespace(
            tool="codex",
            host=cli_host,
            port=None,
            api_key="test-key",
            model="qwen3.5",
            tools_profile="coding",
        )

        with (
            patch("requests.get", return_value=health_ok) as mock_get,
            patch("requests.request", side_effect=[status_ok]) as mock_request,
            patch("omlx.integrations.get_integration", return_value=integration),
            patch("omlx.settings.GlobalSettings.load", return_value=settings),
        ):
            launch_command(args)

        called_urls = [call.args[0] for call in mock_get.call_args_list]
        called_urls += [call.args[1] for call in mock_request.call_args_list]
        assert called_urls == [
            f"{expected_base_url}/health",
            f"{expected_base_url}/v1/models/status",
        ]
        ctx = integration.launch.call_args.args[0]
        assert ctx.host == expected_host
        assert ctx.port == expected_port
        assert ctx.base_url == expected_base_url
        assert ctx.openai_base_url == f"{expected_base_url}/v1"

    def test_launch_command_propagates_https_context_to_all_eleven_integrations(
        self, monkeypatch
    ):
        from omlx.cli import launch_command
        from omlx.integrations import INTEGRATIONS

        monkeypatch.delenv("OMLX_HOST", raising=False)
        monkeypatch.delenv("OMLX_PORT", raising=False)
        monkeypatch.delenv("OMLX_API_KEY", raising=False)

        assert len(INTEGRATIONS) == 11

        settings = SimpleNamespace(
            server=SimpleNamespace(host="127.0.0.1", port=8000),
            tls=SimpleNamespace(enabled=True),
            auth=SimpleNamespace(api_key=""),
            claude_code=SimpleNamespace(
                desktop_enabled=True,
                opus_model=None,
                sonnet_model=None,
                haiku_model=None,
            ),
            integrations=SimpleNamespace(),
        )

        for tool_name, real_integration in INTEGRATIONS.items():
            health_ok = MagicMock(status_code=200)
            health_ok.json.return_value = {"status": "ok"}
            status_ok = MagicMock(status_code=200)
            status_ok.json.return_value = {
                "models": [
                    {
                        "id": "qwen3.5",
                        "model_type": "llm",
                        "max_context_window": 131072,
                    }
                ]
            }
            args = argparse.Namespace(
                tool=tool_name,
                host="https://gpu-box.local:8443",
                port=None,
                api_key="test-key",
                model="qwen3.5",
                tools_profile="coding",
                opus_model=None,
                sonnet_model=None,
                haiku_model=None,
                cross_session=False,
            )
            with (
                patch("requests.get", return_value=health_ok),
                patch("requests.request", side_effect=[status_ok]),
                patch("omlx.settings.GlobalSettings.load", return_value=settings),
                patch.object(real_integration, "is_installed", return_value=True),
                patch.object(real_integration, "launch") as mock_launch,
            ):
                launch_command(args)

            mock_launch.assert_called_once()
            ctx = mock_launch.call_args.args[0]
            assert ctx.base_url == "https://gpu-box.local:8443"
            assert ctx.openai_base_url == "https://gpu-box.local:8443/v1"
            assert ctx.host == "gpu-box.local"
            assert ctx.port == 8443


class TestLaunchArgvParsing:
    """Tests for top-level argv parsing of `omlx launch ...`."""

    def test_launch_removes_forwarding_separator_after_known_option(self, monkeypatch):
        """The oMLX separator must not reach the launched tool."""
        from omlx import cli

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "omlx",
                "launch",
                "claude",
                "--cross-session",
                "--",
                "--allow-dangerously-skip-permissions",
            ],
        )
        with patch.object(cli, "launch_command") as launch:
            cli.main()

        args = launch.call_args.args[0]
        assert args.cross_session is True
        assert launch.call_args.kwargs["extra_args"] == [
            "--allow-dangerously-skip-permissions"
        ]

    def test_launch_preserves_separator_intended_for_tool(self, monkeypatch):
        """A second separator belongs to the launched tool's argv."""
        from omlx import cli

        monkeypatch.setattr(
            sys,
            "argv",
            ["omlx", "launch", "claude", "--", "--", "--literal-prompt"],
        )
        with patch.object(cli, "launch_command") as launch:
            cli.main()

        assert launch.call_args.kwargs["extra_args"] == ["--", "--literal-prompt"]

    def test_serve_still_rejects_unknown_args(self):
        """Non-launch commands must keep strict argparse rejection."""
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "serve", "--bogus-flag"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode != 0
        assert (
            "unrecognized arguments" in result.stderr or "--bogus-flag" in result.stderr
        )


class TestServeCommandFunctions:
    """Tests for serve command function."""

    @staticmethod
    def _make_serve_args(tmp_path, host="127.0.0.1", port=8000, **overrides):
        defaults = {
            "model_dir": None,
            "host": host,
            "port": port,
            "log_level": None,
            "sse_keepalive_mode": None,
            "max_audio_upload_size": None,
            "max_concurrent_requests": None,
            "embedding_batch_size": None,
            "memory_guard": None,
            "memory_guard_gb": None,
            "paged_ssd_cache_dir": None,
            "paged_ssd_cache_max_size": None,
            "hot_cache_max_size": None,
            "hot_cache_write_through": None,
            "cache_enabled": None,
            "no_cache": True,
            "initial_cache_blocks": None,
            "mcp_config": None,
            "hf_endpoint": None,
            "hf_cache_enabled": None,
            "ms_endpoint": None,
            "http_proxy": None,
            "https_proxy": None,
            "no_proxy": None,
            "ca_bundle": None,
            "tls_port": None,
            "tls_cert": None,
            "tls_key": None,
            "no_tls": False,
            "base_path": str(tmp_path),
            "api_key": None,
            "save": False,
        }
        defaults.update(overrides)
        return argparse.Namespace(**defaults)

    @staticmethod
    def _make_settings(tmp_path, host="127.0.0.1", port=8000, save_logs=True):
        log_dir = tmp_path / "logs"
        settings = SimpleNamespace()
        settings.base_path = tmp_path
        settings.server = SimpleNamespace(
            host=host, port=port, log_level="info", burst_decode_mode="balanced"
        )
        settings.huggingface = SimpleNamespace(endpoint=None, hf_cache_enabled=True, token="")
        settings.modelscope = SimpleNamespace(endpoint=None)
        settings.network = SimpleNamespace(
            http_proxy=None,
            https_proxy=None,
            no_proxy=None,
            ca_bundle=None,
        )
        settings.tls = SimpleNamespace(
            enabled=False, port=8443, cert_file="", key_file=""
        )
        settings.logging = SimpleNamespace(
            retention_days=7,
            save_to_disk=save_logs,
            get_log_dir=lambda base_path: log_dir,
        )
        settings.model = SimpleNamespace(
            get_model_dirs=lambda base_path: [tmp_path / "models"],
        )
        settings.get_effective_model_dirs = lambda: [tmp_path / "models"]
        settings.memory = SimpleNamespace(
            memory_guard_tier="balanced", prefill_memory_guard=True
        )
        settings.mcp = SimpleNamespace(config_path=None)
        settings.integrations = SimpleNamespace(
            transformers_engine_enabled=False, latest_transformers_enabled=False
        )
        settings.cache = SimpleNamespace(
            enabled=False,
            ane_compile_cache=False,
            get_ssd_cache_dir=lambda base_path: tmp_path / "cache",
            is_ssd_cache_dir_unavailable=lambda: False,
            get_ssd_cache_max_size_bytes=lambda base_path: 0,
            get_hot_cache_max_size_bytes=lambda: 0,
        )
        settings.auth = SimpleNamespace(api_key=None)
        settings.ensure_directories = lambda: log_dir.mkdir(parents=True, exist_ok=True)
        settings.validate = lambda: []
        settings.save = MagicMock()
        settings.save_cli_overrides = MagicMock()
        settings.to_scheduler_config = lambda: SimpleNamespace(
            paged_ssd_cache_dir=None,
            paged_ssd_cache_max_size=0,
            hot_cache_max_size=0,
        )
        return settings

    @staticmethod
    def _reserve_port(host="127.0.0.1"):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, 0))
        sock.listen(1)
        return sock

    def test_serve_command_exists(self):
        """Test that serve_command function exists."""
        from omlx.cli import serve_command

        assert callable(serve_command)

    def test_serve_model_dir_optional_with_default(self):
        """Test that serve --model-dir is optional with default ~/.omlx/models."""
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "serve", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        # Should show that model-dir has a default
        assert "default" in result.stdout.lower()
        # Help text should mention ~/.omlx/models or similar
        assert ".omlx" in result.stdout or "model" in result.stdout.lower()

    def test_invalid_embedding_batch_size_is_not_persisted(self, tmp_path):
        """Invalid CLI scheduler values should fail before saving settings.json."""
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "omlx.cli",
                "serve",
                "--base-path",
                str(tmp_path),
                "--embedding-batch-size",
                "0",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )

        assert result.returncode != 0
        assert "embedding_batch_size" in result.stdout
        assert not (tmp_path / "settings.json").exists()

    def test_network_bind_without_api_key_exits_before_persisting(self, tmp_path):
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "omlx.cli",
                "serve",
                "--base-path",
                str(tmp_path),
                "--host",
                "0.0.0.0",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )

        assert result.returncode != 0
        assert "API key is required" in result.stdout
        assert not (tmp_path / "settings.json").exists()

    def test_invalid_memory_guard_gb_is_not_persisted(self, tmp_path):
        """Invalid custom memory guard values should fail before saving settings.json."""
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "omlx.cli",
                "serve",
                "--base-path",
                str(tmp_path),
                "--memory-guard-gb",
                "0",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )

        assert result.returncode != 0
        assert "--memory-guard-gb" in result.stderr
        assert not (tmp_path / "settings.json").exists()

    def test_non_finite_memory_guard_gb_is_rejected(self, tmp_path):
        """NaN and infinity must not be accepted as custom memory ceilings."""
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "omlx.cli",
                "serve",
                "--base-path",
                str(tmp_path),
                "--memory-guard-gb",
                "nan",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )

        assert result.returncode != 0
        assert "finite number" in result.stderr
        assert not (tmp_path / "settings.json").exists()

    def test_serve_exits_on_port_conflict_before_importing_server(
        self, tmp_path, monkeypatch
    ):
        """Port conflicts should fail before persisting settings or importing server."""
        import uvicorn

        from omlx.cli import serve_command

        listener = self._reserve_port()
        host, port = listener.getsockname()
        settings = self._make_settings(tmp_path, host=host, port=port)
        args = self._make_serve_args(tmp_path, host=host, port=port, save=True)
        previous_server = sys.modules.pop("omlx.server", None)
        events = []

        original_bind_socket = uvicorn.Config.bind_socket

        def tracking_bind_socket(config):
            events.append("bind")
            return original_bind_socket(config)

        monkeypatch.setattr("omlx.settings.init_settings", lambda **kwargs: settings)
        monkeypatch.setattr(
            "omlx.logging_config.configure_file_logging",
            lambda **kwargs: None,
        )
        monkeypatch.setattr("faulthandler.enable", lambda *args, **kwargs: None)
        monkeypatch.setattr("uvicorn.Config.bind_socket", tracking_bind_socket)
        try:
            with pytest.raises(SystemExit) as exc:
                serve_command(args)

            assert exc.value.code != 0
            assert events == ["bind"]
            settings.save_cli_overrides.assert_not_called()
            settings.save.assert_not_called()
            assert "omlx.server" not in sys.modules
        finally:
            listener.close()
            if previous_server is not None:
                sys.modules["omlx.server"] = previous_server

    def test_serve_does_not_persist_settings_without_save_flag(
        self, tmp_path, monkeypatch
    ):
        """Serve CLI flags are ephemeral unless --save is explicitly passed."""
        import omlx
        from omlx.cli import serve_command
        from omlx.settings import GlobalSettings

        stored = GlobalSettings(base_path=tmp_path)
        stored.server.port = 8000
        stored.cache.enabled = True
        stored.save()
        original_content = (tmp_path / "settings.json").read_text(encoding="utf-8")

        probe = self._reserve_port()
        free_port = probe.getsockname()[1]
        probe.close()

        args = self._make_serve_args(
            tmp_path,
            host="127.0.0.1",
            port=free_port,
            cache_enabled=False,
            no_cache=False,
            save=False,
        )
        fake_server = ModuleType("omlx.server")
        fake_server.app = lambda scope, receive, send: None
        fake_server.init_server = MagicMock()
        monkeypatch.setitem(sys.modules, "omlx.server", fake_server)
        monkeypatch.setattr(omlx, "server", fake_server, raising=False)

        fake_mlx = ModuleType("mlx")
        fake_mlx_core = ModuleType("mlx.core")
        fake_mlx_core.device_info = lambda: {"memory_size": 0}
        fake_mlx_core.set_cache_limit = MagicMock()
        fake_mlx.core = fake_mlx_core
        monkeypatch.setitem(sys.modules, "mlx", fake_mlx)
        monkeypatch.setitem(sys.modules, "mlx.core", fake_mlx_core)

        monkeypatch.setattr(
            GlobalSettings,
            "to_scheduler_config",
            lambda self: SimpleNamespace(
                paged_ssd_cache_dir=None,
                paged_ssd_cache_max_size=0,
                hot_cache_max_size=0,
            ),
        )
        monkeypatch.setattr(
            "omlx.logging_config.configure_file_logging", lambda **kwargs: None
        )
        monkeypatch.setattr("faulthandler.enable", lambda *args, **kwargs: None)
        monkeypatch.setattr("uvicorn.Server.run", lambda self, sockets=None: None)

        serve_command(args)

        assert (tmp_path / "settings.json").read_text(
            encoding="utf-8"
        ) == original_content

    def test_serve_save_skips_persisting_when_https_bind_fails(
        self, tmp_path, monkeypatch
    ):
        """A failed HTTPS bind must prevent --save from persisting overrides."""
        from omlx.cli import serve_command

        cert, key = _write_tls_pair(tmp_path, "server")
        https_blocker = self._reserve_port()
        https_port = https_blocker.getsockname()[1]
        settings = self._make_settings(tmp_path, host="127.0.0.1", port=0)
        settings.tls = SimpleNamespace(
            enabled=True, port=https_port, cert_file=str(cert), key_file=str(key)
        )
        args = self._make_serve_args(
            tmp_path, host="127.0.0.1", port=0, tls_port=https_port, save=True
        )
        monkeypatch.setattr("omlx.settings.init_settings", lambda **kwargs: settings)
        monkeypatch.setattr(
            "omlx.logging_config.configure_file_logging", lambda **kwargs: None
        )
        monkeypatch.setattr("faulthandler.enable", lambda *args, **kwargs: None)
        try:
            with pytest.raises(SystemExit) as exc:
                serve_command(args)
            assert exc.value.code != 0
            settings.save_cli_overrides.assert_not_called()
        finally:
            https_blocker.close()

    def test_serve_writes_no_log_files_when_logs_are_not_saved(
        self, tmp_path, monkeypatch
    ):
        listener = self._reserve_port()
        host, port = listener.getsockname()
        settings = self._make_settings(tmp_path, host=host, port=port, save_logs=False)
        args = self._make_serve_args(tmp_path, host=host, port=port)
        file_logging = MagicMock()
        monkeypatch.setattr("omlx.settings.init_settings", lambda **kwargs: settings)
        monkeypatch.setattr("omlx.logging_config.configure_file_logging", file_logging)
        monkeypatch.setattr("faulthandler.enable", lambda *args, **kwargs: None)
        try:
            with pytest.raises(SystemExit):
                serve_command(args)
        finally:
            listener.close()

        file_logging.assert_not_called()
        assert (
            not (tmp_path / "logs").exists()
            or list((tmp_path / "logs").iterdir()) == []
        )

    def test_serve_logs_cli_flags_saved_to_settings(
        self, tmp_path, monkeypatch, caplog, capsys
    ):
        import uvicorn

        import omlx
        from omlx.cli import serve_command

        host, port = "127.0.0.1", 0
        settings = self._make_settings(tmp_path, host=host, port=port, save_logs=False)
        settings.server.log_level = "error"
        change = "server.port: 8000 -> 9000"
        events = []
        original_bind_socket = uvicorn.Config.bind_socket

        def tracking_bind_socket(config):
            events.append("bind")
            return original_bind_socket(config)

        def tracking_save_cli_overrides(passed_args):
            events.append("save")
            return [change]

        settings.save_cli_overrides = MagicMock(side_effect=tracking_save_cli_overrides)
        args = self._make_serve_args(
            tmp_path, host=host, port=port, log_level="error", save=True
        )

        fake_server = ModuleType("omlx.server")
        fake_server.app = lambda scope, receive, send: None
        fake_server.init_server = MagicMock()
        monkeypatch.setitem(sys.modules, "omlx.server", fake_server)
        monkeypatch.setattr(omlx, "server", fake_server, raising=False)

        fake_mlx = ModuleType("mlx")
        fake_mlx_core = ModuleType("mlx.core")
        fake_mlx_core.device_info = lambda: {"memory_size": 0}
        fake_mlx_core.set_cache_limit = MagicMock()
        fake_mlx.core = fake_mlx_core
        monkeypatch.setitem(sys.modules, "mlx", fake_mlx)
        monkeypatch.setitem(sys.modules, "mlx.core", fake_mlx_core)

        monkeypatch.setattr("omlx.settings.init_settings", lambda **kwargs: settings)
        monkeypatch.setattr(
            "omlx.logging_config.configure_file_logging", lambda **kwargs: None
        )
        monkeypatch.setattr(
            "omlx.logging_config.discard_unwatched_output", lambda: None
        )
        monkeypatch.setattr("faulthandler.enable", lambda *args, **kwargs: None)
        monkeypatch.setattr("uvicorn.Config.bind_socket", tracking_bind_socket)
        monkeypatch.setattr("uvicorn.Server.run", lambda self, sockets=None: None)

        with caplog.at_level("INFO", logger="omlx.cli"):
            serve_command(args)

        out = capsys.readouterr().out
        assert events == ["bind", "save"]
        assert "Saved CLI arguments to settings.json" in out
        assert f"  {change}" in out

    def test_offline_secondary_bind_address_is_detected(self):
        assert _is_local_address("127.0.0.1")
        assert not _is_local_address("192.0.2.1")

    def test_scoped_link_local_bind_address_keeps_its_zone(self):
        if sys.platform == "darwin":
            iface = "lo0"
            host = "fe80::1%lo0"
        else:
            iface, host = "", ""
            for _idx, name in socket.if_nameindex():
                try:
                    for _fam, _ty, _pr, _cn, _sockaddr in socket.getaddrinfo(
                        f"fe80::1%{name}", 0, socket.AF_INET6
                    ):
                        if _is_local_address(f"fe80::1%{name}"):
                            iface = name
                            host = f"fe80::1%{name}"
                            break
                except OSError:
                    continue
                if host:
                    break
            if not host:
                import psutil

                for name, addrs in psutil.net_if_addrs().items():
                    for addr in addrs:
                        if addr.family == socket.AF_INET6 and addr.address.startswith(
                            "fe80:"
                        ):
                            base = addr.address.split("%", 1)[0]
                            iface = name
                            host = f"{base}%{name}"
                            break
                    if host:
                        break
            if not host:
                pytest.skip("No local link-local IPv6 interface available")
        assert _is_local_address(host)
        config = uvicorn.Config("omlx.server:app", host=host, port=0)
        with _bind_socket(config) as sock:
            assert sock.getsockname()[3] == socket.if_nametoindex(iface)

    @pytest.mark.parametrize("headless", [False, True])
    def test_serve_hands_prebound_socket_to_uvicorn(
        self, tmp_path, monkeypatch, headless
    ):
        """Successful serve startup should pass the pre-bound socket into uvicorn."""
        import os

        import omlx
        import uvicorn

        from omlx.cli import serve_command

        host, port = "127.0.0.1", 0
        settings = self._make_settings(tmp_path, host=host, port=port)
        args = self._make_serve_args(tmp_path, host=host, port=port, headless=headless)
        events = []
        monkeypatch.delenv("OMLX_HEADLESS", raising=False)

        fake_server = ModuleType("omlx.server")

        async def app(scope, receive, send):
            return None

        def fake_init_server(**kwargs):
            events.append("init")
            # omlx.server reads this when it is first imported.
            events.append(os.environ.get("OMLX_HEADLESS"))

        fake_server.app = app
        fake_server.init_server = MagicMock(side_effect=fake_init_server)
        monkeypatch.setitem(sys.modules, "omlx.server", fake_server)
        monkeypatch.setattr(omlx, "server", fake_server, raising=False)

        fake_mlx = ModuleType("mlx")
        fake_mlx_core = ModuleType("mlx.core")
        fake_mlx_core.device_info = lambda: {"memory_size": 0}
        fake_mlx_core.set_cache_limit = MagicMock()
        fake_mlx.core = fake_mlx_core
        monkeypatch.setitem(sys.modules, "mlx", fake_mlx)
        monkeypatch.setitem(sys.modules, "mlx.core", fake_mlx_core)

        monkeypatch.setattr("omlx.settings.init_settings", lambda **kwargs: settings)
        monkeypatch.setattr(
            "omlx.logging_config.configure_file_logging",
            lambda **kwargs: None,
        )
        monkeypatch.setattr("faulthandler.enable", lambda *args, **kwargs: None)
        captured = {}
        original_bind_socket = uvicorn.Config.bind_socket

        def tracking_bind_socket(config):
            sock = original_bind_socket(config)
            events.append("bind")
            return sock

        def fake_run(self, sockets=None):
            self.config.load()
            events.append("run")
            captured["socket_name"] = sockets[0].getsockname()
            captured["socket_count"] = len(sockets)
            captured["shutdown"] = self.config.timeout_graceful_shutdown

        monkeypatch.setattr("uvicorn.Config.bind_socket", tracking_bind_socket)
        monkeypatch.setattr("uvicorn.Server.run", fake_run)

        serve_command(args)

        fake_server.init_server.assert_called_once()
        assert events == ["bind", "init", "1" if headless else None, "run"]
        assert captured["shutdown"] == 5
        assert captured["socket_count"] == 1
        assert captured["socket_name"][0] == host
        assert captured["socket_name"][1] > 0

    def test_serve_warns_when_native_kernels_missing(
        self, tmp_path, monkeypatch, capsys
    ):
        """serve_command prints a single warning with recovery steps when kernels are missing."""
        import omlx

        from omlx.cli import serve_command
        from omlx.custom_kernels import NATIVE_KERNEL_PACKAGES

        host, port = "127.0.0.1", 0
        settings = self._make_settings(tmp_path, host=host, port=port)
        args = self._make_serve_args(tmp_path, host=host, port=port)

        fake_server = ModuleType("omlx.server")
        fake_server.app = lambda scope, receive, send: None
        fake_server.init_server = MagicMock()
        monkeypatch.setitem(sys.modules, "omlx.server", fake_server)
        monkeypatch.setattr(omlx, "server", fake_server, raising=False)

        fake_mlx = ModuleType("mlx")
        fake_mlx_core = ModuleType("mlx.core")
        fake_mlx_core.device_info = lambda: {"memory_size": 0}
        fake_mlx_core.set_cache_limit = MagicMock()
        fake_mlx.core = fake_mlx_core
        monkeypatch.setitem(sys.modules, "mlx", fake_mlx)
        monkeypatch.setitem(sys.modules, "mlx.core", fake_mlx_core)

        monkeypatch.setattr("omlx.settings.init_settings", lambda **kwargs: settings)
        monkeypatch.setattr(
            "omlx.logging_config.configure_file_logging",
            lambda **kwargs: None,
        )
        monkeypatch.setattr("faulthandler.enable", lambda *args, **kwargs: None)
        monkeypatch.setattr("uvicorn.Server.run", lambda self, sockets=None: None)
        monkeypatch.setattr(
            "omlx.custom_kernels.native_kernel_status",
            lambda: {
                name: {"available": False, "import_error": "No module named '_ext'"}
                for name in NATIVE_KERNEL_PACKAGES
            },
        )

        serve_command(args)
        out = capsys.readouterr().out
        assert "Native Metal custom kernels are missing (0/5 active)" in out
        for name in NATIVE_KERNEL_PACKAGES:
            assert name in out
        assert "GLM-5.2" in out
        assert "MiniMax M3" in out
        assert "Qwen3.5" in out
        assert "omlx diagnose kernels" in out

    def test_serve_silent_when_all_native_kernels_available(
        self, tmp_path, monkeypatch, capsys
    ):
        """serve_command omits kernel warnings when all native kernels are available."""
        import omlx

        from omlx.cli import serve_command
        from omlx.custom_kernels import NATIVE_KERNEL_PACKAGES

        host, port = "127.0.0.1", 0
        settings = self._make_settings(tmp_path, host=host, port=port)
        args = self._make_serve_args(tmp_path, host=host, port=port)

        fake_server = ModuleType("omlx.server")
        fake_server.app = lambda scope, receive, send: None
        fake_server.init_server = MagicMock()
        monkeypatch.setitem(sys.modules, "omlx.server", fake_server)
        monkeypatch.setattr(omlx, "server", fake_server, raising=False)

        fake_mlx = ModuleType("mlx")
        fake_mlx_core = ModuleType("mlx.core")
        fake_mlx_core.device_info = lambda: {"memory_size": 0}
        fake_mlx_core.set_cache_limit = MagicMock()
        fake_mlx.core = fake_mlx_core
        monkeypatch.setitem(sys.modules, "mlx", fake_mlx)
        monkeypatch.setitem(sys.modules, "mlx.core", fake_mlx_core)

        monkeypatch.setattr("omlx.settings.init_settings", lambda **kwargs: settings)
        monkeypatch.setattr(
            "omlx.logging_config.configure_file_logging",
            lambda **kwargs: None,
        )
        monkeypatch.setattr("faulthandler.enable", lambda *args, **kwargs: None)
        monkeypatch.setattr("uvicorn.Server.run", lambda self, sockets=None: None)
        monkeypatch.setattr(
            "omlx.custom_kernels.native_kernel_status",
            lambda: {
                name: {"available": True, "import_error": None}
                for name in NATIVE_KERNEL_PACKAGES
            },
        )

        serve_command(args)
        out = capsys.readouterr().out
        assert "Native Metal custom kernels are missing" not in out

    def test_tls_serves_https_inside_the_main_lifespan(self, tmp_path, monkeypatch):
        import omlx
        import omlx.cli as cli

        cert, key = _write_tls_pair(tmp_path, "server")
        ports = []
        for _ in range(2):
            listener = self._reserve_port()
            ports.append(listener.getsockname()[1])
            listener.close()
        http_port, https_port = ports
        settings = self._make_settings(tmp_path, host="localhost", port=http_port)
        settings.tls = SimpleNamespace(
            enabled=True, port=https_port, cert_file=str(cert), key_file=str(key)
        )
        args = self._make_serve_args(tmp_path, host="localhost", port=http_port)
        events = []

        def https_listening():
            try:
                socket.create_connection(("127.0.0.1", https_port), timeout=1).close()
            except OSError:
                return False
            return True

        async def app(scope, receive, send):
            if scope["type"] == "lifespan":
                while True:
                    message = await receive()
                    events.append((message["type"], https_listening()))
                    await send({"type": message["type"] + ".complete"})
                    if message["type"] == "lifespan.shutdown":
                        return
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": scope["scheme"].encode()})

        fake_server = ModuleType("omlx.server")
        fake_server.app = app
        fake_server.init_server = MagicMock()
        monkeypatch.setitem(sys.modules, "omlx.server", fake_server)
        monkeypatch.setattr(omlx, "server", fake_server, raising=False)
        fake_mlx = ModuleType("mlx")
        fake_mlx_core = ModuleType("mlx.core")
        fake_mlx_core.device_info = lambda: {"memory_size": 0}
        fake_mlx_core.set_cache_limit = MagicMock()
        fake_mlx.core = fake_mlx_core
        monkeypatch.setitem(sys.modules, "mlx", fake_mlx)
        monkeypatch.setitem(sys.modules, "mlx.core", fake_mlx_core)
        monkeypatch.setattr("omlx.settings.init_settings", lambda **kwargs: settings)
        monkeypatch.setattr(
            "omlx.logging_config.configure_file_logging", lambda **kwargs: None
        )
        monkeypatch.setattr("faulthandler.enable", lambda *args, **kwargs: None)

        servers = []
        with_https_listener = cli._with_https_listener

        def tracking_with_https_listener(http_config, https_config, https_sockets):
            events.append(("hosts", http_config.host, https_config.host))
            servers.append(
                with_https_listener(http_config, https_config, https_sockets)
            )
            return servers[0]

        monkeypatch.setattr(cli, "_with_https_listener", tracking_with_https_listener)

        def request_then_stop():
            urls = [
                (f"https://127.0.0.1:{https_port}/", ssl._create_unverified_context()),
                (f"http://127.0.0.1:{http_port}/", None),
            ]
            for url, context in urls:
                for _ in range(100):
                    try:
                        with urllib.request.urlopen(
                            url, context=context, timeout=1
                        ) as response:
                            events.append(("response", response.read().decode()))
                        break
                    except OSError:
                        time.sleep(0.1)
            servers[0].should_exit = True

        threading.Thread(target=request_then_stop, daemon=True).start()
        serve_command(args)

        assert events == [
            ("hosts", "127.0.0.1", "localhost"),
            ("lifespan.startup", False),
            ("response", "https"),
            ("response", "http"),
            ("lifespan.shutdown", False),
        ]


class TestHasCliOverrides:
    """Tests for _has_cli_overrides() — detects explicitly passed CLI args."""

    @staticmethod
    def _make_args(**kwargs):
        """Namespace with all serve defaults (None), then apply overrides."""
        defaults = {
            "model_dir": None,
            "port": None,
            "host": None,
            "log_level": None,
            "sse_keepalive_mode": None,
            "max_audio_upload_size": None,
            "max_concurrent_requests": None,
            "embedding_batch_size": None,
            "memory_guard": None,
            "memory_guard_gb": None,
            "paged_ssd_cache_dir": None,
            "paged_ssd_cache_max_size": None,
            "hot_cache_max_size": None,
            "hot_cache_write_through": None,
            "cache_enabled": None,
            "no_cache": False,
            "initial_cache_blocks": None,
            "mcp_config": None,
            "hf_endpoint": None,
            "hf_cache_enabled": None,
            "ms_endpoint": None,
            "http_proxy": None,
            "https_proxy": None,
            "no_proxy": None,
            "ca_bundle": None,
            "tls_port": None,
            "tls_cert": None,
            "tls_key": None,
            "no_tls": False,
            "api_key": None,
            "headless": False,
            "save": False,
        }
        defaults.update(kwargs)
        return argparse.Namespace(**defaults)

    def test_no_overrides_returns_false(self):
        from omlx.cli import _has_cli_overrides

        assert _has_cli_overrides(self._make_args()) is False

    def test_host_explicit(self):
        from omlx.cli import _has_cli_overrides

        assert _has_cli_overrides(self._make_args(host="0.0.0.0")) is True
        # Even the default value, when explicitly passed, counts as override
        assert _has_cli_overrides(self._make_args(host="127.0.0.1")) is True

    def test_port_explicit(self):
        from omlx.cli import _has_cli_overrides

        assert _has_cli_overrides(self._make_args(port=9000)) is True
        assert _has_cli_overrides(self._make_args(port=8000)) is True

    def test_model_dir_explicit(self):
        from omlx.cli import _has_cli_overrides

        assert _has_cli_overrides(self._make_args(model_dir="/tmp/models")) is True

    def test_log_level_explicit(self):
        from omlx.cli import _has_cli_overrides

        assert _has_cli_overrides(self._make_args(log_level="info")) is True
        assert _has_cli_overrides(self._make_args(log_level="debug")) is True

    def test_embedding_batch_size_explicit(self):
        from omlx.cli import _has_cli_overrides

        assert _has_cli_overrides(self._make_args(embedding_batch_size=4)) is True

    def test_memory_guard_explicit(self):
        from omlx.cli import _has_cli_overrides

        assert _has_cli_overrides(self._make_args(memory_guard="safe")) is True

    def test_memory_guard_gb_explicit(self):
        from omlx.cli import _has_cli_overrides

        assert _has_cli_overrides(self._make_args(memory_guard_gb=48.0)) is True

    def test_hf_cache_explicit(self):
        from omlx.cli import _has_cli_overrides

        assert _has_cli_overrides(self._make_args(hf_cache_enabled=False)) is True
        assert _has_cli_overrides(self._make_args(hf_cache_enabled=True)) is True

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("sse_keepalive_mode", "off"),
            ("json_keepalive_mode", "space"),
            ("max_audio_upload_size", "250MB"),
            ("max_concurrent_requests", 2),
            ("paged_ssd_cache_dir", "/tmp/cache"),
            ("paged_ssd_cache_max_size", "2GB"),
            ("hot_cache_max_size", "1GB"),
            ("hot_cache_write_through", True),
            ("hot_cache_write_through", False),
            ("cache_enabled", True),
            ("cache_enabled", False),
            ("no_cache", True),
            ("initial_cache_blocks", 64),
            ("tls_port", 9443),
            ("tls_cert", "/tmp/chain.pem"),
            ("tls_key", "/tmp/key.pem"),
            ("no_tls", True),
        ],
    )
    def test_all_persisted_serve_flags_count_as_overrides(self, field, value):
        from omlx.cli import _has_cli_overrides

        assert _has_cli_overrides(self._make_args(**{field: value})) is True

    def test_json_keepalive_mode_cli_flag_overrides_settings(self, monkeypatch):
        import sys

        import omlx.cli as cli_mod
        from omlx.settings import GlobalSettings

        captured = {}

        def _fake_serve(args):
            captured["args"] = args

        monkeypatch.setattr(cli_mod, "serve_command", _fake_serve)
        monkeypatch.setattr(
            sys, "argv", ["omlx", "serve", "--json-keepalive-mode", "space"]
        )
        cli_mod.main()

        args = captured["args"]
        assert args.json_keepalive_mode == "space"
        settings = GlobalSettings()
        settings._apply_cli_overrides(args)
        assert settings.server.json_keepalive_mode == "space"

    def test_api_key_alone_is_not_persisted(self):
        """A command-line secret must not be written to settings.json."""
        from omlx.cli import _has_cli_overrides

        assert _has_cli_overrides(self._make_args(api_key="test-key")) is False
        assert _has_cli_overrides(self._make_args(headless=True, save=True)) is False

    @pytest.mark.parametrize(
        ("argv", "attr", "expected"),
        [
            (["omlx", "serve", "--cache"], "cache_enabled", True),
            (["omlx", "serve", "--no-cache"], "cache_enabled", False),
            (
                ["omlx", "serve", "--hot-cache-write-through"],
                "hot_cache_write_through",
                True,
            ),
            (
                ["omlx", "serve", "--no-hot-cache-write-through"],
                "hot_cache_write_through",
                False,
            ),
            (["omlx", "serve", "--no-tls"], "no_tls", True),
            (["omlx", "serve", "--save"], "save", True),
        ],
    )
    def test_serve_inverse_and_save_flags_parse(
        self, monkeypatch, argv, attr, expected
    ):
        import omlx.cli as cli_mod

        captured = {}
        monkeypatch.setattr(
            cli_mod, "serve_command", lambda args: captured.setdefault("args", args)
        )
        monkeypatch.setattr(sys, "argv", argv)
        cli_mod.main()
        assert getattr(captured["args"], attr) is expected

    def test_serve_help_documents_ephemeral_flags_save_and_inverses(self):
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "serve", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode == 0
        assert "--save" in result.stdout
        assert "--cache, --no-cache" in result.stdout
        assert (
            "--hot-cache-write-through, --no-hot-cache-write-through" in result.stdout
        )
        assert "--no-tls" in result.stdout
        assert "current run only unless --save" in result.stdout
        assert "Overrides the value in settings.json" not in result.stdout

    def test_multiple_overrides(self):
        from omlx.cli import _has_cli_overrides

        assert _has_cli_overrides(self._make_args(host="0.0.0.0", port=9000)) is True

    def test_empty_namespace(self):
        from omlx.cli import _has_cli_overrides

        assert _has_cli_overrides(argparse.Namespace()) is False


class TestCLIDocstrings:
    """Tests for CLI module docstrings and descriptions."""

    def test_main_has_description(self):
        """Test that main help has description."""
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        # Should have some description
        assert "omlx" in result.stdout.lower() or "llm" in result.stdout.lower()

    def test_serve_has_description(self):
        """Test that serve command has description."""
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "serve", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        # Should describe multi-model serving
        assert (
            "multi-model" in result.stdout.lower() or "server" in result.stdout.lower()
        )


class TestLaunchClaudeTierPrecedence:
    def _run(
        self, *, args_model, settings_tiers, cli_tiers=None, picked="picked-model"
    ):
        from omlx.cli import launch_command

        integration = MagicMock()
        integration.display_name = "Claude Code"
        integration.is_installed.return_value = True
        integration.select_model.return_value = picked

        health_response = MagicMock()
        health_response.raise_for_status.return_value = None
        status_response = MagicMock()
        status_response.status_code = 200
        status_response.ok = True
        status_response.json.return_value = {
            "models": [
                {"id": m, "max_context_window": 131072}
                for m in (
                    "picked-model",
                    "other-model",
                    "opus-cfg",
                    "sonnet-cfg",
                    "haiku-cfg",
                    "opus-flag",
                )
            ]
        }

        # Third request: the interactive path lists /v1/models before the picker.
        models_response = MagicMock()
        models_response.status_code = 200
        models_response.raise_for_status.return_value = None
        models_response.json.return_value = {
            "data": [
                {"id": m["id"], "model_type": "llm"}
                for m in status_response.json.return_value["models"]
            ]
        }

        settings = SimpleNamespace(
            server=SimpleNamespace(host="127.0.0.1", port=8000),
            tls=SimpleNamespace(enabled=False),
            auth=SimpleNamespace(api_key="saved-key"),
            claude_code=SimpleNamespace(**settings_tiers),
        )
        cli_tiers = cli_tiers or {}
        args = argparse.Namespace(
            tool="claude",
            host=None,
            port=None,
            api_key=None,
            model=args_model,
            tools_profile="coding",
            opus_model=cli_tiers.get("opus_model"),
            sonnet_model=cli_tiers.get("sonnet_model"),
            haiku_model=cli_tiers.get("haiku_model"),
        )
        with (
            patch("requests.get", return_value=health_response),
            patch(
                "requests.request",
                side_effect=[status_response, models_response],
            ),
            patch("omlx.integrations.get_integration", return_value=integration),
            patch("omlx.settings.GlobalSettings.load", return_value=settings),
        ):
            launch_command(args)
        integration.launch.assert_called_once()
        return integration.launch.call_args.args[0]

    def test_interactive_pick_keeps_saved_tier_models(self):
        """The picker chooses the default model; the persisted tiers keep their roles (#3543)."""
        ctx = self._run(
            args_model=None,
            settings_tiers={
                "opus_model": "opus-cfg",
                "sonnet_model": "sonnet-cfg",
                "haiku_model": "haiku-cfg",
            },
        )
        assert ctx.model == "picked-model"
        assert (ctx.opus_model, ctx.sonnet_model, ctx.haiku_model) == (
            "opus-cfg",
            "sonnet-cfg",
            "haiku-cfg",
        )

    def test_explicit_tier_flag_overrides_saved_setting(self):
        ctx = self._run(
            args_model="picked-model",
            settings_tiers={
                "opus_model": "opus-cfg",
                "sonnet_model": "sonnet-cfg",
                "haiku_model": "haiku-cfg",
            },
            cli_tiers={"opus_model": "opus-flag"},
        )
        assert ctx.opus_model == "opus-flag"
        assert (ctx.sonnet_model, ctx.haiku_model) == ("sonnet-cfg", "haiku-cfg")

    def test_without_saved_tiers_the_picked_model_is_used(self):
        ctx = self._run(
            args_model=None,
            settings_tiers={
                "opus_model": None,
                "sonnet_model": None,
                "haiku_model": None,
            },
        )
        assert ctx.model == "picked-model"
        assert (ctx.opus_model, ctx.sonnet_model, ctx.haiku_model) == (None, None, None)

    @pytest.mark.parametrize(
        "windows, expected_window",
        [
            ((131072, 49152, 65536, 65536), "49152"),
            ((131072, 65536, 49152, 65536), "49152"),
            ((131072, 65536, 65536, 49152), "49152"),
            ((49152, 131072, 131072, 131072), "49152"),
            ((131072, 131072, 131072, 131072), "131072"),
            ((131072, None, None, None), "131072"),
            ((None, 49152, 65536, 65536), "49152"),
            ((None, None, None, None), None),
        ],
    )
    def test_launch_passes_initial_model_and_shared_context_limit(
        self, windows, expected_window
    ):
        from omlx.cli import launch_command
        from omlx.integrations.claude import ClaudeCodeIntegration

        integration = ClaudeCodeIntegration()
        model_ids = ("picked-model", "opus-cfg", "sonnet-cfg", "haiku-cfg")
        models = [
            {"id": model_id, "max_context_window": window, "model_type": "llm"}
            for model_id, window in zip(model_ids, windows)
        ]
        responses = [MagicMock(status_code=200) for _ in range(3)]
        responses[1].json.return_value = {"models": models}
        responses[2].json.return_value = {"data": models}
        settings = SimpleNamespace(
            server=SimpleNamespace(host="127.0.0.1", port=8000),
            tls=SimpleNamespace(enabled=False),
            auth=SimpleNamespace(api_key="saved-key"),
            claude_code=SimpleNamespace(
                opus_model="opus-cfg",
                sonnet_model="sonnet-cfg",
                haiku_model="haiku-cfg",
            ),
        )
        args = argparse.Namespace(
            tool="claude", host=None, port=None, api_key=None, model=None
        )
        with (
            patch("requests.get", return_value=responses[0]),
            patch("requests.request", side_effect=responses[1:]),
            patch("omlx.settings.GlobalSettings.load", return_value=settings),
            patch("omlx.integrations.get_integration", return_value=integration),
            patch.object(integration, "is_installed", return_value=True),
            patch.object(integration, "select_model", return_value="picked-model"),
            patch.object(integration, "_find_claude_binary", return_value="claude"),
            patch.dict("os.environ", {"ANTHROPIC_MODEL": "old-model"}, clear=True),
            patch("omlx.integrations.claude.os.execvpe") as execute,
        ):
            launch_command(args, extra_args=["--resume", "session-id"])

        execute.assert_called_once()
        binary, argv, env = execute.call_args.args
        assert binary == "claude"
        assert argv == [
            "claude",
            "--disallowedTools",
            "LSP",
            "--settings",
            '{"useAutoModeDuringPlan":false}',
            "--resume",
            "session-id",
        ]
        assert env["ANTHROPIC_MODEL"] == "picked-model"
        assert env["ANTHROPIC_DEFAULT_OPUS_MODEL"] == "opus-cfg"
        assert env["ANTHROPIC_DEFAULT_SONNET_MODEL"] == "sonnet-cfg"
        assert env["ANTHROPIC_DEFAULT_HAIKU_MODEL"] == "haiku-cfg"
        assert env["CLAUDE_CODE_SUBAGENT_MODEL"] == "haiku-cfg"
        assert env.get("CLAUDE_CODE_MAX_CONTEXT_TOKENS") == expected_window


class TestSavedNetworkAuthMigration:
    @pytest.fixture(autouse=True)
    def setup_migration(self, tmp_path, monkeypatch):
        for name in ("OMLX_HOST", "OMLX_API_KEY", "OMLX_STARTUP_NOTICE_PATH"):
            monkeypatch.delenv(name, raising=False)
        self.path = tmp_path / "settings.json"
        self.data = {
            "server": {"host": "0.0.0.0"},
            "auth": {"api_key": "existing-key", "skip_api_key_verification": True},
            "custom": {"preserve": True},
        }
        self.args = argparse.Namespace(host=None)
        with patch("builtins.input", return_value="") as self.prompt:
            yield

    def load(self):
        return GlobalSettings.load(base_path=str(self.path.parent))

    def write_settings(self):
        self.path.write_text(json.dumps(self.data))
        return self.path.read_bytes()

    @pytest.mark.parametrize("api_key,skip", [("existing-key", True), (None, False)])
    def test_saved_unsafe_host_is_migrated_once(self, capsys, api_key, skip):
        self.data["auth"].update(api_key=api_key, skip_api_key_verification=skip)
        self.write_settings()
        settings = self.load()
        _migrate_saved_network_auth(settings, self.args)
        _migrate_saved_network_auth(self.load(), self.args)
        self.prompt.assert_called_once()
        assert "Enter" in self.prompt.call_args.args[0]
        self.data["server"]["host"] = "127.0.0.1"
        assert json.loads(self.path.read_text()) == self.data
        assert settings.server.host == "127.0.0.1"
        assert "enable authentication" in capsys.readouterr().out

    @pytest.mark.parametrize(
        "case", ["cli", "env", "authenticated", "loopback", "invalid"]
    )
    def test_non_migration_cases_preserve_settings(self, monkeypatch, case):
        if case == "cli":
            self.args.host = "0.0.0.0"
        elif case == "env":
            monkeypatch.setenv("OMLX_HOST", "0.0.0.0")
        elif case == "authenticated":
            self.data["auth"]["skip_api_key_verification"] = False
        elif case == "loopback":
            self.data["server"]["host"] = "127.0.0.1,::1"
        else:
            self.data["server"]["port"] = -1
        before = self.write_settings()
        settings = self.load()
        _migrate_saved_network_auth(settings, self.args)
        self.prompt.assert_not_called()
        assert self.path.read_bytes() == before
        assert settings.server.host == self.data["server"]["host"]

    def test_app_receives_notice_without_cli_prompt(self, tmp_path, monkeypatch):
        notice = tmp_path / "notice.txt"
        monkeypatch.setenv("OMLX_STARTUP_NOTICE_PATH", str(notice))
        self.write_settings()
        _migrate_saved_network_auth(self.load(), self.args)
        self.prompt.assert_not_called()
        assert "127.0.0.1" in notice.read_text()

    @pytest.mark.parametrize("interruption", [EOFError, KeyboardInterrupt])
    def test_canceled_migration_preserves_settings(self, interruption):
        before = self.write_settings()
        self.prompt.side_effect = interruption
        with pytest.raises(SystemExit):
            _migrate_saved_network_auth(self.load(), self.args)
        assert self.path.read_bytes() == before

    def test_inference_opt_in_keeps_authenticated_network_bind(self):
        self.data["auth"].update(
            skip_api_key_verification=False, allow_unauthenticated_inference=True
        )
        before = self.write_settings()
        settings = self.load()
        _migrate_saved_network_auth(settings, self.args)
        self.prompt.assert_not_called()
        assert self.path.read_bytes() == before
        assert settings.server.host == "0.0.0.0"
        assert settings.validate() == []


class TestDiagnoseKernels:
    """Tests for 'omlx diagnose kernels' CLI subcommand."""

    def test_parser_accepts_diagnose_kernels(self, monkeypatch):
        from omlx import cli

        called = []
        monkeypatch.setattr(sys, "argv", ["omlx", "diagnose", "kernels"])
        monkeypatch.setattr(
            cli,
            "diagnose_kernels",
            lambda as_json=False: (called.append(("kernels", as_json)) or 0),
        )
        with pytest.raises(SystemExit) as exc:
            cli.main()
        assert exc.value.code == 0
        assert called == [("kernels", False)]

    def test_diagnose_kernels_returns_1_when_any_missing(self, monkeypatch, capsys):
        from argparse import Namespace

        from omlx.cli import diagnose_command
        from omlx.custom_kernels import NATIVE_KERNEL_PACKAGES

        status = {
            name: (
                {"available": True, "import_error": None}
                if name == "attention"
                else {"available": False, "import_error": f"{name} _ext missing"}
            )
            for name in NATIVE_KERNEL_PACKAGES
        }
        monkeypatch.setattr("omlx.custom_kernels.native_kernel_status", lambda: status)

        rc = diagnose_command(Namespace(target="kernels", json=False))
        out = capsys.readouterr().out

        assert rc == 1
        assert "1/5 packages active" in out
        assert "[OK]      attention" in out
        for name in NATIVE_KERNEL_PACKAGES:
            assert name in out
            if name != "attention":
                assert f"[MISSING] {name} — {name} _ext missing" in out
        assert "GLM-5.2" in out
        assert "MiniMax M3" in out
        assert "Qwen3.5" in out

    def test_diagnose_kernels_returns_0_when_all_available(self, monkeypatch, capsys):
        from argparse import Namespace

        from omlx.cli import diagnose_command
        from omlx.custom_kernels import NATIVE_KERNEL_PACKAGES

        status = {
            name: {"available": True, "import_error": None}
            for name in NATIVE_KERNEL_PACKAGES
        }
        monkeypatch.setattr("omlx.custom_kernels.native_kernel_status", lambda: status)

        rc = diagnose_command(Namespace(target="kernels", json=False))
        out = capsys.readouterr().out

        assert rc == 0
        assert "5/5 packages active" in out
        for name in NATIVE_KERNEL_PACKAGES:
            assert f"[OK]      {name}" in out
        assert "All native Metal custom kernel packages are active." in out


class TestCLIModelCommands:
    """Tests for model management subcommands, parsing, connection resolution, and error mapping."""

    def test_main_help_lists_model_commands_and_valid_epilog(self):
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode == 0
        for cmd in ("ls", "ps", "pull", "load", "unload", "rm", "run"):
            assert cmd in result.stdout
        assert "omlx serve mlx-community/Llama-3.2-3B-Instruct-4bit" not in result.stdout
        assert "omlx serve --model-dir ~/.omlx/models --port 8000" in result.stdout
        assert "omlx pull mlx-community/Qwen3-8B-4bit" in result.stdout
        assert "omlx ls" in result.stdout
        assert 'omlx run Qwen3-8B-4bit "Hello!"' in result.stdout

    @pytest.mark.parametrize(
        "argv",
        [
            ["serve", "--model-dir", "/tmp/models", "--port", "8000"],
            ["pull", "mlx-community/Qwen3-8B-4bit"],
            ["ls"],
            ["run", "Qwen3-8B-4bit", "Hello!"],
            ["launch", "codex", "--model", "qwen3.5"],
        ],
    )
    def test_epilog_examples_parse_without_error(self, argv):
        from omlx import cli

        called = {}

        def _fake_handler(name):
            def _fn(args, **kwargs):
                called["name"] = name
                called["args"] = args
                return 0

            return _fn

        with (
            patch.object(sys, "argv", ["omlx", *argv]),
            patch.object(cli, "serve_command", _fake_handler("serve")),
            patch.object(cli, "launch_command", _fake_handler("launch")),
            patch("omlx.cli_models.pull_command", _fake_handler("pull")),
            patch("omlx.cli_models.ls_command", _fake_handler("ls")),
            patch("omlx.cli_models.run_command", _fake_handler("run")),
        ):
            try:
                cli.main()
            except SystemExit as exc:
                assert exc.code == 0
        assert called["name"] == argv[0]

    @pytest.mark.parametrize(
        ("argv", "expected_attrs"),
        [
            (
                [
                    "ls",
                    "--json",
                    "--host",
                    "10.0.0.2",
                    "--port",
                    "9000",
                    "--api-key",
                    "k",
                ],
                {
                    "command": "ls",
                    "json": True,
                    "host": "10.0.0.2",
                    "port": 9000,
                    "api_key": "k",
                },
            ),
            (["ps", "--json"], {"command": "ps", "json": True}),
            (
                [
                    "pull",
                    "mlx-community/Qwen3-8B-4bit",
                    "--source",
                    "ms",
                    "--token",
                    "tok",
                ],
                {
                    "command": "pull",
                    "repo_id": "mlx-community/Qwen3-8B-4bit",
                    "source": "ms",
                    "token": "tok",
                },
            ),
            (
                ["load", "Qwen3-8B-4bit"],
                {
                    "command": "load",
                    "model_id": "Qwen3-8B-4bit",
                    "context_length": None,
                    "ttl": None,
                    "kv_bits": None,
                    "pin": None,
                },
            ),
            (
                [
                    "load",
                    "Qwen3-8B-4bit",
                    "--context-length",
                    "8192",
                    "--ttl",
                    "300",
                    "--kv-bits",
                    "4",
                    "--pin",
                ],
                {
                    "command": "load",
                    "model_id": "Qwen3-8B-4bit",
                    "context_length": 8192,
                    "ttl": 300,
                    "kv_bits": 4.0,
                    "pin": True,
                },
            ),
            (
                ["load", "Qwen3-8B-4bit", "--kv-bits", "2.5", "--no-pin"],
                {
                    "command": "load",
                    "model_id": "Qwen3-8B-4bit",
                    "kv_bits": 2.5,
                    "pin": False,
                },
            ),
            (
                ["unload", "Qwen3-8B-4bit"],
                {
                    "command": "unload",
                    "model_id": "Qwen3-8B-4bit",
                    "unload_all": False,
                },
            ),
            (
                ["unload", "--all"],
                {"command": "unload", "model_id": None, "unload_all": True},
            ),
            (
                ["rm", "Qwen3-8B-4bit", "-y"],
                {"command": "rm", "model_id": "Qwen3-8B-4bit", "yes": True},
            ),
            (
                ["ls", "--detailed"],
                {"command": "ls", "detailed": True, "json": False},
            ),
            (
                [
                    "search",
                    "qwen3",
                    "--source",
                    "ms",
                    "--format",
                    "all",
                    "--sort",
                    "downloads",
                    "--limit",
                    "5",
                    "--json",
                ],
                {
                    "command": "search",
                    "query": "qwen3",
                    "source": "ms",
                    "format": "all",
                    "sort": "downloads",
                    "limit": 5,
                    "json": True,
                },
            ),
            (
                ["recommended", "--source", "ms", "--json"],
                {"command": "recommended", "source": "ms", "json": True},
            ),
            (
                [
                    "show",
                    "mlx-community/Qwen3-8B-4bit",
                    "--source",
                    "hf",
                    "--token",
                    "hf_tok",
                    "--json",
                ],
                {
                    "command": "show",
                    "model_id": "mlx-community/Qwen3-8B-4bit",
                    "source": "hf",
                    "token": "hf_tok",
                    "json": True,
                },
            ),
            (
                ["run", "Qwen3-8B-4bit", "Hi", "--system", "Be brief"],
                {
                    "command": "run",
                    "model_id": "Qwen3-8B-4bit",
                    "prompt": "Hi",
                    "system": "Be brief",
                },
            ),
            (
                [
                    "pull",
                    "bartowski/Qwen3-8B-GGUF:Q4_K_M",
                    "--no-mmproj",
                ],
                {
                    "command": "pull",
                    "repo_id": "bartowski/Qwen3-8B-GGUF:Q4_K_M",
                    "quant": None,
                    "files": None,
                    "all_files": False,
                    "no_mmproj": True,
                },
            ),
            (
                [
                    "pull",
                    "bartowski/Qwen3-8B-GGUF",
                    "--quant",
                    "Q4_K_M",
                    "--all-files",
                ],
                {
                    "command": "pull",
                    "repo_id": "bartowski/Qwen3-8B-GGUF",
                    "quant": "Q4_K_M",
                    "all_files": True,
                },
            ),
            (
                [
                    "pull",
                    "bartowski/Qwen3-8B-GGUF",
                    "--file",
                    "Qwen3-8B-Q4_K_M.gguf",
                    "--file",
                    "mmproj-BF16.gguf",
                ],
                {
                    "command": "pull",
                    "repo_id": "bartowski/Qwen3-8B-GGUF",
                    "files": ["Qwen3-8B-Q4_K_M.gguf", "mmproj-BF16.gguf"],
                },
            ),
            (
                [
                    "run",
                    "bartowski/Qwen3-8B-GGUF:Q4_K_M",
                    "Hi",
                    "--no-mmproj",
                ],
                {
                    "command": "run",
                    "model_id": "bartowski/Qwen3-8B-GGUF:Q4_K_M",
                    "prompt": "Hi",
                    "quant": None,
                    "files": None,
                    "no_mmproj": True,
                },
            ),
            (
                [
                    "run",
                    "bartowski/Qwen3-8B-GGUF",
                    "Hi",
                    "--quant",
                    "Q4_K_M",
                    "--pull-file",
                    "Qwen3-8B-Q4_K_M.gguf",
                ],
                {
                    "command": "run",
                    "model_id": "bartowski/Qwen3-8B-GGUF",
                    "prompt": "Hi",
                    "quant": "Q4_K_M",
                    "files": ["Qwen3-8B-Q4_K_M.gguf"],
                },
            ),
            (
                [
                    "run",
                    "bartowski/Qwen3-8B-GGUF",
                    "Summarize",
                    "--file",
                    "doc.pdf",
                    "--pull-file",
                    "Qwen3-8B-Q4_K_M.gguf",
                ],
                {
                    "command": "run",
                    "model_id": "bartowski/Qwen3-8B-GGUF",
                    "prompt": "Summarize",
                    "file": ["doc.pdf"],
                    "files": ["Qwen3-8B-Q4_K_M.gguf"],
                },
            ),
        ],
    )
    def test_model_subcommand_argument_parsing(self, argv, expected_attrs):
        from omlx import cli

        captured = {}

        def _capture(args):
            captured["args"] = args
            return 0

        with (
            patch.object(sys, "argv", ["omlx", *argv]),
            patch("omlx.cli_models.ls_command", _capture),
            patch("omlx.cli_models.ps_command", _capture),
            patch("omlx.cli_models.pull_command", _capture),
            patch("omlx.cli_models.load_command", _capture),
            patch("omlx.cli_models.unload_command", _capture),
            patch("omlx.cli_models.rm_command", _capture),
            patch("omlx.cli_models.run_command", _capture),
            patch("omlx.cli_models.search_command", _capture),
            patch("omlx.cli_models.recommended_command", _capture),
            patch("omlx.cli_models.show_command", _capture),
        ):
            with pytest.raises(SystemExit) as exc:
                cli.main()
            assert exc.value.code == 0

        parsed = captured["args"]
        for key, val in expected_attrs.items():
            assert getattr(parsed, key) == val

    @pytest.mark.parametrize(
        ("extra_argv", "expected_thinking"),
        [
            ([], "auto"),
            (["--thinking", "auto"], "auto"),
            (["--thinking", "show"], "show"),
            (["--thinking", "hide"], "hide"),
            (["--thinking", "off"], "off"),
        ],
    )
    def test_run_thinking_argument_parsing(self, extra_argv, expected_thinking):
        from omlx import cli

        captured = {}

        def _capture(args):
            captured["args"] = args
            return 0

        argv = ["omlx", "run", "Qwen3-8B-4bit", "Hi", *extra_argv]
        with (
            patch.object(sys, "argv", argv),
            patch("omlx.cli_models.run_command", _capture),
        ):
            with pytest.raises(SystemExit) as exc:
                cli.main()
            assert exc.value.code == 0

        assert captured["args"].thinking == expected_thinking

    def test_run_subcommand_generation_flags(self):
        from omlx import cli

        captured = {}

        def _capture(args):
            captured["args"] = args
            return 0

        with (
            patch.object(sys, "argv", ["omlx", "run", "Qwen3-8B-4bit", "Hi"]),
            patch("omlx.cli_models.run_command", _capture),
            pytest.raises(SystemExit) as exc,
        ):
            cli.main()
        assert exc.value.code == 0
        assert captured["args"].temperature is None
        assert captured["args"].max_tokens is None
        assert captured["args"].verbose is False
        assert captured["args"].source == "hf"
        assert captured["args"].token == ""
        assert captured["args"].no_pull is False

        with (
            patch.object(
                sys,
                "argv",
                [
                    "omlx",
                    "run",
                    "Qwen3-8B-4bit",
                    "Hi",
                    "--temperature",
                    "0.2",
                    "--max-tokens",
                    "128",
                    "--verbose",
                    "--source",
                    "ms",
                    "--token",
                    "ms-secret",
                    "--no-pull",
                ],
            ),
            patch("omlx.cli_models.run_command", _capture),
            pytest.raises(SystemExit) as exc,
        ):
            cli.main()
        assert exc.value.code == 0
        assert captured["args"].temperature == pytest.approx(0.2)
        assert captured["args"].max_tokens == 128
        assert captured["args"].verbose is True
        assert captured["args"].source == "ms"
        assert captured["args"].token == "ms-secret"
        assert captured["args"].no_pull is True

        for flag, value in (
            ("--keep-alive", "0"),
            ("--keep-alive", "5m"),
            ("--keep-alive", "-1"),
            ("--keepalive", "1h30m"),
        ):
            with (
                patch.object(
                    sys,
                    "argv",
                    ["omlx", "run", "Qwen3-8B-4bit", "Hi", flag, value],
                ),
                patch("omlx.cli_models.run_command", _capture),
                pytest.raises(SystemExit) as exc,
            ):
                cli.main()
            assert exc.value.code == 0
            assert captured["args"].keep_alive == value

    def test_resolve_connection_precedence_and_tls_loopback(self, monkeypatch):
        from omlx.cli_models import resolve_connection

        monkeypatch.delenv("OMLX_HOST", raising=False)
        monkeypatch.delenv("OMLX_PORT", raising=False)
        monkeypatch.delenv("OMLX_API_KEY", raising=False)

        fake_settings = SimpleNamespace(
            server=SimpleNamespace(host="0.0.0.0,::1", port=8123),
            auth=SimpleNamespace(api_key="settings-key"),
            tls=SimpleNamespace(enabled=False),
        )
        with patch("omlx.cli_models.GlobalSettings.load", return_value=fake_settings):
            # Wildcard bind falls back to 127.0.0.1
            url, key = resolve_connection(SimpleNamespace(host=None, port=None, api_key=None))
            assert url == "http://127.0.0.1:8123"
            assert key == "settings-key"

            # Env vars override settings
            monkeypatch.setenv("OMLX_HOST", "::1")
            monkeypatch.setenv("OMLX_PORT", "9001")
            monkeypatch.setenv("OMLX_API_KEY", "env-key")
            url, key = resolve_connection(SimpleNamespace(host=None, port=None, api_key=None))
            assert url == "http://[::1]:9001"
            assert key == "env-key"

            # CLI args override env vars
            url, key = resolve_connection(
                SimpleNamespace(host="10.0.0.9", port=7777, api_key="cli-key")
            )
            assert url == "http://10.0.0.9:7777"
            assert key == "cli-key"

        # Local TLS enabled without explicit host forces loopback HTTP
        tls_settings = SimpleNamespace(
            server=SimpleNamespace(host="192.168.1.20", port=8000),
            auth=SimpleNamespace(api_key=""),
            tls=SimpleNamespace(enabled=True),
        )
        monkeypatch.delenv("OMLX_HOST", raising=False)
        monkeypatch.delenv("OMLX_PORT", raising=False)
        monkeypatch.delenv("OMLX_API_KEY", raising=False)
        with patch("omlx.cli_models.GlobalSettings.load", return_value=tls_settings):
            url, _ = resolve_connection(SimpleNamespace(host=None, port=None, api_key=None))
            assert url == "http://127.0.0.1:8000"
            # Explicit remote host is respected even if local TLS is enabled
            url, _ = resolve_connection(
                SimpleNamespace(host="192.168.1.99", port=8000, api_key=None)
            )
            assert url == "http://192.168.1.99:8000"

    def test_unreachable_server_prints_guidance_and_hides_api_key(self, capsys):
        from omlx.cli_models import ls_command

        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        unused_port = sock.getsockname()[1]
        sock.close()

        secret = "super-secret-token-xyz"
        args = SimpleNamespace(
            host="127.0.0.1", port=unused_port, api_key=secret, json=False
        )
        rc = ls_command(args)
        captured = capsys.readouterr()
        assert rc == 1
        assert "omlx start" in captured.err
        assert "omlx serve" in captured.err
        assert secret not in captured.out
        assert secret not in captured.err

    def test_run_subcommand_media_and_format_flags(self):
        from omlx import cli, cli_models

        captured = {}

        def _capture(args):
            captured["args"] = args
            return 0

        with (
            patch.object(sys, "argv", ["omlx", "run", "Qwen3-8B-4bit", "Hi"]),
            patch.object(cli_models, "run_command", _capture),
            pytest.raises(SystemExit) as exc,
        ):
            cli.main()
        assert exc.value.code == 0
        assert captured["args"].image is None
        assert captured["args"].file is None
        assert captured["args"].format is None
        assert captured["args"].schema is None

        with (
            patch.object(
                sys,
                "argv",
                [
                    "omlx",
                    "run",
                    "Qwen3-8B-4bit",
                    "Describe",
                    "--image",
                    "a.png",
                    "--image",
                    "b.jpg",
                    "--file",
                    "doc.pdf",
                    "--file",
                    "notes.md",
                    "--format",
                    "json",
                    "--schema",
                    "schema.json",
                ],
            ),
            patch.object(cli_models, "run_command", _capture),
            pytest.raises(SystemExit) as exc,
        ):
            cli.main()
        assert exc.value.code == 0
        assert captured["args"].image == ["a.png", "b.jpg"]
        assert captured["args"].file == ["doc.pdf", "notes.md"]
        assert captured["args"].format == "json"
        assert captured["args"].schema == "schema.json"

    def test_run_optional_model_resume_and_sampling_flags(self):
        from omlx import cli, cli_models

        captured = {}

        def _capture(args):
            captured["args"] = args
            return 0

        # No positional arguments (interactive picker launch)
        with (
            patch.object(sys, "argv", ["omlx", "run"]),
            patch.object(cli_models, "run_command", _capture),
            pytest.raises(SystemExit) as exc,
        ):
            cli.main()
        assert exc.value.code == 0
        assert captured["args"].model_id is None
        assert captured["args"].prompt is None
        assert captured["args"].resume is None
        assert captured["args"].top_p is None
        assert captured["args"].top_k is None
        assert captured["args"].min_p is None
        assert captured["args"].repetition_penalty is None
        assert captured["args"].presence_penalty is None
        assert captured["args"].frequency_penalty is None
        assert captured["args"].seed is None
        assert captured["args"].stop is None

        # --resume without model_id + all sampling flags
        with (
            patch.object(
                sys,
                "argv",
                [
                    "omlx",
                    "run",
                    "--resume",
                    "debug-plan",
                    "--top-p",
                    "0.9",
                    "--top-k",
                    "40",
                    "--min-p",
                    "0.05",
                    "--repetition-penalty",
                    "1.15",
                    "--presence-penalty",
                    "0.5",
                    "--frequency-penalty",
                    "-0.25",
                    "--seed",
                    "42",
                    "--stop",
                    "END",
                    "--stop",
                    "STOP",
                ],
            ),
            patch.object(cli_models, "run_command", _capture),
            pytest.raises(SystemExit) as exc,
        ):
            cli.main()
        assert exc.value.code == 0
        assert captured["args"].model_id is None
        assert captured["args"].resume == "debug-plan"
        assert captured["args"].top_p == pytest.approx(0.9)
        assert captured["args"].top_k == 40
        assert captured["args"].min_p == pytest.approx(0.05)
        assert captured["args"].repetition_penalty == pytest.approx(1.15)
        assert captured["args"].presence_penalty == pytest.approx(0.5)
        assert captured["args"].frequency_penalty == pytest.approx(-0.25)
        assert captured["args"].seed == 42
        assert captured["args"].stop == ["END", "STOP"]

    @pytest.mark.parametrize(
        "argv",
        [
            ["--help"],
            ["serve", "--help"],
            ["ls", "--help"],
            ["pull", "--help"],
            ["run", "--help"],
            ["status", "--help"],
        ],
    )
    def test_cli_help_startup_no_argument_conflict(self, argv, capsys):
        from omlx import cli

        with (
            patch.object(sys, "argv", ["omlx", *argv]),
            pytest.raises(SystemExit) as exc,
        ):
            cli.main()
        assert exc.value.code == 0
        out = capsys.readouterr().out
        if argv == ["run", "--help"]:
            assert "--file PATH" in out
            assert "--pull-file PATH" in out
        elif argv == ["pull", "--help"]:
            assert "--file PATH" in out

    def test_validate_pull_selectors_file_flag_messages(self):
        from omlx.cli_models import CLIError, _validate_pull_selectors

        # Default (omlx pull) references --file
        with pytest.raises(CLIError, match="--file path cannot be empty"):
            _validate_pull_selectors(
                source="hf",
                repo_quant=None,
                flag_quant=None,
                requested_files=["  "],
                all_files=False,
            )
        with pytest.raises(CLIError, match="Cannot combine --file with --quant"):
            _validate_pull_selectors(
                source="hf",
                repo_quant=None,
                flag_quant="Q4_K_M",
                requested_files=["model.gguf"],
                all_files=False,
            )
        with pytest.raises(CLIError, match="and --file are only supported"):
            _validate_pull_selectors(
                source="ms",
                repo_quant=None,
                flag_quant=None,
                requested_files=["model.gguf"],
                all_files=False,
            )

        # Auto-pull on omlx run references --pull-file
        with pytest.raises(CLIError, match="--pull-file path cannot be empty"):
            _validate_pull_selectors(
                source="hf",
                repo_quant=None,
                flag_quant=None,
                requested_files=["  "],
                all_files=False,
                file_flag="--pull-file",
            )
        with pytest.raises(CLIError, match="Cannot combine --pull-file with --quant"):
            _validate_pull_selectors(
                source="hf",
                repo_quant=None,
                flag_quant="Q4_K_M",
                requested_files=["model.gguf"],
                all_files=False,
                file_flag="--pull-file",
            )
        with pytest.raises(CLIError, match="and --pull-file are only supported"):
            _validate_pull_selectors(
                source="ms",
                repo_quant=None,
                flag_quant=None,
                requested_files=["model.gguf"],
                all_files=False,
                file_flag="--pull-file",
            )


class TestCLIModelCommandsEndToEnd:
    """End-to-end CLI model command tests against a local mock HTTP server."""

    @pytest.fixture
    def mock_server(self):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        state = {
            "api_key": "test-secret-key",
            "requests": [],
            "pull_polls": 0,
            "pull_status_sequence": [
                {
                    "task_id": "t-1",
                    "repo_id": "mlx-community/Qwen3-8B-4bit",
                    "status": "downloading",
                    "progress": 50.0,
                    "total_size": 1000,
                    "downloaded_size": 500,
                },
                {
                    "task_id": "t-1",
                    "repo_id": "mlx-community/Qwen3-8B-4bit",
                    "status": "completed",
                    "progress": 100.0,
                    "total_size": 1000,
                    "downloaded_size": 1000,
                },
            ],
            "unload_queued": False,
            "unload_all_response": {
                "status": "ok",
                "unloaded": ["model-idle"],
                "queued": ["model-busy"],
                "skipped": ["model-loading"],
                "message": "Unloaded 1: model-idle; Queued 1: model-busy; Skipped 1: model-loading",
            },
            "activity_models": None,
            "load_error": None,
            "cancelled_tasks": [],
            "deleted_models": [],
            "chat_chunks": ["Hello", " world!"],
            "chat_events": None,
            "chat_usage": None,
            "models": [
                {
                    "id": "Qwen3-8B-4bit",
                    "model_format": "mlx",
                    "config_model_type": "qwen3",
                    "model_context_length": 40960,
                    "source_type": "huggingface",
                    "source_repo_id": "mlx-community/Qwen3-8B-4bit",
                    "estimated_size": 4_500_000_000,
                    "estimated_size_formatted": "4.19GB",
                    "actual_size": 4_600_000_000,
                    "actual_size_formatted": "4.28GB",
                    "loaded": True,
                    "is_loading": False,
                    "pinned": False,
                },
                {
                    "id": "Llama-3-8B",
                    "model_format": "gguf",
                    "config_model_type": "llama",
                    "model_context_length": 8192,
                    "source_type": "local",
                    "source_repo_id": None,
                    "estimated_size": 5_000_000_000,
                    "estimated_size_formatted": "4.66GB",
                    "actual_size": 0,
                    "actual_size_formatted": None,
                    "loaded": False,
                    "is_loading": False,
                    "pinned": False,
                },
            ],
            "hf_search_models": [
                {
                    "repo_id": "mlx-community/Qwen3-8B-4bit",
                    "name": "mlx-community/Qwen3-8B-4bit",
                    "size": 4 * 1024**3,
                    "size_formatted": "4.00GB",
                    "params": 8_000_000_000,
                    "params_formatted": "8B",
                    "downloads": 12000,
                },
                {
                    "repo_id": "mlx-community/Qwen3-14B-8bit",
                    "name": "mlx-community/Qwen3-14B-8bit",
                    "size": 14 * 1024**3,
                    "size_formatted": "14.00GB",
                    "params": 14_000_000_000,
                    "params_formatted": "14B",
                    "downloads": 5000,
                },
                {
                    "repo_id": "mlx-community/Qwen3-72B-4bit",
                    "name": "mlx-community/Qwen3-72B-4bit",
                    "size": 40 * 1024**3,
                    "size_formatted": "40.00GB",
                    "params": 72_000_000_000,
                    "params_formatted": "72B",
                    "downloads": 2000,
                },
                {
                    "repo_id": "someone/Qwen3-GGUF",
                    "name": "someone/Qwen3-GGUF",
                    "size": 0,
                    "size_formatted": "",
                    "params": None,
                    "params_formatted": None,
                    "downloads": 300,
                },
            ],
            "ms_search_models": [
                {
                    "repo_id": "Qwen/Qwen3-8B-MLX",
                    "name": "Qwen3-8B-MLX",
                    "size": 4 * 1024**3,
                    "size_formatted": "4.00GB",
                    "params": 8_000_000_000,
                    "params_formatted": "8B",
                    "downloads": 8000,
                },
            ],
            "hf_recommendations": {
                "device": {"chip": "Apple M4 Max"},
                "memory": {
                    "total_bytes": 32 * 1024**3,
                    "static_ceiling_bytes": 16 * 1024**3,
                    "scenarios": {
                        "now": {
                            "ceiling_bytes": 16 * 1024**3,
                            "usable_bytes": 16 * 1024**3,
                        }
                    },
                },
                "sections": {
                    "best": [
                        {
                            "repo_id": "mlx-community/Qwen3-8B-4bit",
                            "name": "Qwen3-8B",
                            "quant_label": "oQ4e",
                            "download_bytes": 4_500_000_000,
                            "tokens_per_second": 92.4,
                            "max_context": 32768,
                        }
                    ],
                    "bigger": [],
                    "precise": [],
                    "faster": [
                        {
                            "repo_id": "mlx-community/Qwen3-4B-4bit",
                            "name": "Qwen3-4B",
                            "quant_label": "oQ4e",
                            "download_bytes": 2_200_000_000,
                            "tokens_per_second": 150.0,
                            "max_context": 32768,
                        }
                    ],
                    "unlock": [],
                },
                "disk": {
                    "model_dir": "/tmp/omlx-models",
                    "free_bytes": 120 * 1024**3,
                },
            },
            "ms_recommended": {
                "trending": [
                    {
                        "repo_id": "Qwen/Qwen3-8B-MLX",
                        "name": "Qwen3-8B-MLX",
                        "params_formatted": "8B",
                        "size": 4 * 1024**3,
                        "size_formatted": "4.00GB",
                        "downloads": 9500,
                    }
                ],
                "popular": [
                    {
                        "repo_id": "Qwen/Qwen2.5-7B-MLX",
                        "name": "Qwen2.5-7B-MLX",
                        "params_formatted": "7B",
                        "size": 3_800_000_000,
                        "size_formatted": "3.54GB",
                        "downloads": 25000,
                    }
                ],
            },
            "hf_model_info": {
                "repo_id": "mlx-community/Qwen3-8B-4bit",
                "name": "mlx-community/Qwen3-8B-4bit",
                "params": 8_000_000_000,
                "params_formatted": "8B",
                "size": 4_500_000_000,
                "size_formatted": "4.19GB",
                "download_all_size": 4_500_000_000,
                "disk_free": 120 * 1024**3,
                "pipeline_tag": "text-generation",
                "tags": ["mlx", "qwen3", "4bit"],
            },
            "ms_model_info": {
                "repo_id": "Qwen/Qwen3-8B-MLX",
                "name": "Qwen3-8B-MLX",
                "params": None,
                "params_formatted": None,
                "size": 4_200_000_000,
                "size_formatted": "3.91GB",
                "disk_free": 100 * 1024**3,
                "pipeline_tag": "text-generation",
                "tags": ["mlx", "modelscope"],
            },
            "hf_tokens_seen": [],
            "ms_tokens_seen": [],
            "health_loading": False,
        }

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def _send_json(self, code, payload):
                body = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _check_auth(self):
                expected = state["api_key"]
                if not expected:
                    return True
                if self.headers.get("Authorization") != f"Bearer {expected}":
                    self._send_json(401, {"detail": "Admin authentication required"})
                    return False
                return True

            def _read_json(self):
                length = int(self.headers.get("Content-Length", "0") or "0")
                if length <= 0:
                    return {}
                return json.loads(self.rfile.read(length).decode("utf-8"))

            def do_GET(self):
                state["requests"].append(("GET", self.path, self.headers.get("Authorization")))
                if self.path == "/health":
                    if state["health_loading"]:
                        self._send_json(503, {"status": "loading"})
                    else:
                        self._send_json(200, {"status": "ok"})
                    return
                if not self._check_auth():
                    return
                if self.path == "/admin/api/models":
                    self._send_json(200, {"models": list(state["models"])})
                    return
                if self.path == "/admin/api/activity":
                    models_payload = (
                        state["activity_models"]
                        if state["activity_models"] is not None
                        else [
                            {
                                "id": "Qwen3-8B-4bit",
                                "is_loading": False,
                                "actual_size_formatted": "4.28GB",
                                "estimated_size_formatted": "4.19GB",
                                "active_requests": 2,
                                "waiting_requests": 1,
                                "pinned": False,
                                "ttl_remaining_seconds": 299.4,
                                "generating": [
                                    {"request_id": "r1", "tokens_per_second": 42.5}
                                ],
                                "prefilling": [],
                            }
                        ]
                    )
                    self._send_json(
                        200,
                        {
                            "active_models": {
                                "models": models_payload,
                                "model_memory_used": 4 * 1024**3,
                                "model_memory_max": 16 * 1024**3,
                                "total_active_requests": 2,
                                "total_waiting_requests": 1,
                            }
                        },
                    )
                    return
                if self.path in ("/admin/api/hf/tasks", "/admin/api/ms/tasks"):
                    seq = state["pull_status_sequence"]
                    idx = min(state["pull_polls"], len(seq) - 1)
                    state["pull_polls"] += 1
                    task = seq[idx]
                    if (
                        task.get("status") == "completed"
                        and state.get("add_pulled_to_models")
                        and state.get("last_pull_repo_id")
                    ):
                        leaf = state["last_pull_repo_id"].rsplit("/", 1)[-1]
                        if not any(m.get("id") == leaf for m in state["models"]):
                            state["models"].append(
                                {
                                    "id": leaf,
                                    "model_format": "mlx",
                                    "loaded": False,
                                    "is_loading": False,
                                    "pinned": False,
                                }
                            )
                    self._send_json(200, {"tasks": [task]})
                    return
                if self.path.startswith("/admin/api/hf/search"):
                    models = list(state["hf_search_models"])
                    self._send_json(200, {"models": models, "total": len(models)})
                    return
                if self.path.startswith("/admin/api/ms/search"):
                    models = list(state["ms_search_models"])
                    self._send_json(200, {"models": models, "total": len(models)})
                    return
                if self.path == "/admin/api/hf/recommendations":
                    self._send_json(200, state["hf_recommendations"])
                    return
                if self.path == "/admin/api/ms/recommended":
                    self._send_json(200, state["ms_recommended"])
                    return
                if self.path.startswith("/admin/api/hf/model-info"):
                    state["hf_tokens_seen"].append(self.headers.get("x-hf-token"))
                    self._send_json(200, state["hf_model_info"])
                    return
                if self.path.startswith("/admin/api/ms/model-info"):
                    state["ms_tokens_seen"].append(self.headers.get("x-ms-token"))
                    self._send_json(200, state["ms_model_info"])
                    return
                self._send_json(404, {"detail": "Not found"})

            def do_POST(self):
                body = self._read_json()
                state["requests"].append(("POST", self.path, body))
                if not self._check_auth():
                    return
                if self.path in ("/admin/api/hf/download", "/admin/api/ms/download"):
                    state["last_pull_repo_id"] = body.get("repo_id") or body.get(
                        "model_id"
                    )
                    task = state["pull_status_sequence"][0]
                    self._send_json(200, {"success": True, "task": task})
                    return
                if self.path.startswith(("/admin/api/hf/cancel/", "/admin/api/ms/cancel/")):
                    task_id = self.path.rsplit("/", 1)[-1]
                    state["cancelled_tasks"].append(task_id)
                    self._send_json(200, {"success": True})
                    return
                if self.path.startswith("/admin/api/models/") and self.path.endswith("/load"):
                    if state["load_error"] is not None:
                        code, detail = state["load_error"]
                        self._send_json(code, {"detail": detail})
                        return
                    self._send_json(200, {"status": "ok", "message": "Loaded model"})
                    return
                if self.path == "/admin/api/models/unload-all":
                    self._send_json(200, state["unload_all_response"])
                    return
                if self.path.startswith("/admin/api/models/") and self.path.endswith("/unload"):
                    if state["unload_queued"]:
                        self._send_json(
                            202,
                            {"status": "unloading", "message": "Aborting active requests before unloading"},
                        )
                        return
                    self._send_json(200, {"status": "ok", "message": "Unloaded model"})
                    return
                if self.path == "/v1/chat/completions":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    self.wfile.write(b": keep-alive\n\n")
                    if state.get("chat_turns"):
                        events = state["chat_turns"].pop(0)
                    elif state.get("chat_events") is not None:
                        events = state["chat_events"]
                    else:
                        events = [
                            {"choices": [{"delta": {"content": chunk}}]}
                            for chunk in state.get("chat_chunks") or []
                        ]
                    for event in events:
                        self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
                    stream_opts = body.get("stream_options") or {}
                    chat_usage = state.get("chat_usage")
                    if stream_opts.get("include_usage") and chat_usage is not None:
                        usage_event = {"choices": [], "usage": chat_usage}
                        self.wfile.write(
                            f"data: {json.dumps(usage_event)}\n\n".encode()
                        )
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return
                self._send_json(404, {"detail": "Not found"})

            def do_DELETE(self):
                state["requests"].append(("DELETE", self.path, self.headers.get("Authorization")))
                if not self._check_auth():
                    return
                if self.path.startswith("/admin/api/hf/models/"):
                    model_name = self.path.split("/admin/api/hf/models/", 1)[1]
                    state["deleted_models"].append(model_name)
                    self._send_json(200, {"success": True, "message": f"Model '{model_name}' deleted"})
                    return
                self._send_json(404, {"detail": "Model not found"})

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield port, state
        finally:
            server.shutdown()
            server.server_close()

    def test_ls_table_and_json(self, mock_server, capsys):
        from omlx.cli_models import ls_command

        port, _ = mock_server
        args = SimpleNamespace(host="127.0.0.1", port=port, api_key="test-secret-key", json=False)
        assert ls_command(args) == 0
        out = capsys.readouterr().out
        assert "Qwen3-8B-4bit" in out
        assert "4.28GB" in out
        assert "loaded" in out
        assert "Llama-3-8B" in out
        assert "unloaded" in out

        args_json = SimpleNamespace(host="127.0.0.1", port=port, api_key="test-secret-key", json=True)
        assert ls_command(args_json) == 0
        parsed = json.loads(capsys.readouterr().out)
        assert len(parsed["models"]) == 2
        assert parsed["models"][0]["id"] == "Qwen3-8B-4bit"

    def test_ls_succeeds_when_health_reports_loading_503(self, mock_server, capsys):
        from omlx.cli_models import CLIModelClient, ls_command

        port, state = mock_server
        state["health_loading"] = True

        client = CLIModelClient(f"http://127.0.0.1:{port}", api_key="test-secret-key")
        assert client.check_health() == {"status": "loading"}

        args = SimpleNamespace(host="127.0.0.1", port=port, api_key="test-secret-key", json=False)
        assert ls_command(args) == 0
        out = capsys.readouterr().out
        assert "Qwen3-8B-4bit" in out
        assert "Llama-3-8B" in out

    def test_ps_table_and_json(self, mock_server, capsys):
        from omlx.cli_models import ps_command

        port, _ = mock_server
        args = SimpleNamespace(host="127.0.0.1", port=port, api_key="test-secret-key", json=False)
        assert ps_command(args) == 0
        out = capsys.readouterr().out
        assert "Qwen3-8B-4bit" in out
        assert "4.00GB / 16.00GB" in out
        assert "Active requests: 2" in out

        args_json = SimpleNamespace(host="127.0.0.1", port=port, api_key="test-secret-key", json=True)
        assert ps_command(args_json) == 0
        parsed = json.loads(capsys.readouterr().out)
        assert parsed["active_models"]["total_active_requests"] == 2

    def test_ls_and_ps_empty_states_and_json(self, mock_server, capsys):
        from omlx.cli_models import ls_command, ps_command

        port, state = mock_server
        state["models"] = []
        state["activity_models"] = []

        ls_args = SimpleNamespace(
            host="127.0.0.1", port=port, api_key="test-secret-key", json=False
        )
        assert ls_command(ls_args) == 0
        ls_out = capsys.readouterr().out
        assert "No models found." in ls_out
        assert "omlx recommended" in ls_out
        assert "omlx pull <repo_id>" in ls_out

        ls_json_args = SimpleNamespace(
            host="127.0.0.1", port=port, api_key="test-secret-key", json=True
        )
        assert ls_command(ls_json_args) == 0
        assert json.loads(capsys.readouterr().out) == {"models": []}

        ps_args = SimpleNamespace(
            host="127.0.0.1", port=port, api_key="test-secret-key", json=False
        )
        assert ps_command(ps_args) == 0
        ps_out = capsys.readouterr().out
        assert "No models currently loaded." in ps_out
        assert "omlx ls" in ps_out
        assert "omlx run <model_id>" in ps_out

        ps_json_args = SimpleNamespace(
            host="127.0.0.1", port=port, api_key="test-secret-key", json=True
        )
        assert ps_command(ps_json_args) == 0
        ps_parsed = json.loads(capsys.readouterr().out)
        assert ps_parsed["active_models"]["models"] == []

    def test_load_unload_url_encoding_and_error_codes(self, mock_server, capsys):
        from omlx.cli_models import load_command, unload_command

        port, state = mock_server
        # URL encoding of slash in model_id
        args = SimpleNamespace(host="127.0.0.1", port=port, api_key="test-secret-key", model_id="org/my model")
        assert load_command(args) == 0
        assert ("POST", "/admin/api/models/org%2Fmy%20model/load", {}) in state["requests"]

        # 507 Insufficient memory
        state["load_error"] = (507, "Model too large for ceiling")
        assert load_command(args) == 1
        err = capsys.readouterr().err
        assert "507" in err
        assert "Model too large" in err

        # 401 Auth error never leaks API key
        wrong_key = "wrong-secret-999"
        bad_auth_args = SimpleNamespace(host="127.0.0.1", port=port, api_key=wrong_key, model_id="m")
        assert load_command(bad_auth_args) == 1
        err = capsys.readouterr().err
        assert "401" in err
        assert wrong_key not in err

        # 202 Queued unload returns 0 with message
        state["unload_queued"] = True
        assert unload_command(args) == 0
        assert "Aborting active requests" in capsys.readouterr().out

    def test_raise_for_http_error_distinguishes_unconfigured_server_from_invalid_key(
        self,
    ):
        from omlx.cli_models import CLIError, _raise_for_http_error

        unconfigured_resp = MagicMock()
        unconfigured_resp.status_code = 401
        unconfigured_resp.json.return_value = {
            "detail": "No server API key is configured"
        }
        with pytest.raises(CLIError) as exc_unconfigured:
            _raise_for_http_error(unconfigured_resp)
        msg_unconfigured = str(exc_unconfigured.value)
        assert "No server API key is configured" in msg_unconfigured
        assert "Remove --api-key / unset OMLX_API_KEY" in msg_unconfigured
        assert "Pass --api-key or set OMLX_API_KEY." not in msg_unconfigured

        invalid_key_resp = MagicMock()
        invalid_key_resp.status_code = 401
        invalid_key_resp.json.return_value = {"detail": "Invalid API key"}
        with pytest.raises(CLIError) as exc_invalid:
            _raise_for_http_error(invalid_key_resp)
        msg_invalid = str(exc_invalid.value)
        assert "Invalid API key" in msg_invalid
        assert "Check the value passed to --api-key or OMLX_API_KEY" in msg_invalid
        assert "omit it if the server has no API key configured" in msg_invalid

    def test_load_overrides_payload_and_validation(self, mock_server, capsys):
        from omlx.cli_models import load_command

        port, state = mock_server
        args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id="Qwen3-8B-4bit",
            context_length=8192,
            ttl=300,
            kv_bits=4.0,
            pin=True,
        )
        assert load_command(args) == 0
        assert (
            "POST",
            "/admin/api/models/Qwen3-8B-4bit/load",
            {
                "max_context_window": 8192,
                "ttl_seconds": 300,
                "turboquant_kv_bits": 4,
                "is_pinned": True,
            },
        ) in state["requests"]

        # Fractional kv_bits and --no-pin
        args_frac = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id="Qwen3-8B-4bit",
            context_length=None,
            ttl=0,
            kv_bits=2.5,
            pin=False,
        )
        assert load_command(args_frac) == 0
        assert (
            "POST",
            "/admin/api/models/Qwen3-8B-4bit/load",
            {
                "ttl_seconds": 0,
                "turboquant_kv_bits": 2.5,
                "is_pinned": False,
            },
        ) in state["requests"]

        # Invalid client-side bounds
        bad_ctx = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id="Qwen3-8B-4bit",
            context_length=0,
            ttl=None,
            kv_bits=None,
            pin=None,
        )
        assert load_command(bad_ctx) == 1
        assert "positive integer" in capsys.readouterr().err

        bad_ttl = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id="Qwen3-8B-4bit",
            context_length=None,
            ttl=-5,
            kv_bits=None,
            pin=None,
        )
        assert load_command(bad_ttl) == 1
        assert "non-negative integer" in capsys.readouterr().err

        bad_kv = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id="Qwen3-8B-4bit",
            context_length=None,
            ttl=None,
            kv_bits=float("nan"),
            pin=None,
        )
        assert load_command(bad_kv) == 1
        assert "finite" in capsys.readouterr().err

    def test_unload_all_and_usage_errors(self, mock_server, capsys):
        from omlx.cli_models import unload_command

        port, state = mock_server

        # Both model_id and --all rejected with exit code 2
        both = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id="Qwen3-8B-4bit",
            unload_all=True,
        )
        assert unload_command(both) == 2
        assert "Cannot specify both" in capsys.readouterr().err

        # Neither model_id nor --all rejected with exit code 2
        neither = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id=None,
            unload_all=False,
        )
        assert unload_command(neither) == 2
        assert "Specify a model_id or pass --all" in capsys.readouterr().err

        # Bulk unload prints per-model outcomes
        bulk = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id=None,
            unload_all=True,
        )
        assert unload_command(bulk) == 0
        out = capsys.readouterr().out
        assert ("POST", "/admin/api/models/unload-all", {}) in state["requests"]
        assert "Unloaded (1): model-idle" in out
        assert "Queued (1): model-busy" in out
        assert "Skipped (1): model-loading" in out

        # Empty server exits 0 with friendly message
        state["unload_all_response"] = {
            "status": "ok",
            "unloaded": [],
            "queued": [],
            "skipped": [],
            "message": "No models currently loaded.",
        }
        assert unload_command(bulk) == 0
        assert "No models currently loaded." in capsys.readouterr().out

    def test_ps_columns_ttl_pin_and_speed(self, mock_server, capsys):
        from omlx.cli_models import ps_command

        port, state = mock_server
        state["activity_models"] = [
            {
                "id": "model-gen",
                "is_loading": False,
                "actual_size_formatted": "4.28GB",
                "active_requests": 1,
                "waiting_requests": 0,
                "pinned": False,
                "ttl_remaining_seconds": 299.2,
                "generating": [{"request_id": "g1", "tokens_per_second": 42.5}],
                "prefilling": [],
            },
            {
                "id": "model-pin",
                "is_loading": False,
                "actual_size_formatted": "8.00GB",
                "active_requests": 1,
                "waiting_requests": 0,
                "pinned": True,
                "ttl_remaining_seconds": 600.0,
                "generating": [],
                "prefilling": [{"request_id": "p1", "speed": 1200.0}],
            },
            {
                "id": "model-idle",
                "is_loading": False,
                "actual_size_formatted": "2.00GB",
                "active_requests": 0,
                "waiting_requests": 0,
                "pinned": False,
                "ttl_remaining_seconds": None,
                "generating": [],
                "prefilling": [],
            },
        ]
        args = SimpleNamespace(
            host="127.0.0.1", port=port, api_key="test-secret-key", json=False
        )
        assert ps_command(args) == 0
        out = capsys.readouterr().out
        for header in (
            "ID",
            "STATE",
            "MEMORY",
            "ACTIVE",
            "WAITING",
            "TTL",
            "PIN",
            "SPEED",
        ):
            assert header in out
        assert "4m 59s" in out
        assert "42.5 tok/s" in out
        assert "yes" in out
        assert "1200.0 tok/s" in out
        lines = {line.split()[0]: line for line in out.splitlines() if line.strip()}
        assert "4m 59s" in lines["model-gen"]
        assert "yes" in lines["model-pin"]
        assert "1200.0 tok/s" in lines["model-pin"]
        assert "600" not in lines["model-pin"]
        assert (
            lines["model-idle"].endswith("-        -      -")
            or " - " in lines["model-idle"]
        )

        # --json preserves exact server schema
        args_json = SimpleNamespace(
            host="127.0.0.1", port=port, api_key="test-secret-key", json=True
        )
        assert ps_command(args_json) == 0
        parsed = json.loads(capsys.readouterr().out)
        assert [m["id"] for m in parsed["active_models"]["models"]] == [
            "model-gen",
            "model-pin",
            "model-idle",
        ]

    def test_load_rejects_conflicting_pin_flags(self):
        from omlx import cli

        with patch.object(sys, "argv", ["omlx", "load", "m", "--pin", "--no-pin"]):
            with pytest.raises(SystemExit) as exc:
                cli.main()
            assert exc.value.code == 2

    def test_pull_hf_and_ms_and_ctrl_c_cancel(self, mock_server, capsys):
        from omlx.cli_models import pull_command

        port, state = mock_server
        args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            repo_id="mlx-community/Qwen3-8B-4bit",
            source="hf",
            token="",
        )
        assert pull_command(args, poll_interval=0.0) == 0
        assert "Successfully pulled mlx-community/Qwen3-8B-4bit" in capsys.readouterr().out

        # ModelScope source uses /admin/api/ms/download with model_id payload
        state["pull_polls"] = 0
        ms_args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            repo_id="Qwen/Qwen3-8B",
            source="ms",
            token="",
        )
        assert pull_command(ms_args, poll_interval=0.0) == 0
        assert ("POST", "/admin/api/ms/download", {"model_id": "Qwen/Qwen3-8B"}) in state["requests"]

        # Ctrl+C cancels download task
        state["pull_polls"] = 0
        state["pull_status_sequence"] = [
            {"task_id": "t-cancel", "repo_id": "mlx-community/Qwen3-8B-4bit", "status": "downloading", "progress": 10.0, "total_size": 1000, "downloaded_size": 100},
        ]
        with patch("omlx.cli_models.time.sleep", side_effect=KeyboardInterrupt):
            rc = pull_command(args, poll_interval=0.1)
        assert rc == 130
        assert "t-cancel" in state["cancelled_tasks"]
        assert "cancelled" in capsys.readouterr().err.lower()

    def test_rm_confirmation_and_yes_flag(self, mock_server, capsys):
        from omlx.cli_models import rm_command

        port, state = mock_server
        args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id="Qwen3-8B-4bit",
            yes=False,
        )

        # Non-TTY stdin without --yes fails fast with exit code 1 and --yes hint on stderr
        with (
            patch("omlx.cli_models.sys.stdin.isatty", return_value=False),
            patch(
                "builtins.input",
                side_effect=AssertionError("should not prompt in non-TTY"),
            ),
        ):
            assert rm_command(args) == 1
        assert state["deleted_models"] == []
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "omlx rm Qwen3-8B-4bit --yes" in captured.err

        # Interactive TTY declined confirmation does not delete and returns 0
        with (
            patch("omlx.cli_models.sys.stdin.isatty", return_value=True),
            patch("builtins.input", return_value="n"),
        ):
            assert rm_command(args) == 0
        assert state["deleted_models"] == []
        assert "Aborted" in capsys.readouterr().out

        # Interactive TTY Ctrl+C cancels cleanly with exit code 0
        with (
            patch("omlx.cli_models.sys.stdin.isatty", return_value=True),
            patch("builtins.input", side_effect=KeyboardInterrupt),
        ):
            assert rm_command(args) == 0
        assert state["deleted_models"] == []
        assert "Aborted" in capsys.readouterr().out

        # --yes bypasses prompt (even on non-TTY) and deletes
        args_yes = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id="Qwen3-8B-4bit",
            yes=True,
        )
        with patch("omlx.cli_models.sys.stdin.isatty", return_value=False):
            assert rm_command(args_yes) == 0
        assert state["deleted_models"] == ["Qwen3-8B-4bit"]

    def test_run_one_shot_and_interactive_repl(self, mock_server, capsys):
        from omlx.cli_models import run_command

        port, state = mock_server
        # One-shot mode
        args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id="Qwen3-8B-4bit",
            prompt="Say hi",
            system="You are helpful",
        )
        with patch.object(sys.stdin, "isatty", return_value=True):
            assert run_command(args) == 0
        assert capsys.readouterr().out == "Hello world!\n"
        chat_posts = [r[2] for r in state["requests"] if r[1] == "/v1/chat/completions"]
        assert chat_posts[-1]["messages"] == [
            {"role": "system", "content": "You are helpful"},
            {"role": "user", "content": "Say hi"},
        ]

        # Interactive REPL mode with /clear and /exit
        repl_args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id="Qwen3-8B-4bit",
            prompt=None,
            system=None,
        )
        inputs = iter(["first turn", "/clear", "second turn", "/exit"])
        with (
            patch.object(sys.stdin, "isatty", return_value=True),
            patch("builtins.input", side_effect=lambda _: next(inputs)),
        ):
            assert run_command(repl_args) == 0
        out = capsys.readouterr().out
        assert "Conversation cleared." in out
        chat_posts = [r[2] for r in state["requests"] if r[1] == "/v1/chat/completions"]
        # After /clear, second turn should not include first turn history
        assert chat_posts[-1]["messages"] == [{"role": "user", "content": "second turn"}]

        # Piped stdin runs one-shot without interactive prompt
        import io

        piped_args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id="Qwen3-8B-4bit",
            prompt=None,
            system=None,
        )
        fake_stdin = io.StringIO("summarize this piped input\n")
        fake_stdin.isatty = lambda: False
        with patch.object(sys, "stdin", fake_stdin):
            assert run_command(piped_args) == 0
        assert capsys.readouterr().out == "Hello world!\n"
        chat_posts = [r[2] for r in state["requests"] if r[1] == "/v1/chat/completions"]
        assert chat_posts[-1]["messages"] == [
            {"role": "user", "content": "summarize this piped input"}
        ]

    def test_run_one_shot_sse_error_exits_nonzero_with_details(
        self, mock_server, capsys, monkeypatch
    ):
        from omlx.cli_models import run_command

        monkeypatch.delenv("NO_COLOR", raising=False)
        port, state = mock_server
        state["chat_events"] = [
            {"choices": [{"delta": {"reasoning_content": "Thinking..."}}]},
            {"choices": [{"delta": {"content": "Partial"}}]},
            {
                "type": "error",
                "error": {
                    "message": "Prefill exceeds memory limit",
                    "type": "invalid_request_error",
                    "param": None,
                    "code": "prefill_memory_exceeded",
                    "omlx_code": "prefill_memory_exceeded",
                    "estimated_bytes": 12 * 1024**3,
                    "limit_bytes": 8 * 1024**3,
                },
            },
        ]
        args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id="Qwen3-8B-4bit",
            prompt="Large prompt",
            system=None,
            thinking="auto",
        )
        with (
            patch.object(sys.stdin, "isatty", return_value=True),
            patch.object(sys.stderr, "isatty", return_value=True),
        ):
            assert run_command(args) == 1

        captured = capsys.readouterr()
        assert captured.out == "Partial\n"
        assert "Prefill exceeds memory limit" in captured.err
        assert "prefill_memory_exceeded" in captured.err
        assert "12.00GB" in captured.err
        assert "8.00GB" in captured.err
        assert "\x1b[0m\nError:" in captured.err

        # SSE error arriving mid-reasoning (before any content) resets dim and adds newline
        state["chat_events"] = [
            {"choices": [{"delta": {"reasoning_content": "Still thinking"}}]},
            {
                "error": {
                    "message": "Generation failed",
                    "type": "server_error",
                    "code": "runtime_failure",
                }
            },
        ]
        with (
            patch.object(sys.stdin, "isatty", return_value=True),
            patch.object(sys.stderr, "isatty", return_value=True),
        ):
            assert run_command(args) == 1
        captured = capsys.readouterr()
        assert captured.out == ""
        assert captured.err.startswith(
            "\x1b[2mStill thinking\x1b[0m\nError: Generation failed (runtime_failure)\n"
        )

    def test_run_repl_sse_error_rolls_back_failed_turn(self, mock_server, capsys):
        from omlx.cli_models import run_command

        port, state = mock_server
        state["chat_turns"] = [
            [
                {
                    "error": {
                        "message": "Prefill exceeds memory ceiling",
                        "omlx_code": "prefill_memory_exceeded",
                    }
                }
            ],
            [{"choices": [{"delta": {"content": "Recovered!"}}]}],
        ]
        repl_args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id="Qwen3-8B-4bit",
            prompt=None,
            system=None,
            thinking="auto",
        )
        inputs = iter(["failing prompt", "second prompt", "/exit"])
        with (
            patch.object(sys.stdin, "isatty", return_value=True),
            patch.object(sys.stderr, "isatty", return_value=False),
            patch("builtins.input", side_effect=lambda _: next(inputs)),
        ):
            assert run_command(repl_args) == 0

        captured = capsys.readouterr()
        assert "Prefill exceeds memory ceiling" in captured.err
        assert "prefill_memory_exceeded" in captured.err
        assert "Recovered!\n" in captured.out
        chat_posts = [r[2] for r in state["requests"] if r[1] == "/v1/chat/completions"]
        assert len(chat_posts) == 2
        assert chat_posts[1]["messages"] == [
            {"role": "user", "content": "second prompt"}
        ]

    def test_run_mid_stream_disconnect_converts_to_cli_error(
        self, mock_server, capsys, monkeypatch
    ):
        import requests as req_mod

        from omlx.cli_models import run_command

        monkeypatch.delenv("NO_COLOR", raising=False)
        port, _ = mock_server

        class _BrokenStreamResponse:
            status_code = 200

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def iter_lines(self, decode_unicode=True):
                yield f"data: {json.dumps({'choices': [{'delta': {'reasoning_content': 'step'}}]})}"
                yield f"data: {json.dumps({'choices': [{'delta': {'content': 'Halfway'}}]})}"
                raise req_mod.ConnectionError("peer reset connection")

        args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id="Qwen3-8B-4bit",
            prompt="Hi",
            system=None,
            thinking="auto",
        )
        with (
            patch.object(sys.stdin, "isatty", return_value=True),
            patch.object(sys.stderr, "isatty", return_value=True),
            patch(
                "omlx.cli_models.requests.post", return_value=_BrokenStreamResponse()
            ),
        ):
            assert run_command(args) == 1

        captured = capsys.readouterr()
        assert captured.out == "Halfway\n"
        assert "Stream interrupted" in captured.err
        assert "peer reset connection" in captured.err
        assert "Traceback" not in captured.err

    def test_run_reasoning_modes_and_repl_history(
        self, mock_server, capsys, monkeypatch
    ):
        from omlx.cli_models import run_command

        port, state = mock_server
        state["chat_events"] = [
            {"choices": [{"delta": {"reasoning_content": "Let me "}}]},
            {"choices": [{"delta": {"reasoning_content": "think."}}]},
            {"choices": [{"delta": {"content": "Final "}}]},
            {"choices": [{"delta": {"content": "answer"}}]},
        ]

        def _make_args(thinking: str, prompt: str | None = "Hi"):
            return SimpleNamespace(
                host="127.0.0.1",
                port=port,
                api_key="test-secret-key",
                model_id="Qwen3-8B-4bit",
                prompt=prompt,
                system=None,
                thinking=thinking,
            )

        # auto + TTY: dimmed reasoning on stderr, clean answer on stdout
        monkeypatch.delenv("NO_COLOR", raising=False)
        with (
            patch.object(sys.stdin, "isatty", return_value=True),
            patch.object(sys.stderr, "isatty", return_value=True),
        ):
            assert run_command(_make_args("auto")) == 0
        captured = capsys.readouterr()
        assert captured.out == "Final answer\n"
        assert captured.err == "\x1b[2mLet me think.\x1b[0m\n"

        # auto + TTY + NO_COLOR: plain reasoning on stderr without ANSI escapes
        monkeypatch.setenv("NO_COLOR", "1")
        with (
            patch.object(sys.stdin, "isatty", return_value=True),
            patch.object(sys.stderr, "isatty", return_value=True),
        ):
            assert run_command(_make_args("auto")) == 0
        captured = capsys.readouterr()
        assert captured.out == "Final answer\n"
        assert captured.err == "Let me think.\n"
        assert "\x1b[" not in captured.err
        monkeypatch.delenv("NO_COLOR", raising=False)

        # auto + non-TTY: suppresses reasoning on stderr
        with (
            patch.object(sys.stdin, "isatty", return_value=True),
            patch.object(sys.stderr, "isatty", return_value=False),
        ):
            assert run_command(_make_args("auto")) == 0
        captured = capsys.readouterr()
        assert captured.out == "Final answer\n"
        assert captured.err == ""

        # show + TTY: dimmed reasoning on stderr
        with (
            patch.object(sys.stdin, "isatty", return_value=True),
            patch.object(sys.stderr, "isatty", return_value=True),
        ):
            assert run_command(_make_args("show")) == 0
        captured = capsys.readouterr()
        assert captured.out == "Final answer\n"
        assert captured.err == "\x1b[2mLet me think.\x1b[0m\n"

        # show + non-TTY: plain reasoning on stderr without ANSI escapes
        with (
            patch.object(sys.stdin, "isatty", return_value=True),
            patch.object(sys.stderr, "isatty", return_value=False),
        ):
            assert run_command(_make_args("show")) == 0
        captured = capsys.readouterr()
        assert captured.out == "Final answer\n"
        assert captured.err == "Let me think.\n"
        assert "\x1b[" not in captured.err

        # hide + TTY: shows and clears single-line Thinking... without ANSI codes
        with (
            patch.object(sys.stdin, "isatty", return_value=True),
            patch.object(sys.stderr, "isatty", return_value=True),
        ):
            assert run_command(_make_args("hide")) == 0
        captured = capsys.readouterr()
        assert captured.out == "Final answer\n"
        assert captured.err == "Thinking...\r           \r"
        assert "\x1b[" not in captured.err
        chat_posts = [r[2] for r in state["requests"] if r[1] == "/v1/chat/completions"]
        assert "enable_thinking" not in chat_posts[-1]

        # hide + non-TTY: silent stderr
        with (
            patch.object(sys.stdin, "isatty", return_value=True),
            patch.object(sys.stderr, "isatty", return_value=False),
        ):
            assert run_command(_make_args("hide")) == 0
        captured = capsys.readouterr()
        assert captured.out == "Final answer\n"
        assert captured.err == ""

        # off: sends enable_thinking=False and suppresses reasoning tokens
        with (
            patch.object(sys.stdin, "isatty", return_value=True),
            patch.object(sys.stderr, "isatty", return_value=True),
        ):
            assert run_command(_make_args("off")) == 0
        captured = capsys.readouterr()
        assert captured.out == "Final answer\n"
        assert captured.err == ""
        chat_posts = [r[2] for r in state["requests"] if r[1] == "/v1/chat/completions"]
        assert chat_posts[-1]["enable_thinking"] is False

        # REPL history stores only delta.content, never delta.reasoning_content
        inputs = iter(["turn one", "turn two", "/exit"])
        with (
            patch.object(sys.stdin, "isatty", return_value=True),
            patch.object(sys.stderr, "isatty", return_value=True),
            patch("builtins.input", side_effect=lambda _: next(inputs)),
        ):
            assert run_command(_make_args("auto", prompt=None)) == 0
        capsys.readouterr()
        chat_posts = [r[2] for r in state["requests"] if r[1] == "/v1/chat/completions"]
        assert chat_posts[-1]["messages"] == [
            {"role": "user", "content": "turn one"},
            {"role": "assistant", "content": "Final answer"},
            {"role": "user", "content": "turn two"},
        ]

    def test_run_forwards_sampling_and_verbose_usage_stats(self, mock_server, capsys):
        from omlx.cli_models import run_command

        port, state = mock_server
        state["chat_usage"] = {
            "prompt_tokens": 25,
            "completion_tokens": 42,
            "total_tokens": 67,
            "completion_tokens_details": {"reasoning_tokens": 12},
            "total_time": 1.35,
            "prompt_tokens_per_second": 208.33,
            "generation_tokens_per_second": 34.15,
        }
        args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id="Qwen3-8B-4bit",
            prompt="Hello!",
            system=None,
            thinking="off",
            temperature=0.2,
            max_tokens=128,
            verbose=True,
        )
        with (
            patch.object(sys.stdin, "isatty", return_value=True),
            patch.object(sys.stdout, "isatty", return_value=False),
            patch.object(sys.stderr, "isatty", return_value=False),
        ):
            assert run_command(args) == 0

        captured = capsys.readouterr()
        assert captured.out == "Hello world!\n"
        assert "total time:        1.35s" in captured.err
        assert "prompt tokens:     25 (208.33 tokens/s)" in captured.err
        assert "completion tokens: 42 (12 reasoning, 34.15 tokens/s)" in captured.err

        chat_posts = [r[2] for r in state["requests"] if r[1] == "/v1/chat/completions"]
        assert chat_posts[-1]["enable_thinking"] is False
        assert chat_posts[-1]["temperature"] == 0.2
        assert chat_posts[-1]["max_tokens"] == 128
        assert chat_posts[-1]["stream_options"] == {"include_usage": True}

        # Non-positive --max-tokens fails validation before hitting the server
        bad_args = SimpleNamespace(**{**vars(args), "max_tokens": 0})
        assert run_command(bad_args) == 1
        assert "--max-tokens" in capsys.readouterr().err

    def test_run_repl_set_commands_help_and_history_omits_reasoning(
        self, mock_server, capsys
    ):
        from omlx.cli_models import run_command

        port, state = mock_server
        state["chat_events"] = [
            {"choices": [{"delta": {"reasoning_content": "secret chain of thought"}}]},
            {"choices": [{"delta": {"content": "clean answer"}}]},
        ]
        state["chat_usage"] = {
            "prompt_tokens": 10,
            "completion_tokens": 20,
            "total_time": 0.5,
            "generation_tokens_per_second": 40.0,
        }
        repl_args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id="Qwen3-8B-4bit",
            prompt=None,
            system=None,
            thinking="auto",
            temperature=None,
            max_tokens=None,
            verbose=False,
        )
        inputs = iter(
            [
                "/help",
                "turn one",
                "/set verbose",
                "turn two",
                "/set verbose",
                "turn three",
                "/exit",
            ]
        )
        with (
            patch.object(sys.stdin, "isatty", return_value=True),
            patch.object(sys.stdout, "isatty", return_value=False),
            patch.object(sys.stderr, "isatty", return_value=False),
            patch("builtins.input", side_effect=lambda _: next(inputs)),
        ):
            assert run_command(repl_args) == 0

        captured = capsys.readouterr()
        assert "/set verbose" in captured.out
        assert "Verbose stats enabled." in captured.out
        assert "Verbose stats disabled." in captured.out
        assert "40.00 tokens/s" in captured.err

        chat_posts = [r[2] for r in state["requests"] if r[1] == "/v1/chat/completions"]
        assert len(chat_posts) == 3

        # Turn 1: defaults
        assert "enable_thinking" not in chat_posts[0]
        assert "stream_options" not in chat_posts[0]

        # Turn 2: /set verbose, history has only clean delta.content
        assert chat_posts[1]["stream_options"] == {"include_usage": True}
        assert chat_posts[1]["messages"] == [
            {"role": "user", "content": "turn one"},
            {"role": "assistant", "content": "clean answer"},
            {"role": "user", "content": "turn two"},
        ]

        # Turn 3: /set verbose toggled off
        assert "stream_options" not in chat_posts[2]
        assert all(
            "secret chain of thought" not in msg["content"]
            for msg in chat_posts[2]["messages"]
        )

    def test_ls_detailed_flag(self, mock_server, capsys):
        from omlx.cli_models import ls_command

        port, _ = mock_server
        # Default output remains 4 columns without --detailed
        default_args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            json=False,
            detailed=False,
        )
        assert ls_command(default_args) == 0
        default_out = capsys.readouterr().out
        header_line = default_out.splitlines()[0]
        assert header_line.split() == ["ID", "FORMAT", "SIZE", "STATE"]

        # --detailed adds ARCHITECTURE, CONTEXT, and SOURCE
        detailed_args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            json=False,
            detailed=True,
        )
        assert ls_command(detailed_args) == 0
        out = capsys.readouterr().out
        assert out.splitlines()[0].split() == [
            "ID",
            "FORMAT",
            "ARCHITECTURE",
            "CONTEXT",
            "SIZE",
            "STATE",
            "SOURCE",
        ]
        assert "qwen3" in out
        assert "40960" in out
        assert "mlx-community/Qwen3-8B-4bit" in out
        assert "llama" in out
        assert "8192" in out
        assert "local" in out

    def test_search_hf_and_ms_table_fit_and_json(self, mock_server, capsys):
        from omlx.cli_models import search_command

        port, state = mock_server
        args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            query="qwen3",
            source="hf",
            format="mlx",
            sort="trending",
            limit=10,
            json=False,
        )
        assert search_command(args) == 0
        out = capsys.readouterr().out
        assert out.splitlines()[0].split() == ["ID", "FORMAT", "PARAMS", "SIZE", "FIT"]
        assert "mlx-community/Qwen3-8B-4bit" in out
        assert "fits" in out
        assert "tight" in out
        assert "too large" in out
        assert "unknown" in out

        # JSON output includes memory_fit and memory_ceiling_bytes
        json_args = SimpleNamespace(**{**vars(args), "json": True})
        assert search_command(json_args) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["memory_ceiling_bytes"] == 16 * 1024**3
        fits_by_id = {m["repo_id"]: m["memory_fit"] for m in payload["models"]}
        assert fits_by_id["mlx-community/Qwen3-8B-4bit"] == "fits"
        assert fits_by_id["mlx-community/Qwen3-14B-8bit"] == "tight"
        assert fits_by_id["mlx-community/Qwen3-72B-4bit"] == "too large"
        assert fits_by_id["someone/Qwen3-GGUF"] == "unknown"

        # ModelScope search hits /admin/api/ms/search with model_format
        ms_args = SimpleNamespace(
            **{**vars(args), "source": "ms", "format": "gguf", "sort": "smallest"}
        )
        state["ms_search_models"] = [
            {
                "repo_id": "unsloth/Qwen3-8B-GGUF",
                "name": "Qwen3-8B-GGUF",
                "model_format": "gguf",
                "params": 8_000_000_000,
                "params_formatted": "8B",
                "size": 4_500_000_000,
                "size_formatted": "4.19GB",
            },
            {
                "repo_id": "Qwen/Qwen3-8B",
                "name": "Qwen3-8B",
                "model_format": None,
                "params": 8_000_000_000,
                "params_formatted": "8B",
                "size": 4_500_000_000,
                "size_formatted": "4.19GB",
            },
        ]
        assert search_command(ms_args) == 0
        ms_out = capsys.readouterr().out
        assert "unsloth/Qwen3-8B-GGUF" in ms_out
        assert any(
            method == "GET"
            and path.startswith("/admin/api/ms/search?")
            and "model_format=gguf" in path
            and "sort=smallest" in path
            for method, path, _ in state["requests"]
        )
        # Unknown repo must display "-" rather than being mislabeled as "gguf"
        unknown_line = next(
            line for line in ms_out.splitlines() if "Qwen/Qwen3-8B" in line
        )
        assert unknown_line.split()[1] == "-"

    def test_recommended_hf_and_ms_and_json(self, mock_server, capsys):
        from omlx.cli_models import recommended_command

        port, state = mock_server
        hf_args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            source="hf",
            json=False,
        )
        assert recommended_command(hf_args) == 0
        out = capsys.readouterr().out
        assert "Free disk: 120.00GB (/tmp/omlx-models)" in out
        assert "Best fit:" in out
        assert "Faster:" in out
        assert "mlx-community/Qwen3-8B-4bit" in out
        assert "oQ4e" in out
        assert "92.4 tok/s" in out

        hf_json = SimpleNamespace(**{**vars(hf_args), "json": True})
        assert recommended_command(hf_json) == 0
        parsed = json.loads(capsys.readouterr().out)
        assert parsed["disk"]["free_bytes"] == 120 * 1024**3
        assert len(parsed["sections"]["best"]) == 1

        state["ms_recommended"]["disk"] = {
            "model_dir": "/tmp/ms-models",
            "free_bytes": 80 * 1024**3,
        }
        ms_args = SimpleNamespace(**{**vars(hf_args), "source": "ms"})
        assert recommended_command(ms_args) == 0
        ms_out = capsys.readouterr().out
        assert "Free disk: 80.00GB (/tmp/ms-models)" in ms_out
        assert "Trending:" in ms_out
        assert "Popular:" in ms_out
        assert "FIT" in ms_out
        assert "fits" in ms_out
        assert "Qwen/Qwen3-8B-MLX" in ms_out
        assert "Qwen/Qwen2.5-7B-MLX" in ms_out

        ms_json = SimpleNamespace(**{**vars(ms_args), "json": True})
        assert recommended_command(ms_json) == 0
        ms_parsed = json.loads(capsys.readouterr().out)
        assert ms_parsed["disk"]["free_bytes"] == 80 * 1024**3
        assert "trending" in ms_parsed and "popular" in ms_parsed

    def test_show_ms_token_params_and_gguf_table(self, mock_server, capsys):
        from omlx.cli_models import show_command

        port, state = mock_server
        state["ms_model_info"] = {
            "repo_id": "unsloth/Qwen3-8B-GGUF",
            "name": "Qwen3-8B-GGUF",
            "layout": "gguf",
            "params": 8_000_000_000,
            "params_formatted": "8B",
            "size": 5_100_000_000,
            "size_formatted": "4.75GB",
            "disk_free": 100 * 1024**3,
            "pipeline_tag": "text-generation",
            "tags": ["gguf", "qwen3"],
            "files": [
                {
                    "name": "Qwen3-8B-Q4_K_M.gguf",
                    "size": 4_500_000_000,
                    "kind": "gguf",
                    "group": None,
                    "mmproj": "mmproj-BF16.gguf",
                },
                {
                    "name": "mmproj-BF16.gguf",
                    "size": 600_000_000,
                    "kind": "mmproj",
                    "group": None,
                    "mmproj": None,
                },
            ],
        }
        ms_args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id="unsloth/Qwen3-8B-GGUF",
            source="ms",
            token="ms_secret_456",
            json=False,
        )
        assert show_command(ms_args) == 0
        out = capsys.readouterr().out
        assert "ms_secret_456" in state["ms_tokens_seen"]
        assert "ModelScope" in out
        assert "8B" in out
        assert "GGUF quantizations:" in out
        assert "Qwen3-8B-Q4_K_M.gguf" in out

    def test_show_local_and_remote_and_json(self, mock_server, capsys):
        from omlx.cli_models import show_command

        port, state = mock_server
        # Local model
        local_args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id="Qwen3-8B-4bit",
            source="hf",
            token="",
            json=False,
        )
        assert show_command(local_args) == 0
        out = capsys.readouterr().out
        assert "Qwen3-8B-4bit" in out
        assert "qwen3" in out
        assert "40960" in out
        assert "4.28GB" in out
        assert "loaded" in out
        assert "mlx-community/Qwen3-8B-4bit" in out

        local_json = SimpleNamespace(**{**vars(local_args), "json": True})
        assert show_command(local_json) == 0
        assert json.loads(capsys.readouterr().out)["config_model_type"] == "qwen3"

        # Remote HF model with --token
        hf_args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id="mlx-community/Qwen3-8B-4bit",
            source="hf",
            token="hf_secret_123",
            json=False,
        )
        assert show_command(hf_args) == 0
        hf_out = capsys.readouterr().out
        assert "mlx-community/Qwen3-8B-4bit" in hf_out
        assert "8B" in hf_out
        assert "4.19GB" in hf_out
        assert "120.00GB" in hf_out
        assert "mlx, qwen3, 4bit" in hf_out
        assert "hf_secret_123" in state["hf_tokens_seen"]

        hf_json = SimpleNamespace(**{**vars(hf_args), "json": True})
        assert show_command(hf_json) == 0
        assert (
            json.loads(capsys.readouterr().out)["repo_id"]
            == "mlx-community/Qwen3-8B-4bit"
        )

        # Remote MS model
        ms_args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id="Qwen/Qwen3-8B-MLX",
            source="ms",
            token="",
            json=False,
        )
        assert show_command(ms_args) == 0
        ms_out = capsys.readouterr().out
        assert "Qwen/Qwen3-8B-MLX" in ms_out
        assert "ModelScope" in ms_out
        assert "100.00GB" in ms_out

        # Unknown non-repo ID fails clearly
        missing_args = SimpleNamespace(
            **{**vars(local_args), "model_id": "nonexistent"}
        )
        assert show_command(missing_args) == 1
        assert "not found locally" in capsys.readouterr().err

    def test_pull_short_name_interactive_tty_and_non_tty(self, mock_server, capsys):
        from omlx.cli_models import pull_command

        port, state = mock_server
        args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            repo_id="qwen3",
            source="hf",
            token="",
        )

        # Non-TTY stdin prints candidates to stderr and exits non-zero without blocking
        with (
            patch("omlx.cli_models.sys.stdin.isatty", return_value=False),
            patch(
                "builtins.input",
                side_effect=AssertionError("should not prompt in non-TTY"),
            ),
        ):
            rc = pull_command(args, poll_interval=0.0)
        assert rc == 1
        err = capsys.readouterr().err
        assert "mlx-community/Qwen3-8B-4bit" in err
        assert "omlx pull mlx-community/Qwen3-8B-4bit" in err

        # Interactive TTY prompts and downloads the chosen repository
        state["pull_polls"] = 0
        with (
            patch("omlx.cli_models.sys.stdin.isatty", return_value=True),
            patch("builtins.input", return_value="2"),
        ):
            rc = pull_command(args, poll_interval=0.0)
        assert rc == 0
        out = capsys.readouterr().out
        assert "Successfully pulled mlx-community/Qwen3-14B-8bit" in out
        assert (
            "POST",
            "/admin/api/hf/download",
            {"repo_id": "mlx-community/Qwen3-14B-8bit"},
        ) in state["requests"]

        # Interactive TTY cancel
        with (
            patch("omlx.cli_models.sys.stdin.isatty", return_value=True),
            patch("builtins.input", return_value="q"),
        ):
            rc = pull_command(args, poll_interval=0.0)
        assert rc == 0
        assert "Aborted." in capsys.readouterr().out

        # Interactive TTY out-of-range selection
        with (
            patch("omlx.cli_models.sys.stdin.isatty", return_value=True),
            patch("builtins.input", return_value="99"),
        ):
            rc = pull_command(args, poll_interval=0.0)
        assert rc == 1
        assert "out of range" in capsys.readouterr().err

    def test_run_preflight_missing_model_leaf_match_and_no_pull(
        self, mock_server, capsys
    ):
        from omlx.cli_models import run_command

        port, state = mock_server

        # Bare missing model fails preflight before prompting
        missing_args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id="missing-local-model",
            prompt=None,
            system=None,
        )
        with (
            patch.object(sys.stdin, "isatty", return_value=True),
            patch("builtins.input", side_effect=AssertionError("should not prompt")),
        ):
            assert run_command(missing_args) == 1
        err = capsys.readouterr().err
        assert "missing-local-model" in err
        assert not [r for r in state["requests"] if r[1] == "/v1/chat/completions"]
        assert not [r for r in state["requests"] if "/download" in r[1]]

        # Missing repo ID with --no-pull fails preflight without downloading
        no_pull_args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id="mlx-community/Uninstalled-Model",
            prompt="Hi",
            system=None,
            no_pull=True,
        )
        with patch.object(sys.stdin, "isatty", return_value=True):
            assert run_command(no_pull_args) == 1
        err = capsys.readouterr().err
        assert "--no-pull" in err
        assert not [r for r in state["requests"] if "/download" in r[1]]
        assert not [r for r in state["requests"] if r[1] == "/v1/chat/completions"]

        # Repo ID whose leaf already exists locally resolves without pulling
        leaf_args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id="mlx-community/Qwen3-8B-4bit",
            prompt="Hi",
            system=None,
        )
        with patch.object(sys.stdin, "isatty", return_value=True):
            assert run_command(leaf_args) == 0
        assert capsys.readouterr().out == "Hello world!\n"
        assert not [r for r in state["requests"] if "/download" in r[1]]
        chat_posts = [r[2] for r in state["requests"] if r[1] == "/v1/chat/completions"]
        assert chat_posts[-1]["model"] == "Qwen3-8B-4bit"

    def test_run_auto_pull_resolves_local_model_and_handles_interrupt(
        self, mock_server, capsys
    ):
        from omlx.cli_models import run_command

        port, state = mock_server
        state["add_pulled_to_models"] = True

        # Missing HuggingFace repo auto-pulls, re-queries /admin/api/models, and chats
        hf_args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id="mlx-community/Fresh-HF-Model",
            prompt="Hi",
            system=None,
            source="hf",
            token="hf-tok",
            no_pull=False,
        )
        with patch.object(sys.stdin, "isatty", return_value=True):
            assert run_command(hf_args, poll_interval=0.0) == 0
        captured = capsys.readouterr()
        assert captured.out == "Hello world!\n"
        assert "Successfully pulled mlx-community/Fresh-HF-Model" in captured.err
        assert (
            "POST",
            "/admin/api/hf/download",
            {"repo_id": "mlx-community/Fresh-HF-Model", "hf_token": "hf-tok"},
        ) in state["requests"]
        chat_posts = [r[2] for r in state["requests"] if r[1] == "/v1/chat/completions"]
        assert chat_posts[-1]["model"] == "Fresh-HF-Model"

        # Missing ModelScope repo forwards --source ms and --token
        state["pull_polls"] = 0
        ms_args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id="Qwen/Fresh-MS-Model",
            prompt="Hi",
            system=None,
            source="ms",
            token="ms-tok",
            no_pull=False,
        )
        with patch.object(sys.stdin, "isatty", return_value=True):
            assert run_command(ms_args, poll_interval=0.0) == 0
        assert (
            "POST",
            "/admin/api/ms/download",
            {"model_id": "Qwen/Fresh-MS-Model", "ms_token": "ms-tok"},
        ) in state["requests"]
        chat_posts = [r[2] for r in state["requests"] if r[1] == "/v1/chat/completions"]
        assert chat_posts[-1]["model"] == "Fresh-MS-Model"

        # KeyboardInterrupt during auto-pull cancels task and returns 130 without chatting
        state["pull_polls"] = 0
        state["pull_status_sequence"] = [
            {
                "task_id": "t-run-cancel",
                "repo_id": "mlx-community/Cancelled-Model",
                "status": "downloading",
                "progress": 10.0,
                "total_size": 1000,
                "downloaded_size": 100,
            }
        ]
        cancel_args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id="mlx-community/Cancelled-Model",
            prompt="Hi",
            system=None,
        )
        before_chats = len(
            [r for r in state["requests"] if r[1] == "/v1/chat/completions"]
        )
        with (
            patch.object(sys.stdin, "isatty", return_value=True),
            patch("omlx.cli_models.time.sleep", side_effect=KeyboardInterrupt),
        ):
            assert run_command(cancel_args, poll_interval=0.1) == 130
        assert "t-run-cancel" in state["cancelled_tasks"]
        after_chats = len(
            [r for r in state["requests"] if r[1] == "/v1/chat/completions"]
        )
        assert after_chats == before_chats

    def test_pull_gguf_quant_tag_flag_split_shards_and_mmproj(
        self, mock_server, capsys
    ):
        from omlx.cli_models import pull_command

        port, state = mock_server
        state["hf_model_info"] = {
            "repo_id": "bartowski/Qwen3-8B-GGUF",
            "name": "bartowski/Qwen3-8B-GGUF",
            "layout": "gguf",
            "files": [
                {
                    "name": "Qwen3-8B-Q4_K_M.gguf",
                    "size": 4_500_000_000,
                    "kind": "gguf",
                    "group": None,
                    "mmproj": "mmproj-BF16.gguf",
                },
                {
                    "name": "Q8_0/Qwen3-8B-Q8_0-00001-of-00002.gguf",
                    "size": 5_000_000_000,
                    "kind": "gguf",
                    "group": "Q8_0/Qwen3-8B-Q8_0",
                    "mmproj": "mmproj-BF16.gguf",
                },
                {
                    "name": "Q8_0/Qwen3-8B-Q8_0-00002-of-00002.gguf",
                    "size": 4_000_000_000,
                    "kind": "gguf",
                    "group": "Q8_0/Qwen3-8B-Q8_0",
                    "mmproj": "mmproj-BF16.gguf",
                },
                {
                    "name": "mmproj-BF16.gguf",
                    "size": 600_000_000,
                    "kind": "mmproj",
                    "group": None,
                    "mmproj": None,
                },
                {
                    "name": "README.md",
                    "size": 1024,
                    "kind": "other",
                    "group": None,
                    "mmproj": None,
                },
            ],
        }

        # :QUANT tag (case-insensitive) pairs mmproj automatically
        tag_args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            repo_id="bartowski/Qwen3-8B-GGUF:q4_k_m",
            source="hf",
            token="hf_tok",
        )
        assert pull_command(tag_args, poll_interval=0.0) == 0
        assert "Successfully pulled bartowski/Qwen3-8B-GGUF" in capsys.readouterr().out
        assert (
            "POST",
            "/admin/api/hf/download",
            {
                "repo_id": "bartowski/Qwen3-8B-GGUF",
                "hf_token": "hf_tok",
                "files": ["Qwen3-8B-Q4_K_M.gguf", "mmproj-BF16.gguf"],
            },
        ) in state["requests"]
        assert "hf_tok" in state["hf_tokens_seen"]

        # --quant expands all shards in a split group and pairs mmproj
        state["pull_polls"] = 0
        split_args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            repo_id="bartowski/Qwen3-8B-GGUF",
            source="hf",
            token="",
            quant="Q8_0",
            no_mmproj=False,
        )
        assert pull_command(split_args, poll_interval=0.0) == 0
        assert (
            "POST",
            "/admin/api/hf/download",
            {
                "repo_id": "bartowski/Qwen3-8B-GGUF",
                "files": [
                    "Q8_0/Qwen3-8B-Q8_0-00001-of-00002.gguf",
                    "Q8_0/Qwen3-8B-Q8_0-00002-of-00002.gguf",
                    "mmproj-BF16.gguf",
                ],
            },
        ) in state["requests"]

        # --no-mmproj skips projector pairing
        state["pull_polls"] = 0
        no_mmproj_args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            repo_id="bartowski/Qwen3-8B-GGUF:Q4_K_M",
            source="hf",
            token="",
            no_mmproj=True,
        )
        assert pull_command(no_mmproj_args, poll_interval=0.0) == 0
        assert (
            "POST",
            "/admin/api/hf/download",
            {
                "repo_id": "bartowski/Qwen3-8B-GGUF",
                "files": ["Qwen3-8B-Q4_K_M.gguf"],
            },
        ) in state["requests"]

    def test_pull_gguf_file_flag_all_files_and_validation_errors(
        self, mock_server, capsys
    ):
        from omlx.cli_models import pull_command

        port, state = mock_server
        state["hf_model_info"] = {
            "repo_id": "bartowski/Qwen3-8B-GGUF",
            "name": "bartowski/Qwen3-8B-GGUF",
            "layout": "gguf",
            "files": [
                {
                    "name": "Qwen3-8B-Q4_K_M.gguf",
                    "size": 4_500_000_000,
                    "kind": "gguf",
                    "group": None,
                    "mmproj": "mmproj-BF16.gguf",
                },
                {
                    "name": "Qwen3-8B-Q8_0.gguf",
                    "size": 8_500_000_000,
                    "kind": "gguf",
                    "group": None,
                    "mmproj": "mmproj-BF16.gguf",
                },
                {
                    "name": "mmproj-BF16.gguf",
                    "size": 600_000_000,
                    "kind": "mmproj",
                    "group": None,
                    "mmproj": None,
                },
            ],
        }

        # --file sends only specified paths and skips automatic mmproj pairing
        file_args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            repo_id="bartowski/Qwen3-8B-GGUF",
            source="hf",
            token="",
            files=["Qwen3-8B-Q4_K_M.gguf"],
        )
        assert pull_command(file_args, poll_interval=0.0) == 0
        assert (
            "POST",
            "/admin/api/hf/download",
            {
                "repo_id": "bartowski/Qwen3-8B-GGUF",
                "files": ["Qwen3-8B-Q4_K_M.gguf"],
            },
        ) in state["requests"]

        # Unknown --file path fails clearly
        bad_file_args = SimpleNamespace(
            **{**vars(file_args), "files": ["does-not-exist.gguf"]}
        )
        assert pull_command(bad_file_args, poll_interval=0.0) == 1
        assert "not found" in capsys.readouterr().err

        # --all-files downloads the full repository without files filter
        state["pull_polls"] = 0
        all_args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            repo_id="bartowski/Qwen3-8B-GGUF",
            source="hf",
            token="",
            all_files=True,
        )
        assert pull_command(all_args, poll_interval=0.0) == 0
        assert (
            "POST",
            "/admin/api/hf/download",
            {"repo_id": "bartowski/Qwen3-8B-GGUF"},
        ) in state["requests"]

        # --source ms rejects --quant, :QUANT, and --file cleanly
        for bad_ms in (
            {"repo_id": "Qwen/Model:Q4_K_M", "source": "ms"},
            {"repo_id": "Qwen/Model", "source": "ms", "quant": "Q4_K_M"},
            {"repo_id": "Qwen/Model", "source": "ms", "files": ["a.gguf"]},
        ):
            ms_args = SimpleNamespace(
                host="127.0.0.1",
                port=port,
                api_key="test-secret-key",
                token="",
                **bad_ms,
            )
            assert pull_command(ms_args, poll_interval=0.0) == 1
            assert "--source hf" in capsys.readouterr().err

        # Conflicting flags fail cleanly
        for bad_combo in (
            {"repo_id": "bartowski/Qwen3-8B-GGUF:Q4_K_M", "quant": "Q8_0"},
            {
                "repo_id": "bartowski/Qwen3-8B-GGUF",
                "quant": "Q4_K_M",
                "files": ["Qwen3-8B-Q4_K_M.gguf"],
            },
            {
                "repo_id": "bartowski/Qwen3-8B-GGUF",
                "quant": "Q4_K_M",
                "all_files": True,
            },
            {"repo_id": "bartowski/Qwen3-8B-GGUF:"},
        ):
            combo_args = SimpleNamespace(
                host="127.0.0.1",
                port=port,
                api_key="test-secret-key",
                source="hf",
                token="",
                **bad_combo,
            )
            assert pull_command(combo_args, poll_interval=0.0) == 1
            assert capsys.readouterr().err

        # Unmatched quantization prints available quantizations
        unmatched_args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            repo_id="bartowski/Qwen3-8B-GGUF:Q2_K",
            source="hf",
            token="",
        )
        assert pull_command(unmatched_args, poll_interval=0.0) == 1
        err = capsys.readouterr().err
        assert "Q2_K" in err
        assert "Qwen3-8B-Q4_K_M.gguf" in err

    def test_pull_gguf_multi_interactive_tty_and_non_tty_and_ambiguous_quant(
        self, mock_server, capsys
    ):
        from omlx.cli_models import pull_command

        port, state = mock_server
        state["hf_model_info"] = {
            "repo_id": "bartowski/Qwen3-8B-GGUF",
            "name": "bartowski/Qwen3-8B-GGUF",
            "layout": "gguf",
            "files": [
                {
                    "name": "Qwen3-8B-Q4_K_M.gguf",
                    "size": 4_500_000_000,
                    "kind": "gguf",
                    "group": None,
                    "mmproj": "mmproj-BF16.gguf",
                },
                {
                    "name": "Qwen3-8B-Q4_K_S.gguf",
                    "size": 4_200_000_000,
                    "kind": "gguf",
                    "group": None,
                    "mmproj": "mmproj-BF16.gguf",
                },
                {
                    "name": "Q8_0/Qwen3-8B-Q8_0-00001-of-00002.gguf",
                    "size": 10_000_000_000,
                    "kind": "gguf",
                    "group": "Q8_0/Qwen3-8B-Q8_0",
                    "mmproj": "mmproj-BF16.gguf",
                },
                {
                    "name": "Q8_0/Qwen3-8B-Q8_0-00002-of-00002.gguf",
                    "size": 9_000_000_000,
                    "kind": "gguf",
                    "group": "Q8_0/Qwen3-8B-Q8_0",
                    "mmproj": "mmproj-BF16.gguf",
                },
                {
                    "name": "mmproj-BF16.gguf",
                    "size": 600_000_000,
                    "kind": "mmproj",
                    "group": None,
                    "mmproj": None,
                },
            ],
        }
        args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            repo_id="bartowski/Qwen3-8B-GGUF",
            source="hf",
            token="",
        )

        # Non-TTY exits with code 1 and prints quantizations + re-run command without blocking
        with (
            patch("omlx.cli_models.sys.stdin.isatty", return_value=False),
            patch(
                "builtins.input",
                side_effect=AssertionError("should not prompt in non-TTY"),
            ),
        ):
            assert pull_command(args, poll_interval=0.0) == 1
        err = capsys.readouterr().err
        assert "Qwen3-8B-Q4_K_M.gguf" in err
        assert "Q8_0/Qwen3-8B-Q8_0" in err
        assert "omlx pull bartowski/Qwen3-8B-GGUF:Qwen3-8B-Q4_K_M" in err
        assert not [r for r in state["requests"] if r[1] == "/admin/api/hf/download"]

        # Interactive TTY displays numbered table with memory fit and downloads chosen entry
        with (
            patch("omlx.cli_models.sys.stdin.isatty", return_value=True),
            patch("builtins.input", return_value="3"),
        ):
            assert pull_command(args, poll_interval=0.0) == 0
        out = capsys.readouterr().out
        assert "QUANT" in out
        assert "FIT" in out
        assert "fits" in out
        assert "too large" in out
        assert "mmproj-BF16.gguf" in out
        assert (
            "POST",
            "/admin/api/hf/download",
            {
                "repo_id": "bartowski/Qwen3-8B-GGUF",
                "files": [
                    "Q8_0/Qwen3-8B-Q8_0-00001-of-00002.gguf",
                    "Q8_0/Qwen3-8B-Q8_0-00002-of-00002.gguf",
                    "mmproj-BF16.gguf",
                ],
            },
        ) in state["requests"]

        # Interactive TTY cancel aborts without starting a whole-repo download
        downloads_before = len(
            [r for r in state["requests"] if r[1] == "/admin/api/hf/download"]
        )
        with (
            patch("omlx.cli_models.sys.stdin.isatty", return_value=True),
            patch("builtins.input", return_value="q"),
        ):
            assert pull_command(args, poll_interval=0.0) == 0
        assert "Aborted." in capsys.readouterr().out
        assert (
            len([r for r in state["requests"] if r[1] == "/admin/api/hf/download"])
            == downloads_before
        )

        # Ambiguous --quant fails with matching list in non-TTY and prompts in TTY
        ambig_args = SimpleNamespace(**{**vars(args), "quant": "Q4_K"})
        with (
            patch("omlx.cli_models.sys.stdin.isatty", return_value=False),
            patch(
                "builtins.input",
                side_effect=AssertionError("should not prompt in non-TTY"),
            ),
        ):
            assert pull_command(ambig_args, poll_interval=0.0) == 1
        err = capsys.readouterr().err
        assert "Qwen3-8B-Q4_K_M.gguf" in err
        assert "Qwen3-8B-Q4_K_S.gguf" in err
        assert "Q8_0/Qwen3-8B-Q8_0" not in err

        state["pull_polls"] = 0
        with (
            patch("omlx.cli_models.sys.stdin.isatty", return_value=True),
            patch("builtins.input", return_value="2"),
        ):
            assert pull_command(ambig_args, poll_interval=0.0) == 0
        assert (
            "POST",
            "/admin/api/hf/download",
            {
                "repo_id": "bartowski/Qwen3-8B-GGUF",
                "files": ["Qwen3-8B-Q4_K_S.gguf", "mmproj-BF16.gguf"],
            },
        ) in state["requests"]

    def test_pull_single_gguf_downloads_without_prompt(self, mock_server, capsys):
        from omlx.cli_models import pull_command

        port, state = mock_server
        state["hf_model_info"] = {
            "repo_id": "org/Single-GGUF",
            "name": "org/Single-GGUF",
            "layout": "gguf",
            "files": [
                {
                    "name": "Single-Q4_K_M.gguf",
                    "size": 3_000_000_000,
                    "kind": "gguf",
                    "group": None,
                    "mmproj": "mmproj-F16.gguf",
                },
                {
                    "name": "mmproj-F16.gguf",
                    "size": 400_000_000,
                    "kind": "mmproj",
                    "group": None,
                    "mmproj": None,
                },
            ],
        }
        args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            repo_id="org/Single-GGUF",
            source="hf",
            token="",
        )
        with (
            patch("omlx.cli_models.sys.stdin.isatty", return_value=False),
            patch("builtins.input", side_effect=AssertionError("should not prompt")),
        ):
            assert pull_command(args, poll_interval=0.0) == 0
        assert "Successfully pulled org/Single-GGUF" in capsys.readouterr().out
        assert (
            "POST",
            "/admin/api/hf/download",
            {
                "repo_id": "org/Single-GGUF",
                "files": ["Single-Q4_K_M.gguf", "mmproj-F16.gguf"],
            },
        ) in state["requests"]

    def test_run_gguf_quant_tag_and_file_auto_pull(self, mock_server, capsys):
        from omlx.cli_models import run_command

        port, state = mock_server
        state["add_pulled_to_models"] = True
        state["hf_model_info"] = {
            "repo_id": "bartowski/Qwen3-8B-GGUF",
            "name": "bartowski/Qwen3-8B-GGUF",
            "layout": "gguf",
            "files": [
                {
                    "name": "Qwen3-8B-Q4_K_M.gguf",
                    "size": 4_500_000_000,
                    "kind": "gguf",
                    "group": None,
                    "mmproj": "mmproj-BF16.gguf",
                },
                {
                    "name": "Qwen3-8B-Q8_0.gguf",
                    "size": 8_500_000_000,
                    "kind": "gguf",
                    "group": None,
                    "mmproj": "mmproj-BF16.gguf",
                },
                {
                    "name": "mmproj-BF16.gguf",
                    "size": 600_000_000,
                    "kind": "mmproj",
                    "group": None,
                    "mmproj": None,
                },
            ],
        }

        # omlx run owner/model:Q4_K_M auto-pulls selected GGUF + mmproj and chats
        run_tag_args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id="bartowski/Qwen3-8B-GGUF:Q4_K_M",
            prompt="Hi",
            system=None,
            source="hf",
            token="",
            no_pull=False,
        )
        with patch.object(sys.stdin, "isatty", return_value=True):
            assert run_command(run_tag_args, poll_interval=0.0) == 0
        captured = capsys.readouterr()
        assert "Successfully pulled bartowski/Qwen3-8B-GGUF" in captured.err
        assert "Successfully pulled bartowski/Qwen3-8B-GGUF" not in captured.out
        assert "Hello world!" in captured.out
        assert (
            "POST",
            "/admin/api/hf/download",
            {
                "repo_id": "bartowski/Qwen3-8B-GGUF",
                "files": ["Qwen3-8B-Q4_K_M.gguf", "mmproj-BF16.gguf"],
            },
        ) in state["requests"]

        # omlx run owner/model --pull-file exact.gguf sends only the requested file
        state["pull_polls"] = 0
        state["models"] = [m for m in state["models"] if m.get("id") != "Qwen3-8B-GGUF"]
        run_file_args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id="bartowski/Qwen3-8B-GGUF",
            prompt="Hi",
            system=None,
            source="hf",
            token="",
            no_pull=False,
            files=["Qwen3-8B-Q8_0.gguf"],
        )
        with patch.object(sys.stdin, "isatty", return_value=True):
            assert run_command(run_file_args, poll_interval=0.0) == 0
        assert (
            "POST",
            "/admin/api/hf/download",
            {
                "repo_id": "bartowski/Qwen3-8B-GGUF",
                "files": ["Qwen3-8B-Q8_0.gguf"],
            },
        ) in state["requests"]

        # Conflicting --pull-file selectors on run name --pull-file (not --file)
        for bad_run in (
            {"quant": "Q4_K_M", "files": ["Qwen3-8B-Q8_0.gguf"]},
            {"source": "ms", "files": ["Qwen3-8B-Q8_0.gguf"]},
        ):
            bad_run_args = SimpleNamespace(
                host="127.0.0.1",
                port=port,
                api_key="test-secret-key",
                model_id="bartowski/Qwen3-8B-GGUF",
                prompt="Hi",
                system=None,
                source=bad_run.get("source", "hf"),
                token="",
                no_pull=False,
                quant=bad_run.get("quant"),
                files=bad_run.get("files"),
            )
            assert run_command(bad_run_args, poll_interval=0.0) == 1
            err = capsys.readouterr().err
            assert "--pull-file" in err

    def test_show_gguf_table_and_unchanged_json(self, mock_server, capsys):
        from omlx.cli_models import show_command

        port, state = mock_server
        gguf_info = {
            "repo_id": "bartowski/Qwen3-8B-GGUF",
            "name": "bartowski/Qwen3-8B-GGUF",
            "layout": "gguf",
            "params": 8_000_000_000,
            "params_formatted": "8B",
            "size": 0,
            "download_all_size": 14_100_000_000,
            "disk_free": 120 * 1024**3,
            "pipeline_tag": "text-generation",
            "tags": ["gguf", "qwen3"],
            "files": [
                {
                    "name": "Qwen3-8B-Q4_K_M.gguf",
                    "size": 4_500_000_000,
                    "kind": "gguf",
                    "group": None,
                    "mmproj": "mmproj-BF16.gguf",
                },
                {
                    "name": "Q8_0/Qwen3-8B-Q8_0-00001-of-00002.gguf",
                    "size": 5_000_000_000,
                    "kind": "gguf",
                    "group": "Q8_0/Qwen3-8B-Q8_0",
                    "mmproj": "mmproj-BF16.gguf",
                },
                {
                    "name": "Q8_0/Qwen3-8B-Q8_0-00002-of-00002.gguf",
                    "size": 4_000_000_000,
                    "kind": "gguf",
                    "group": "Q8_0/Qwen3-8B-Q8_0",
                    "mmproj": "mmproj-BF16.gguf",
                },
                {
                    "name": "mmproj-BF16.gguf",
                    "size": 600_000_000,
                    "kind": "mmproj",
                    "group": None,
                    "mmproj": None,
                },
            ],
        }
        state["hf_model_info"] = gguf_info

        show_args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id="bartowski/Qwen3-8B-GGUF",
            source="hf",
            token="",
            json=False,
        )
        assert show_command(show_args) == 0
        out = capsys.readouterr().out
        assert "GGUF quantizations:" in out
        assert "QUANT" in out
        assert "SHARDS" in out
        assert "MMPROJ" in out
        assert "Qwen3-8B-Q4_K_M.gguf" in out
        assert "4.19GB" in out
        assert "Q8_0/Qwen3-8B-Q8_0" in out
        assert "8.38GB" in out
        assert "mmproj-BF16.gguf" in out

        # --json output stays identical to the raw /admin/api/hf/model-info payload
        json_args = SimpleNamespace(**{**vars(show_args), "json": True})
        assert show_command(json_args) == 0
        assert json.loads(capsys.readouterr().out) == gguf_info

    def test_run_repl_readline_history_fallback_and_unwritable_path(
        self, mock_server, tmp_path, monkeypatch
    ):
        import omlx.cli_models as cli_models

        port, _ = mock_server
        monkeypatch.setenv("HOME", str(tmp_path))

        repl_args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id="Qwen3-8B-4bit",
            prompt=None,
            system=None,
        )

        # Persists history under ~/.omlx/run_history when readline is available
        history_file = tmp_path / ".omlx" / "run_history"
        history_file.parent.mkdir(parents=True)
        history_file.write_text("previous prompt\n", encoding="utf-8")

        events: list[tuple[str, object]] = []

        class _FakeReadline:
            def set_history_length(self, length: int) -> None:
                events.append(("length", length))

            def read_history_file(self, path: str) -> None:
                events.append(("read", path))

            def write_history_file(self, path: str) -> None:
                events.append(("write", path))

        with (
            patch.object(cli_models, "readline", _FakeReadline()),
            patch.object(sys.stdin, "isatty", return_value=True),
            patch("builtins.input", side_effect=["/bye"]),
        ):
            assert cli_models.run_command(repl_args) == 0

        assert ("read", str(history_file)) in events
        assert ("write", str(history_file)) in events

        # Falls back cleanly when readline is unavailable
        with (
            patch.object(cli_models, "readline", None),
            patch.object(sys.stdin, "isatty", return_value=True),
            patch("builtins.input", side_effect=["/bye"]),
        ):
            assert cli_models.run_command(repl_args) == 0

        # Suppresses OSError for unwritable history paths
        class _FailingReadline:
            def set_history_length(self, length: int) -> None:
                raise OSError("unwritable")

            def read_history_file(self, path: str) -> None:
                raise OSError("unreadable")

            def write_history_file(self, path: str) -> None:
                raise OSError("unwritable")

        with (
            patch.object(cli_models, "readline", _FailingReadline()),
            patch.object(sys.stdin, "isatty", return_value=True),
            patch("builtins.input", side_effect=["/bye"]),
        ):
            assert cli_models.run_command(repl_args) == 0

    def test_run_repl_multiline_show_bye_and_set_commands(
        self, mock_server, capsys, tmp_path, monkeypatch
    ):
        from omlx.cli_models import run_command

        monkeypatch.setenv("HOME", str(tmp_path))
        port, state = mock_server
        repl_args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id="Qwen3-8B-4bit",
            prompt=None,
            system=None,
            thinking="auto",
            temperature=None,
            max_tokens=256,
            verbose=False,
        )

        prompts_seen: list[str] = []
        scripted_inputs = iter(
            [
                "/help",
                "/show",
                '"""',
                "line one",
                "    indented line two",
                '"""',
                "/set system You are concise.",
                "/set temperature 0.3",
                "/set thinking off",
                "/show",
                '"""single line block"""',
                "/set system Be even briefer.",
                "/set temperature -1",
                "/set temperature nope",
                "/set temperature default",
                "/set thinking bogus",
                "/set thinking auto",
                "third turn",
                "/set system",
                "/clear",
                "fourth turn",
                "/bye",
            ]
        )

        def _fake_input(prompt: str) -> str:
            prompts_seen.append(prompt)
            return str(next(scripted_inputs))

        with (
            patch.object(sys.stdin, "isatty", return_value=True),
            patch.object(sys.stdout, "isatty", return_value=False),
            patch.object(sys.stderr, "isatty", return_value=False),
            patch("builtins.input", side_effect=_fake_input),
        ):
            assert run_command(repl_args) == 0

        out = capsys.readouterr().out
        assert "/show" in out
        assert "/set system" in out
        assert "/set temperature" in out
        assert "/set thinking" in out
        assert "/bye" in out
        assert "model:       Qwen3-8B-4bit" in out
        assert "system:      You are concise." in out
        assert "temperature: 0.3" in out
        assert "thinking:    off" in out
        assert "max_tokens:  256" in out
        assert "Invalid temperature: -1" in out
        assert "Invalid temperature: nope" in out
        assert "Invalid thinking mode: bogus" in out
        assert "... " in prompts_seen

        chat_posts = [r[2] for r in state["requests"] if r[1] == "/v1/chat/completions"]
        assert len(chat_posts) == 4

        # Turn 1: multiline prompt preserves newlines and indentation
        assert chat_posts[0]["messages"] == [
            {"role": "user", "content": "line one\n    indented line two"}
        ]
        assert "temperature" not in chat_posts[0]
        assert "enable_thinking" not in chat_posts[0]

        # Turn 2: single-line """block""" with mid-session /set system, temperature, thinking
        assert chat_posts[1]["temperature"] == pytest.approx(0.3)
        assert chat_posts[1]["enable_thinking"] is False
        assert chat_posts[1]["messages"] == [
            {"role": "system", "content": "You are concise."},
            {"role": "user", "content": "line one\n    indented line two"},
            {"role": "assistant", "content": "Hello world!"},
            {"role": "user", "content": "single line block"},
        ]

        # Turn 3: /set system refreshed in-place (no duplicate system message), temp/thinking reset
        assert "temperature" not in chat_posts[2]
        assert "enable_thinking" not in chat_posts[2]
        assert chat_posts[2]["messages"][0] == {
            "role": "system",
            "content": "Be even briefer.",
        }
        assert sum(1 for m in chat_posts[2]["messages"] if m["role"] == "system") == 1

        # Turn 4: after /set system (clear) and /clear, no system message remains
        assert chat_posts[3]["messages"] == [{"role": "user", "content": "fourth turn"}]

    def test_match_local_model_priority_and_run_resolution(self, mock_server, capsys):
        from omlx.cli_models import _match_local_model, run_command

        models = [
            {
                "id": "custom-qwen-dir",
                "source_repo_id": "mlx-community/Qwen3-Custom",
                "settings": {"model_alias": "fast"},
                "loaded": True,
                "is_loading": False,
            },
            {
                "id": "Qwen3-Custom",
                "source_repo_id": "other-org/Qwen3-Custom",
                "settings": {"model_alias": "custom-qwen-dir"},
                "loaded": False,
                "is_loading": False,
            },
            {
                "id": "leaf-only-model",
                "source_repo_id": None,
                "loaded": False,
                "is_loading": False,
            },
        ]

        # Priority 1: exact id beats settings.model_alias
        assert _match_local_model("custom-qwen-dir", models) is models[0]
        # Priority 2: settings.model_alias
        assert _match_local_model("fast", models) is models[0]
        # Priority 3: source_repo_id beats repository leaf match
        assert _match_local_model("mlx-community/Qwen3-Custom", models) is models[0]
        # Priority 4: repository leaf fallback
        assert _match_local_model("some-org/leaf-only-model", models) is models[2]
        assert _match_local_model("missing/model", models) is None
        assert _match_local_model("", models) is None

        port, state = mock_server
        state["models"].append(
            {
                "id": "custom-local-dir",
                "model_format": "mlx",
                "source_type": "huggingface",
                "source_repo_id": "mlx-community/Custom-Repo-Name",
                "settings": {"model_alias": "my-alias"},
                "loaded": True,
                "is_loading": False,
                "pinned": False,
            }
        )

        # Resolves by settings.model_alias without pulling
        alias_args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id="my-alias",
            prompt="Hi",
            system=None,
        )
        with patch.object(sys.stdin, "isatty", return_value=True):
            assert run_command(alias_args) == 0
        assert capsys.readouterr().out == "Hello world!\n"
        assert not [r for r in state["requests"] if "/download" in r[1]]
        chat_posts = [r[2] for r in state["requests"] if r[1] == "/v1/chat/completions"]
        assert chat_posts[-1]["model"] == "custom-local-dir"

        # Resolves by source_repo_id when local id differs from repo leaf
        repo_args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id="mlx-community/Custom-Repo-Name",
            prompt="Hi",
            system=None,
        )
        with patch.object(sys.stdin, "isatty", return_value=True):
            assert run_command(repo_args) == 0
        assert capsys.readouterr().out == "Hello world!\n"
        assert not [r for r in state["requests"] if "/download" in r[1]]
        chat_posts = [r[2] for r in state["requests"] if r[1] == "/v1/chat/completions"]
        assert chat_posts[-1]["model"] == "custom-local-dir"

    def test_run_cold_load_indicator_stderr_and_repl_single_emit(
        self, mock_server, capsys, monkeypatch, tmp_path
    ):
        from omlx.cli_models import run_command

        monkeypatch.setenv("HOME", str(tmp_path))
        port, state = mock_server
        # Llama-3-8B is unloaded in mock_server (loaded=False, is_loading=False)
        args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id="Llama-3-8B",
            prompt="Hi",
            system=None,
            thinking="auto",
        )
        expected_status = "Loading Llama-3-8B..."
        expected_clear = "\r" + (" " * len(expected_status)) + "\r"

        # TTY without NO_COLOR: dimmed loading indicator cleared before output
        monkeypatch.delenv("NO_COLOR", raising=False)
        with (
            patch.object(sys.stdin, "isatty", return_value=True),
            patch.object(sys.stderr, "isatty", return_value=True),
        ):
            assert run_command(args) == 0
        captured = capsys.readouterr()
        assert captured.out == "Hello world!\n"
        assert captured.err == f"\x1b[2m{expected_status}\x1b[0m{expected_clear}"

        # TTY with NO_COLOR: plain loading indicator cleared without ANSI escapes
        monkeypatch.setenv("NO_COLOR", "1")
        with (
            patch.object(sys.stdin, "isatty", return_value=True),
            patch.object(sys.stderr, "isatty", return_value=True),
        ):
            assert run_command(args) == 0
        captured = capsys.readouterr()
        assert captured.out == "Hello world!\n"
        assert captured.err == f"{expected_status}{expected_clear}"
        assert "\x1b[" not in captured.err
        monkeypatch.delenv("NO_COLOR", raising=False)

        # Non-TTY stderr: newline-terminated status without CR or ANSI escapes
        with (
            patch.object(sys.stdin, "isatty", return_value=True),
            patch.object(sys.stderr, "isatty", return_value=False),
        ):
            assert run_command(args) == 0
        captured = capsys.readouterr()
        assert captured.out == "Hello world!\n"
        assert captured.err == f"{expected_status}\n"
        assert "\r" not in captured.err
        assert "\x1b[" not in captured.err

        # Currently loading model (is_loading=True) also emits indicator before reasoning
        state["models"][1]["is_loading"] = True
        state["chat_events"] = [
            {"choices": [{"delta": {"reasoning_content": "plan"}}]},
            {"choices": [{"delta": {"content": "done"}}]},
        ]
        with (
            patch.object(sys.stdin, "isatty", return_value=True),
            patch.object(sys.stderr, "isatty", return_value=True),
        ):
            assert run_command(args) == 0
        captured = capsys.readouterr()
        assert captured.out == "done\n"
        assert captured.err == (
            f"\x1b[2m{expected_status}\x1b[0m{expected_clear}\x1b[2mplan\x1b[0m\n"
        )
        state["chat_events"] = None
        state["models"][1]["is_loading"] = False

        # REPL emits cold-load indicator only on the first turn
        repl_args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id="Llama-3-8B",
            prompt=None,
            system=None,
            thinking="auto",
        )
        inputs = iter(["turn one", "turn two", "/exit"])
        with (
            patch.object(sys.stdin, "isatty", return_value=True),
            patch.object(sys.stderr, "isatty", return_value=False),
            patch("builtins.input", side_effect=lambda _: next(inputs)),
        ):
            assert run_command(repl_args) == 0
        captured = capsys.readouterr()
        assert captured.err.count(expected_status) == 1

    def test_run_repl_slash_guard_escape_and_set_max_tokens(
        self, mock_server, capsys, tmp_path, monkeypatch
    ):
        from omlx.cli_models import run_command

        monkeypatch.setenv("HOME", str(tmp_path))
        port, state = mock_server
        repl_args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id="Qwen3-8B-4bit",
            prompt=None,
            system=None,
            thinking="auto",
            temperature=None,
            max_tokens=None,
            verbose=False,
        )
        inputs = iter(
            [
                "/help",
                "/show",
                "/unknown",
                "/helpp arg",
                "/set max_tokens",
                "/set max_tokens 0",
                "/set max_tokens -5",
                "/set max_tokens nope",
                "/set max_tokens 512",
                "/show",
                "//literal slash prompt",
                "//help",
                "/set max_tokens default",
                "/show",
                "normal turn",
                "/exit",
            ]
        )
        with (
            patch.object(sys.stdin, "isatty", return_value=True),
            patch.object(sys.stderr, "isatty", return_value=False),
            patch("builtins.input", side_effect=lambda _: next(inputs)),
        ):
            assert run_command(repl_args) == 0

        out = capsys.readouterr().out
        assert "/set max_tokens" in out
        assert "//<text>" in out
        assert "Unknown command: /unknown." in out
        assert "Unknown command: /helpp." in out
        assert "Usage: /set max_tokens <int|default>" in out
        assert "Invalid max_tokens: 0." in out
        assert "Invalid max_tokens: -5." in out
        assert "Invalid max_tokens: nope." in out
        assert "Max tokens set to 512." in out
        assert "max_tokens:  512" in out
        assert "Max tokens reset to default." in out
        assert "max_tokens:  (default)" in out

        chat_posts = [r[2] for r in state["requests"] if r[1] == "/v1/chat/completions"]
        assert len(chat_posts) == 3
        assert chat_posts[0]["max_tokens"] == 512
        assert chat_posts[0]["messages"] == [
            {"role": "user", "content": "/literal slash prompt"}
        ]
        assert chat_posts[1]["max_tokens"] == 512
        assert chat_posts[1]["messages"][-1] == {"role": "user", "content": "/help"}
        assert "max_tokens" not in chat_posts[2]
        assert chat_posts[2]["messages"][-1] == {
            "role": "user",
            "content": "normal turn",
        }

    def test_run_keep_alive_one_shot_validation_and_repl_commands(
        self, mock_server, capsys, tmp_path, monkeypatch
    ):
        from omlx.cli_models import run_command

        monkeypatch.setenv("HOME", str(tmp_path))
        port, state = mock_server

        # Invalid --keep-alive fails locally before contacting the server.
        bad_args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id="Qwen3-8B-4bit",
            prompt="hello",
            system=None,
            thinking="auto",
            temperature=None,
            max_tokens=None,
            keep_alive="not-a-duration",
            verbose=False,
        )
        assert run_command(bad_args) == 1
        err = capsys.readouterr().err
        assert "--keep-alive" in err
        assert state["requests"] == []

        # One-shot with --keep-alive 0 forwards keep_alive in /v1/chat/completions payload.
        one_shot_args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id="Qwen3-8B-4bit",
            prompt="hello",
            system=None,
            thinking="auto",
            temperature=None,
            max_tokens=None,
            keep_alive="0",
            verbose=False,
        )
        with (
            patch.object(sys.stdin, "isatty", return_value=True),
            patch.object(sys.stdout, "isatty", return_value=False),
            patch.object(sys.stderr, "isatty", return_value=False),
        ):
            assert run_command(one_shot_args) == 0

        chat_posts = [r[2] for r in state["requests"] if r[1] == "/v1/chat/completions"]
        assert len(chat_posts) == 1
        assert chat_posts[0]["keep_alive"] == "0"

        # Interactive REPL: /show displays keep_alive, /set keep_alive updates and validates it.
        state["requests"].clear()
        repl_args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id="Qwen3-8B-4bit",
            prompt=None,
            system=None,
            thinking="auto",
            temperature=None,
            max_tokens=None,
            keep_alive="10m",
            verbose=False,
        )
        scripted_inputs = iter(
            [
                "/help",
                "/show",
                "first turn",
                "/set keep_alive bogus",
                "/set keep_alive 30m",
                "/show",
                "second turn",
                "/set keep_alive default",
                "/show",
                "third turn",
                "/bye",
            ]
        )
        with (
            patch.object(sys.stdin, "isatty", return_value=True),
            patch.object(sys.stdout, "isatty", return_value=False),
            patch.object(sys.stderr, "isatty", return_value=False),
            patch("builtins.input", side_effect=lambda _p: next(scripted_inputs)),
        ):
            assert run_command(repl_args) == 0

        out = capsys.readouterr().out
        assert "/set keep_alive" in out
        assert "keep_alive:  10m" in out
        assert "Invalid keep_alive:" in out
        assert "Keep-alive set to 30m." in out
        assert "keep_alive:  30m" in out
        assert "Keep-alive reset to default." in out
        assert "keep_alive:  (default)" in out

        repl_posts = [r[2] for r in state["requests"] if r[1] == "/v1/chat/completions"]
        assert len(repl_posts) == 3
        assert repl_posts[0]["keep_alive"] == "10m"
        assert repl_posts[1]["keep_alive"] == "30m"
        assert "keep_alive" not in repl_posts[2]

    def test_run_one_shot_image_and_file_attachments(
        self, mock_server, capsys, tmp_path
    ):
        import base64
        import io

        from omlx.api.markitdown import parse_file_part
        from omlx.api.openai_models import ChatCompletionRequest
        from omlx.cli_models import run_command

        port, state = mock_server
        img_path = tmp_path / "photo.png"
        img_bytes = b"\x89PNG\r\n\x1a\nfake-png-bytes"
        img_path.write_bytes(img_bytes)

        pdf_path = tmp_path / "report.pdf"
        pdf_bytes = b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\n"
        pdf_path.write_bytes(pdf_bytes)

        py_path = tmp_path / "script.py"
        py_bytes = b"print('hello')\n"
        py_path.write_bytes(py_bytes)

        args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id="Qwen3-8B-4bit",
            prompt="Analyze these",
            system=None,
            image=[str(img_path)],
            file=[str(pdf_path), str(py_path)],
        )
        with patch.object(sys.stdin, "isatty", return_value=True):
            assert run_command(args) == 0

        captured = capsys.readouterr()
        assert captured.out == "Hello world!\n"
        chat_posts = [r[2] for r in state["requests"] if r[1] == "/v1/chat/completions"]
        payload = chat_posts[-1]
        validated = ChatCompletionRequest.model_validate(payload)
        assert validated.model == "Qwen3-8B-4bit"

        parts = payload["messages"][0]["content"]
        assert parts[0] == {"type": "text", "text": "Analyze these"}
        assert parts[1] == {
            "type": "image_url",
            "image_url": {
                "url": f"data:image/png;base64,{base64.b64encode(img_bytes).decode('ascii')}"
            },
        }
        assert parts[2] == {
            "type": "file",
            "file": {
                "filename": "report.pdf",
                "mime_type": "application/pdf",
                "file_data": f"data:application/pdf;base64,{base64.b64encode(pdf_bytes).decode('ascii')}",
            },
        }
        assert parts[3] == {
            "type": "file",
            "file": {
                "filename": "script.py",
                "mime_type": "text/plain",
                "file_data": f"data:text/plain;base64,{base64.b64encode(py_bytes).decode('ascii')}",
            },
        }
        parsed_pdf = parse_file_part(parts[2], max_file_size_mb=25)
        assert parsed_pdf.filename == "report.pdf"
        assert parsed_pdf.data == pdf_bytes
        parsed_py = parse_file_part(parts[3], max_file_size_mb=25)
        assert parsed_py.filename == "script.py"
        assert parsed_py.decoded_text == "print('hello')\n"

        # Piped stdin + --file works in one-shot mode without positional prompt
        piped_args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id="Qwen3-8B-4bit",
            prompt=None,
            system=None,
            file=[str(py_path)],
        )
        fake_stdin = io.StringIO("Explain this file\n")
        fake_stdin.isatty = lambda: False
        with patch.object(sys, "stdin", fake_stdin):
            assert run_command(piped_args) == 0
        chat_posts = [r[2] for r in state["requests"] if r[1] == "/v1/chat/completions"]
        piped_parts = chat_posts[-1]["messages"][0]["content"]
        assert piped_parts[0] == {"type": "text", "text": "Explain this file"}
        assert piped_parts[1]["type"] == "file"
        assert piped_parts[1]["file"]["filename"] == "script.py"

    def test_run_one_shot_json_format_and_schema_clean_stdout(
        self, mock_server, capsys, tmp_path
    ):
        from omlx.api.openai_models import ChatCompletionRequest
        from omlx.cli_models import run_command

        port, state = mock_server
        state["chat_events"] = [
            {"choices": [{"delta": {"reasoning_content": "planning json"}}]},
            {
                "choices": [
                    {"delta": {"content": '{"colors": ["red", "green", "blue"]}'}}
                ]
            },
        ]
        state["chat_usage"] = {
            "prompt_tokens": 12,
            "completion_tokens": 18,
            "total_time": 0.4,
            "generation_tokens_per_second": 45.0,
        }

        args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id="Qwen3-8B-4bit",
            prompt="List 3 colors",
            system=None,
            thinking="show",
            verbose=True,
            format="json",
            schema=None,
        )
        with (
            patch.object(sys.stdin, "isatty", return_value=True),
            patch.object(sys.stderr, "isatty", return_value=False),
        ):
            assert run_command(args) == 0

        captured = capsys.readouterr()
        assert json.loads(captured.out) == {"colors": ["red", "green", "blue"]}
        assert "planning json" in captured.err
        assert "45.00 tokens/s" in captured.err

        chat_posts = [r[2] for r in state["requests"] if r[1] == "/v1/chat/completions"]
        assert chat_posts[-1]["response_format"] == {"type": "json_object"}
        ChatCompletionRequest.model_validate(chat_posts[-1])

        # --schema with file path
        schema_file = tmp_path / "person.json"
        raw_schema = {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        }
        schema_file.write_text(json.dumps(raw_schema), encoding="utf-8")

        schema_args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id="Qwen3-8B-4bit",
            prompt="Extract name",
            system=None,
            format=None,
            schema=str(schema_file),
        )
        with patch.object(sys.stdin, "isatty", return_value=True):
            assert run_command(schema_args) == 0

        chat_posts = [r[2] for r in state["requests"] if r[1] == "/v1/chat/completions"]
        assert chat_posts[-1]["response_format"] == {
            "type": "json_schema",
            "json_schema": {"name": "person", "schema": raw_schema},
        }
        ChatCompletionRequest.model_validate(chat_posts[-1])

        # --schema with inline JSON string
        inline_args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id="Qwen3-8B-4bit",
            prompt="Extract name",
            system=None,
            format="json",
            schema=json.dumps(raw_schema),
        )
        with patch.object(sys.stdin, "isatty", return_value=True):
            assert run_command(inline_args) == 0
        chat_posts = [r[2] for r in state["requests"] if r[1] == "/v1/chat/completions"]
        assert chat_posts[-1]["response_format"] == {
            "type": "json_schema",
            "json_schema": {"name": "response", "schema": raw_schema},
        }

    def test_run_preflight_validation_rejects_bad_inputs_without_http(
        self, mock_server, capsys, tmp_path
    ):
        from omlx.cli_models import run_command

        port, state = mock_server

        def _base_args(**overrides):
            values = {
                "host": "127.0.0.1",
                "port": port,
                "api_key": "test-secret-key",
                "model_id": "Qwen3-8B-4bit",
                "prompt": "Hi",
                "system": None,
                "image": None,
                "file": None,
                "format": None,
                "schema": None,
            }
            values.update(overrides)
            return SimpleNamespace(**values)

        # Missing image file
        assert run_command(_base_args(image=[str(tmp_path / "missing.png")])) == 1
        assert "not found" in capsys.readouterr().err

        # Unsupported binary file extension
        exe_file = tmp_path / "app.exe"
        exe_file.write_bytes(b"MZbinary")
        assert run_command(_base_args(file=[str(exe_file)])) == 1
        assert "Unsupported file format" in capsys.readouterr().err

        # Unsupported spreadsheet extension
        xlsx_file = tmp_path / "sheet.xlsx"
        xlsx_file.write_bytes(b"PK")
        assert run_command(_base_args(file=[str(xlsx_file)])) == 1
        assert "Spreadsheet attachments" in capsys.readouterr().err

        # Image passed to --file
        png_file = tmp_path / "ok.png"
        png_file.write_bytes(b"\x89PNG")
        assert run_command(_base_args(file=[str(png_file)])) == 1
        assert "--image" in capsys.readouterr().err

        # Binary NUL bytes disguised as .txt
        nul_txt = tmp_path / "fake.txt"
        nul_txt.write_bytes(b"hello\x00world")
        assert run_command(_base_args(file=[str(nul_txt)])) == 1
        assert "NUL bytes" in capsys.readouterr().err

        # Directory instead of file
        subdir = tmp_path / "dir.png"
        subdir.mkdir()
        assert run_command(_base_args(image=[str(subdir)])) == 1
        assert "directory" in capsys.readouterr().err

        # Unreadable file
        unreadable = tmp_path / "secret.png"
        unreadable.write_bytes(b"\x89PNG")
        with patch("os.access", return_value=False):
            assert run_command(_base_args(image=[str(unreadable)])) == 1
        assert "not readable" in capsys.readouterr().err

        # Oversized image (>50 MB) and oversized file (>25 MB)
        big_img = tmp_path / "huge.png"
        big_img.write_bytes(b"\x89PNG")
        os.truncate(big_img, 51 * 1024 * 1024)
        assert run_command(_base_args(image=[str(big_img)])) == 1
        assert "50 MB" in capsys.readouterr().err

        big_pdf = tmp_path / "huge.pdf"
        big_pdf.write_bytes(b"%PDF")
        os.truncate(big_pdf, 26 * 1024 * 1024)
        assert run_command(_base_args(file=[str(big_pdf)])) == 1
        assert "25 MB" in capsys.readouterr().err

        # Malformed schema JSON, non-object schema, and --format text + --schema
        assert run_command(_base_args(schema="{not valid json")) == 1
        assert "Invalid JSON schema" in capsys.readouterr().err

        assert run_command(_base_args(schema="[1, 2, 3]")) == 1
        assert "JSON object" in capsys.readouterr().err

        assert run_command(_base_args(format="text", schema='{"type": "object"}')) == 1
        assert "--format text" in capsys.readouterr().err

        # No HTTP requests were sent for any of the preflight failures
        assert state["requests"] == []

    def test_run_inline_image_path_detection_conservative(
        self, mock_server, capsys, tmp_path
    ):
        from omlx.cli_models import run_command

        port, state = mock_server
        plain_img = tmp_path / "shot.png"
        plain_img.write_bytes(b"\x89PNG-one")
        spaced_img = tmp_path / "my shot.webp"
        spaced_img.write_bytes(b"RIFF-webp")

        escaped_spaced = str(spaced_img).replace(" ", "\\ ")
        prompt = f"Compare {plain_img} and {escaped_spaced} with https://example.com/a.png and /no/such/file.png"
        args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id="Qwen3-8B-4bit",
            prompt=prompt,
            system=None,
        )
        with patch.object(sys.stdin, "isatty", return_value=True):
            assert run_command(args) == 0

        captured = capsys.readouterr()
        assert captured.out == "Hello world!\n"
        assert "Attached image: shot.png" in captured.err
        assert "Attached image: my shot.webp" in captured.err

        chat_posts = [r[2] for r in state["requests"] if r[1] == "/v1/chat/completions"]
        parts = chat_posts[-1]["messages"][0]["content"]
        assert parts[0] == {
            "type": "text",
            "text": "Compare and with https://example.com/a.png and /no/such/file.png",
        }
        assert [p["type"] for p in parts[1:]] == ["image_url", "image_url"]
        assert parts[1]["image_url"]["url"].startswith("data:image/png;base64,")
        assert parts[2]["image_url"]["url"].startswith("data:image/webp;base64,")

        # Code snippet referencing an existing filename is NOT stripped
        snippet_args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id="Qwen3-8B-4bit",
            prompt=f'Explain open("{plain_img}") in Python',
            system=None,
        )
        with patch.object(sys.stdin, "isatty", return_value=True):
            assert run_command(snippet_args) == 0
        chat_posts = [r[2] for r in state["requests"] if r[1] == "/v1/chat/completions"]
        assert chat_posts[-1]["messages"] == [
            {"role": "user", "content": f'Explain open("{plain_img}") in Python'}
        ]

    def test_run_repl_attach_set_format_inline_paths_and_rollback(
        self, mock_server, capsys, tmp_path, monkeypatch
    ):
        from omlx.cli_models import run_command

        monkeypatch.setenv("HOME", str(tmp_path))
        port, state = mock_server

        startup_img = tmp_path / "startup.png"
        startup_img.write_bytes(b"\x89PNG-startup")
        doc_file = tmp_path / "notes.md"
        doc_file.write_text("# Notes\nhello\n", encoding="utf-8")
        pasted_img = tmp_path / "pasted.jpg"
        pasted_img.write_bytes(b"\xff\xd8\xff-jpg")
        schema_file = tmp_path / "out.json"
        schema_file.write_text(
            json.dumps({"type": "object", "properties": {"ok": {"type": "boolean"}}}),
            encoding="utf-8",
        )

        # Turn 1: SSE error (must restore pending attachments),
        # Turn 2: succeeds with restored startup.png + notes.md + json_schema,
        # Turn 3: pasted.jpg inline + text format
        state["chat_turns"] = [
            [{"error": {"message": "Temporary failure", "code": "temp_err"}}],
            [{"choices": [{"delta": {"content": '{"ok": true}'}}]}],
            [{"choices": [{"delta": {"content": "Looks good"}}]}],
        ]

        repl_args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id="Qwen3-8B-4bit",
            prompt=None,
            system=None,
            image=[str(startup_img)],
            file=None,
            format=None,
            schema=None,
        )
        scripted_inputs = iter(
            [
                "/help",
                "/show",
                "/attach list",
                f"/attach {doc_file}",
                f"/attach {tmp_path / 'nope.png'}",
                "/set format json",
                f"/set format {schema_file}",
                "/set format {broken",
                "/show",
                "first attempt fails",
                "/attach list",
                "second attempt succeeds",
                "/attach list",
                "/set format text",
                f"Describe {pasted_img}",
                f"/attach {doc_file}",
                "/attach clear",
                "/attach list",
                "/exit",
            ]
        )
        with (
            patch.object(sys.stdin, "isatty", return_value=True),
            patch.object(sys.stdout, "isatty", return_value=False),
            patch.object(sys.stderr, "isatty", return_value=False),
            patch("builtins.input", side_effect=lambda _: next(scripted_inputs)),
        ):
            assert run_command(repl_args) == 0

        captured = capsys.readouterr()
        assert "/attach <path>" in captured.out
        assert "/set format <mode>" in captured.out
        assert "format:      json_schema (out.json)" in captured.out
        assert "attachments: startup.png, notes.md" in captured.out
        assert "Pending attachments cleared." in captured.out
        assert "No pending attachments." in captured.out
        assert "Attached image: startup.png" in captured.err
        assert "Attached file: notes.md" in captured.err
        assert "Attached image: pasted.jpg" in captured.err
        assert "Temporary failure" in captured.err

        chat_posts = [r[2] for r in state["requests"] if r[1] == "/v1/chat/completions"]
        assert len(chat_posts) == 3

        # Turn 2 kept restored attachments from failed Turn 1 and used json_schema
        assert chat_posts[1]["response_format"] == {
            "type": "json_schema",
            "json_schema": {
                "name": "out",
                "schema": {
                    "type": "object",
                    "properties": {"ok": {"type": "boolean"}},
                },
            },
        }
        turn2_parts = chat_posts[1]["messages"][0]["content"]
        assert [p["type"] for p in turn2_parts] == ["text", "image_url", "file"]
        assert turn2_parts[0]["text"] == "second attempt succeeds"

        # Turn 3 has no lingering pending attachments, only the pasted image, and no response_format
        assert "response_format" not in chat_posts[2]
        turn3_parts = chat_posts[2]["messages"][-1]["content"]
        assert [p["type"] for p in turn3_parts] == ["text", "image_url"]
        assert turn3_parts[0]["text"] == "Describe"

    def test_run_repl_restores_pending_attachments_on_keyboard_interrupt(
        self, mock_server, capsys, tmp_path, monkeypatch
    ):
        from omlx.cli_models import CLIModelClient, run_command

        monkeypatch.setenv("HOME", str(tmp_path))
        port, _ = mock_server
        img_path = tmp_path / "keep.png"
        img_path.write_bytes(b"\x89PNG-keep")

        repl_args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id="Qwen3-8B-4bit",
            prompt=None,
            system=None,
        )
        scripted_inputs = iter(
            [
                f"/attach {img_path}",
                "interrupted turn",
                "/attach list",
                "/exit",
            ]
        )
        with (
            patch.object(sys.stdin, "isatty", return_value=True),
            patch.object(sys.stdout, "isatty", return_value=False),
            patch.object(sys.stderr, "isatty", return_value=False),
            patch("builtins.input", side_effect=lambda _: next(scripted_inputs)),
            patch.object(CLIModelClient, "stream_chat", side_effect=KeyboardInterrupt),
        ):
            assert run_command(repl_args) == 0

        out = capsys.readouterr().out
        assert "1. keep.png (image)" in out

    def test_run_optional_model_picker_and_non_tty_error(
        self, mock_server, capsys, tmp_path, monkeypatch
    ):
        from omlx.cli_models import run_command

        monkeypatch.setenv("HOME", str(tmp_path))
        port, state = mock_server

        # Non-TTY with no model_id exits cleanly with usage error (never hangs)
        no_model_args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id=None,
            prompt=None,
            system=None,
        )
        with (
            patch.object(sys.stdin, "isatty", return_value=False),
            patch.object(sys.stdin, "read", return_value=""),
            patch.object(sys.stdout, "isatty", return_value=False),
        ):
            assert run_command(no_model_args) == 1
        err = capsys.readouterr().err
        assert "Model ID is required" in err

        # TTY with no model_id opens picker, selects model #2 (Llama-3-8B, unloaded),
        # and starts REPL with show_loading enabled on the first turn
        scripted_inputs = iter(["2", "hello from picker", "/exit"])
        with (
            patch.object(sys.stdin, "isatty", return_value=True),
            patch.object(sys.stdout, "isatty", return_value=True),
            patch.object(sys.stderr, "isatty", return_value=False),
            patch("builtins.input", side_effect=lambda _: next(scripted_inputs)),
        ):
            assert run_command(no_model_args) == 0
        captured = capsys.readouterr()
        assert "Available models:" in captured.out
        assert "Interactive chat with Llama-3-8B." in captured.out
        assert "Loading Llama-3-8B..." in captured.err
        chat_posts = [r[2] for r in state["requests"] if r[1] == "/v1/chat/completions"]
        assert chat_posts[-1]["model"] == "Llama-3-8B"
        assert chat_posts[-1]["messages"] == [
            {"role": "user", "content": "hello from picker"}
        ]

        # Canceling picker at startup exits cleanly with 130
        cancel_inputs = iter(["q"])
        with (
            patch.object(sys.stdin, "isatty", return_value=True),
            patch.object(sys.stdout, "isatty", return_value=True),
            patch("builtins.input", side_effect=lambda _: next(cancel_inputs)),
        ):
            assert run_command(no_model_args) == 130
        assert "No model selected." in capsys.readouterr().out

    def test_run_sessions_save_load_list_resume_and_validation(
        self, mock_server, capsys, tmp_path, monkeypatch
    ):
        from omlx.cli_models import run_command

        monkeypatch.setenv("HOME", str(tmp_path))
        port, state = mock_server

        explicit_path = tmp_path / "exports" / "custom-session.json"
        repl_args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id="Qwen3-8B-4bit",
            prompt=None,
            system=None,
            thinking="auto",
        )
        session1_inputs = iter(
            [
                "/sessions",
                "/set system You are a terse engineer.",
                "/set temperature 0.4",
                "/set top_p 0.85",
                "/set top_k 32",
                "/set min_p 0.05",
                "/set repetition_penalty 1.1",
                "/set presence_penalty 0.2",
                "/set frequency_penalty -0.1",
                "/set seed 123",
                "/set stop END STOP",
                "/set thinking hide",
                "/set keep_alive 5m",
                "/set format json",
                "first question",
                "/save ..",
                "/save demo",
                f"/save {explicit_path}",
                "/sessions",
                "/exit",
            ]
        )
        with (
            patch.object(sys.stdin, "isatty", return_value=True),
            patch.object(sys.stdout, "isatty", return_value=False),
            patch.object(sys.stderr, "isatty", return_value=False),
            patch("builtins.input", side_effect=lambda _: next(session1_inputs)),
        ):
            assert run_command(repl_args) == 0

        captured = capsys.readouterr()
        assert "No saved sessions." in captured.out
        assert "Invalid session name" in captured.err
        demo_file = tmp_path / ".omlx" / "sessions" / "demo.json"
        assert demo_file.is_file()
        assert explicit_path.is_file()
        assert "Saved sessions:" in captured.out
        assert "demo" in captured.out

        saved_payload = json.loads(demo_file.read_text(encoding="utf-8"))
        assert saved_payload["version"] == 1
        assert saved_payload["model_id"] == "Qwen3-8B-4bit"
        assert saved_payload["system_prompt"] == "You are a terse engineer."
        assert saved_payload["thinking"] == "hide"
        assert saved_payload["keep_alive"] == "5m"
        assert saved_payload["format"]["label"] == "json"
        assert saved_payload["sampling"] == {
            "temperature": 0.4,
            "max_tokens": None,
            "top_p": 0.85,
            "top_k": 32,
            "min_p": 0.05,
            "repetition_penalty": 1.1,
            "presence_penalty": 0.2,
            "frequency_penalty": -0.1,
            "seed": 123,
            "stop": ["END", "STOP"],
        }
        assert saved_payload["messages"] == [
            {"role": "system", "content": "You are a terse engineer."},
            {"role": "user", "content": "first question"},
            {"role": "assistant", "content": "Hello world!"},
        ]

        # Resume via --resume demo without positional model_id
        resume_args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id=None,
            prompt=None,
            system=None,
            thinking="auto",
            resume="demo",
        )
        resume_inputs = iter(["/show", "second question", "/exit"])
        with (
            patch.object(sys.stdin, "isatty", return_value=True),
            patch.object(sys.stdout, "isatty", return_value=False),
            patch.object(sys.stderr, "isatty", return_value=False),
            patch("builtins.input", side_effect=lambda _: next(resume_inputs)),
        ):
            assert run_command(resume_args) == 0

        resumed_out = capsys.readouterr().out
        assert "Resumed session from" in resumed_out
        assert "model:       Qwen3-8B-4bit" in resumed_out
        assert "system:      You are a terse engineer." in resumed_out
        assert "top_p:       0.85" in resumed_out
        assert "seed:        123" in resumed_out
        assert 'stop:        ["END", "STOP"]' in resumed_out

        chat_posts = [r[2] for r in state["requests"] if r[1] == "/v1/chat/completions"]
        resumed_post = chat_posts[-1]
        assert resumed_post["model"] == "Qwen3-8B-4bit"
        assert resumed_post["temperature"] == pytest.approx(0.4)
        assert resumed_post["top_p"] == pytest.approx(0.85)
        assert resumed_post["top_k"] == 32
        assert resumed_post["min_p"] == pytest.approx(0.05)
        assert resumed_post["repetition_penalty"] == pytest.approx(1.1)
        assert resumed_post["presence_penalty"] == pytest.approx(0.2)
        assert resumed_post["frequency_penalty"] == pytest.approx(-0.1)
        assert resumed_post["seed"] == 123
        assert resumed_post["stop"] == ["END", "STOP"]
        assert resumed_post["keep_alive"] == "5m"
        assert resumed_post["response_format"] == {"type": "json_object"}
        assert resumed_post["messages"] == [
            {"role": "system", "content": "You are a terse engineer."},
            {"role": "user", "content": "first question"},
            {"role": "assistant", "content": "Hello world!"},
            {"role": "user", "content": "second question"},
        ]

        # /load inside a fresh REPL restores model, messages, and settings
        fresh_args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id="Llama-3-8B",
            prompt=None,
            system=None,
        )
        load_inputs = iter(["/load demo", "third question", "/exit"])
        with (
            patch.object(sys.stdin, "isatty", return_value=True),
            patch.object(sys.stdout, "isatty", return_value=False),
            patch.object(sys.stderr, "isatty", return_value=False),
            patch("builtins.input", side_effect=lambda _: next(load_inputs)),
        ):
            assert run_command(fresh_args) == 0
        load_out = capsys.readouterr().out
        assert "Loaded session from" in load_out
        chat_posts = [r[2] for r in state["requests"] if r[1] == "/v1/chat/completions"]
        assert chat_posts[-1]["model"] == "Qwen3-8B-4bit"
        assert chat_posts[-1]["messages"][-1] == {
            "role": "user",
            "content": "third question",
        }
        assert len(chat_posts[-1]["messages"]) == 4

    def test_run_mid_session_model_switch_preserves_history_and_sets_loading(
        self, mock_server, capsys, tmp_path, monkeypatch
    ):
        from omlx.cli_models import run_command

        monkeypatch.setenv("HOME", str(tmp_path))
        port, state = mock_server

        repl_args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id="Qwen3-8B-4bit",
            prompt=None,
            system=None,
        )
        inputs = iter(
            [
                "turn one",
                "/model nonexistent-model",
                "/model Llama-3-8B",
                "turn two",
                "/model",
                "1",
                "turn three",
                "/exit",
            ]
        )
        with (
            patch.object(sys.stdin, "isatty", return_value=True),
            patch.object(sys.stdout, "isatty", return_value=True),
            patch.object(sys.stderr, "isatty", return_value=False),
            patch("builtins.input", side_effect=lambda _: next(inputs)),
        ):
            assert run_command(repl_args) == 0

        captured = capsys.readouterr()
        assert "not found locally" in captured.err
        assert "Switched model to Llama-3-8B." in captured.out
        assert "Loading Llama-3-8B..." in captured.err
        assert "Switched model to Qwen3-8B-4bit." in captured.out

        chat_posts = [r[2] for r in state["requests"] if r[1] == "/v1/chat/completions"]
        assert len(chat_posts) == 3
        assert chat_posts[0]["model"] == "Qwen3-8B-4bit"
        assert chat_posts[1]["model"] == "Llama-3-8B"
        assert chat_posts[1]["messages"] == [
            {"role": "user", "content": "turn one"},
            {"role": "assistant", "content": "Hello world!"},
            {"role": "user", "content": "turn two"},
        ]
        assert chat_posts[2]["model"] == "Qwen3-8B-4bit"
        assert len(chat_posts[2]["messages"]) == 5

    def test_run_sampling_set_validation_resets_and_forwarding(
        self, mock_server, capsys, tmp_path, monkeypatch
    ):
        from omlx.cli_models import run_command

        monkeypatch.setenv("HOME", str(tmp_path))
        port, state = mock_server

        # CLI preflight rejects invalid sampling values before hitting server
        bad_args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id="Qwen3-8B-4bit",
            prompt="Hi",
            top_p=1.5,
        )
        assert run_command(bad_args) == 1
        assert "--top-p" in capsys.readouterr().err
        assert state["requests"] == []

        repl_args = SimpleNamespace(
            host="127.0.0.1",
            port=port,
            api_key="test-secret-key",
            model_id="Qwen3-8B-4bit",
            prompt=None,
            system=None,
        )
        inputs = iter(
            [
                "/set top_p 0",
                "/set top_p 0.9",
                "/set top_k -1",
                "/set top_k 50",
                "/set min_p 1.5",
                "/set min_p 0.1",
                "/set repetition_penalty 0",
                "/set repetition_penalty 1.2",
                "/set presence_penalty 3.0",
                "/set presence_penalty 0.6",
                "/set frequency_penalty -3.0",
                "/set frequency_penalty -0.4",
                "/set seed abc",
                "/set seed 7",
                '/set stop ["DONE", "HALT"]',
                "/show",
                "with sampling",
                "/set top_p default",
                "/set top_k none",
                "/set min_p default",
                "/set repetition_penalty none",
                "/set presence_penalty default",
                "/set frequency_penalty none",
                "/set seed default",
                "/set stop none",
                "after reset",
                "/exit",
            ]
        )
        with (
            patch.object(sys.stdin, "isatty", return_value=True),
            patch.object(sys.stdout, "isatty", return_value=False),
            patch.object(sys.stderr, "isatty", return_value=False),
            patch("builtins.input", side_effect=lambda _: next(inputs)),
        ):
            assert run_command(repl_args) == 0

        out = capsys.readouterr().out
        assert "Invalid top_p: 0" in out
        assert "Invalid top_k: -1" in out
        assert "Invalid min_p: 1.5" in out
        assert "Invalid repetition_penalty: 0" in out
        assert "Invalid presence_penalty: 3.0" in out
        assert "Invalid frequency_penalty: -3.0" in out
        assert "Invalid seed: abc" in out
        assert "top_p:       0.9" in out
        assert "top_k:       50" in out
        assert "min_p:       0.1" in out
        assert "repetition_penalty: 1.2" in out
        assert "presence_penalty:   0.6" in out
        assert "frequency_penalty:  -0.4" in out
        assert "seed:        7" in out
        assert 'stop:        ["DONE", "HALT"]' in out

        chat_posts = [r[2] for r in state["requests"] if r[1] == "/v1/chat/completions"]
        assert len(chat_posts) == 2
        first_post = chat_posts[0]
        assert first_post["top_p"] == pytest.approx(0.9)
        assert first_post["top_k"] == 50
        assert first_post["min_p"] == pytest.approx(0.1)
        assert first_post["repetition_penalty"] == pytest.approx(1.2)
        assert first_post["presence_penalty"] == pytest.approx(0.6)
        assert first_post["frequency_penalty"] == pytest.approx(-0.4)
        assert first_post["seed"] == 7
        assert first_post["stop"] == ["DONE", "HALT"]

        second_post = chat_posts[1]
        for key in (
            "top_p",
            "top_k",
            "min_p",
            "repetition_penalty",
            "presence_penalty",
            "frequency_penalty",
            "seed",
            "stop",
        ):
            assert key not in second_post


class TestCLIQuantizeAndHelpOverhaul:
    """Tests for top-level epilog examples, quantize help, validation, and progress."""

    def test_main_help_examples_parse_without_error(self):
        import re
        import shlex

        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode == 0
        examples = [
            line.strip()
            for line in result.stdout.splitlines()
            if re.match(r"^\s*omlx\s+", line)
        ]
        assert any("omlx serve --model-dir" in ex for ex in examples)
        assert any("omlx quantize " in ex for ex in examples)

        from omlx import cli

        for example in examples:
            tokens = shlex.split(example)[1:]
            cmd = tokens[0]
            with (
                patch.object(sys, "argv", ["omlx", *tokens]),
                patch.object(cli, "serve_command") as mock_serve,
                patch.object(cli, "quantize_command", return_value=0) as mock_quant,
                patch.object(cli, "launch_command") as mock_launch,
                patch("omlx.cli_models.pull_command", return_value=0) as mock_pull,
                patch("omlx.cli_models.ls_command", return_value=0) as mock_ls,
                patch("omlx.cli_models.run_command", return_value=0) as mock_run,
            ):
                if cmd in ("quantize", "pull", "ls", "run"):
                    with pytest.raises(SystemExit) as exc:
                        cli.main()
                    assert exc.value.code == 0
                    {
                        "quantize": mock_quant,
                        "pull": mock_pull,
                        "ls": mock_ls,
                        "run": mock_run,
                    }[cmd].assert_called_once()
                else:
                    cli.main()
                    if cmd == "serve":
                        mock_serve.assert_called_once()
                    elif cmd == "launch":
                        mock_launch.assert_called_once()

    def test_quantize_help_plain_english_and_all_presets(self):
        from omlx.sym_block_int import PRESET_METADATA, PRESETS

        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "quantize", "--help"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert result.returncode == 0
        out = result.stdout
        for forbidden in (
            "QuantizedLinear",
            "SymBlockLinear",
            "SwitchLinear",
            "SymSwitchLinear",
            "FWHT-128",
        ):
            assert forbidden not in out

        for preset_name in PRESETS:
            assert preset_name in out
            assert PRESET_METADATA[preset_name]["description"] in out

    def test_quantize_missing_directory_exits_nonzero_without_traceback(self, tmp_path):
        from omlx.cli import quantize_command

        missing = tmp_path / "does-not-exist"
        args = argparse.Namespace(
            model_path=str(missing),
            output_dir=str(tmp_path / "out"),
            preset="w6s",
            no_hadamard=False,
            no_mse_clip=False,
            include_quantized=False,
            quantize_experts=False,
            hessian_refine=False,
            streaming=False,
            no_preserve_mtp=False,
        )
        code_result = subprocess.run(
            [
                sys.executable,
                "-m",
                "omlx.cli",
                "quantize",
                str(missing),
                str(tmp_path / "out"),
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert code_result.returncode != 0
        assert "Traceback" not in code_result.stderr
        assert "not found" in code_result.stderr.lower()
        assert quantize_command(args) == 1

    def test_quantize_missing_config_json_exits_nonzero_without_traceback(self, tmp_path):
        src = tmp_path / "empty-model"
        src.mkdir()
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "omlx.cli",
                "quantize",
                str(src),
                str(tmp_path / "out"),
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert result.returncode != 0
        assert "Traceback" not in result.stderr
        assert "config.json" in result.stderr

    def test_quantize_command_emits_non_tty_progress_and_summary(self, tmp_path, capsys):
        from omlx import sym_block_int
        from omlx.cli import quantize_command

        src = tmp_path / "src-model"
        src.mkdir()
        (src / "config.json").write_text('{"model_type": "llama"}\n')
        out_dir = tmp_path / "out-model"

        def _fake_quantize(src_dir, dst_dir, **kwargs):
            cb = kwargs["progress_cb"]
            assert callable(cb)
            cb("loading", 5.0, "Loading source model...")
            cb("calibrating", 25.0, "Calibration sample 1/4")
            cb("quantizing", 60.0, "Packing auto_50 weights...")
            cb("saving", 95.0, "Writing checkpoint shards...")
            return {
                "layers": {"layers.0.self_attn.q_proj": {"bits": 6}},
                "switch_layers": {},
                "hadamard": True,
                "mse_clip": True,
            }

        args = argparse.Namespace(
            model_path=str(src),
            output_dir=str(out_dir),
            preset="auto_50",
            no_hadamard=False,
            no_mse_clip=False,
            include_quantized=False,
            quantize_experts=False,
            hessian_refine=False,
            streaming=False,
            no_preserve_mtp=False,
        )
        with (
            patch.object(sym_block_int, "quantize_checkpoint", side_effect=_fake_quantize),
            patch.object(sys.stdout, "isatty", return_value=False),
        ):
            rc = quantize_command(args)

        assert rc == 0
        captured = capsys.readouterr()
        assert "\r" not in captured.out
        assert "\x1b[" not in captured.out
        lines = captured.out.strip().splitlines()
        assert len(lines) == 5
        assert "loading" in lines[0] and "5.0%" in lines[0]
        assert "calibrating" in lines[1] and "25.0%" in lines[1]
        assert "quantizing" in lines[2] and "60.0%" in lines[2]
        assert "saving" in lines[3] and "95.0%" in lines[3]
        assert lines[4].startswith("Quantized 1 linear + 0 switch layers")

    @pytest.mark.parametrize(
        "exc",
        [
            FileNotFoundError("missing shard"),
            ValueError("No safetensors weights found"),
            OSError("disk full"),
        ],
    )
    def test_quantize_command_catches_expected_errors(self, tmp_path, capsys, exc):
        from omlx import sym_block_int
        from omlx.cli import quantize_command

        src = tmp_path / "src-model"
        src.mkdir()
        (src / "config.json").write_text('{"model_type": "llama"}\n')
        args = argparse.Namespace(
            model_path=str(src),
            output_dir=str(tmp_path / "out-model"),
            preset="w6s",
            no_hadamard=False,
            no_mse_clip=False,
            include_quantized=False,
            quantize_experts=False,
            hessian_refine=False,
            streaming=False,
            no_preserve_mtp=False,
        )
        with patch.object(sym_block_int, "quantize_checkpoint", side_effect=exc):
            rc = quantize_command(args)
        assert rc == 1
        err = capsys.readouterr().err
        assert "Traceback" not in err
        assert str(exc) in err

    def test_quantize_help_has_allow_low_memory(self):
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "quantize", "--help"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert result.returncode == 0
        assert "--allow-low-memory" in result.stdout

    def test_quantize_preset_choices_populate_dynamically_from_presets(
        self, monkeypatch
    ):
        from omlx import cli, sym_block_int

        custom_presets = dict(sym_block_int.PRESETS)
        custom_presets["custom_test_preset"] = (6, 4)
        custom_meta = dict(sym_block_int.PRESET_METADATA)
        custom_meta["custom_test_preset"] = {
            "description": "Custom dynamic test preset",
            "requires_calibration": False,
        }
        monkeypatch.setattr(sym_block_int, "PRESETS", custom_presets)
        monkeypatch.setattr(sym_block_int, "PRESET_METADATA", custom_meta)
        monkeypatch.setattr(
            sys,
            "argv",
            ["omlx", "quantize", "src", "dst", "--preset", "custom_test_preset"],
        )

        with patch.object(cli, "quantize_command", return_value=0) as mock_quant:
            with pytest.raises(SystemExit) as exc:
                cli.main()
            assert exc.value.code == 0
            mock_quant.assert_called_once()
            assert mock_quant.call_args[0][0].preset == "custom_test_preset"

    @pytest.mark.parametrize("argv", [["--help"], ["ls", "--help"], ["ps", "--help"]])
    def test_non_quantize_commands_do_not_import_sym_block_int_or_mlx(self, argv):
        code = (
            "import sys; "
            f"sys.argv = ['omlx', *{argv!r}]; "
            "from omlx import cli\n"
            "try:\n"
            "    cli.main()\n"
            "except SystemExit:\n"
            "    pass\n"
            "assert 'omlx.sym_block_int' not in sys.modules, 'imported sym_block_int'\n"
            "assert 'mlx.core' not in sys.modules, 'imported mlx.core'\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert result.returncode == 0, result.stderr

    def test_quantize_command_blocks_low_disk_before_quantize_checkpoint(
        self, tmp_path, capsys, monkeypatch
    ):
        import shutil
        from types import SimpleNamespace

        from omlx import sym_block_int
        from omlx.cli import quantize_command

        src = tmp_path / "src-model"
        src.mkdir()
        (src / "config.json").write_text('{"model_type": "llama"}\n')
        out_dir = tmp_path / "out-model"

        monkeypatch.setattr(
            sym_block_int,
            "estimate_sym_block_int",
            lambda *_a, **_kw: {
                "preset": "w6s",
                "effective_bpw": 6.1,
                "estimated_size_bytes": 2_000_000_000,
                "source_size_bytes": 4_000_000_000,
                "converted_tensors": 10,
                "total_tensors": 12,
                "memory_streaming": 4_000_000_000,
                "memory_mode": "full_model",
            },
        )
        monkeypatch.setattr(
            shutil,
            "disk_usage",
            lambda _p: shutil._ntuple_diskusage(
                total=5_000_000_000, used=3_500_000_000, free=1_500_000_000
            ),
        )
        monkeypatch.setattr(
            "omlx.utils.psutil_compat.virtual_memory",
            lambda: SimpleNamespace(available=64_000_000_000),
        )

        args = argparse.Namespace(
            model_path=str(src),
            output_dir=str(out_dir),
            preset="w6s",
            no_hadamard=False,
            no_mse_clip=False,
            include_quantized=False,
            quantize_experts=False,
            hessian_refine=False,
            target_bpw=None,
            streaming=False,
            no_preserve_mtp=False,
            allow_low_memory=True,
        )
        with patch.object(sym_block_int, "quantize_checkpoint") as mock_quant:
            rc = quantize_command(args)

        assert rc == 1
        mock_quant.assert_not_called()
        err = capsys.readouterr().err
        assert "Traceback" not in err
        assert "Insufficient free disk space" in err
        assert "2.0 GB" in err
        assert "1.4 GB" in err

    @pytest.mark.parametrize(
        ("preset", "hessian_refine", "expect_streaming_hint"),
        [
            ("w6s", False, True),
            ("w6s", True, False),
            ("v4_4bpw", False, False),
        ],
    )
    def test_quantize_command_ram_guardrail_and_override(
        self,
        tmp_path,
        capsys,
        monkeypatch,
        preset,
        hessian_refine,
        expect_streaming_hint,
    ):
        import shutil
        from types import SimpleNamespace

        from omlx import sym_block_int
        from omlx.cli import quantize_command

        src = tmp_path / "src-model"
        src.mkdir()
        (src / "config.json").write_text('{"model_type": "llama"}\n')
        out_dir = tmp_path / "out-model"

        monkeypatch.setattr(
            sym_block_int,
            "estimate_sym_block_int",
            lambda *_a, **_kw: {
                "preset": preset,
                "effective_bpw": 4.2,
                "estimated_size_bytes": 1_000_000_000,
                "source_size_bytes": 8_000_000_000,
                "converted_tensors": 10,
                "total_tensors": 12,
                "memory_streaming": 8_000_000_000,
                "memory_mode": "full_model",
            },
        )
        monkeypatch.setattr(
            shutil,
            "disk_usage",
            lambda _p: shutil._ntuple_diskusage(
                total=100_000_000_000, used=20_000_000_000, free=80_000_000_000
            ),
        )
        monkeypatch.setattr(
            "omlx.utils.psutil_compat.virtual_memory",
            lambda: SimpleNamespace(available=2_000_000_000),
        )

        args = argparse.Namespace(
            model_path=str(src),
            output_dir=str(out_dir),
            preset=preset,
            no_hadamard=False,
            no_mse_clip=False,
            include_quantized=False,
            quantize_experts=False,
            hessian_refine=hessian_refine,
            target_bpw=None,
            streaming=False,
            no_preserve_mtp=False,
            allow_low_memory=False,
        )
        with patch.object(sym_block_int, "quantize_checkpoint") as mock_quant:
            rc = quantize_command(args)
        assert rc == 1
        mock_quant.assert_not_called()
        err = capsys.readouterr().err
        assert "Traceback" not in err
        assert "--allow-low-memory" in err
        if expect_streaming_hint:
            assert "--streaming" in err
        else:
            assert "--streaming" not in err

        args.allow_low_memory = True
        with patch.object(
            sym_block_int,
            "quantize_checkpoint",
            return_value={
                "layers": {"layers.0.self_attn.q_proj": {"bits": 6}},
                "switch_layers": {},
                "hadamard": True,
                "mse_clip": True,
            },
        ) as mock_quant:
            rc_override = quantize_command(args)
        assert rc_override == 0
        mock_quant.assert_called_once()

    @pytest.mark.parametrize(
        ("exc", "expected_rc", "expected_err"),
        [
            (
                RuntimeError(
                    "native Metal kernels (quant_matmul / sym_int) are required"
                ),
                1,
                "native Metal kernels",
            ),
            (MemoryError(), 1, "Out of memory"),
            (KeyboardInterrupt(), 130, "cancelled"),
        ],
    )
    def test_quantize_command_handles_runtime_memory_and_interrupt_with_tty_flush(
        self, tmp_path, capsys, exc, expected_rc, expected_err
    ):
        from omlx import sym_block_int
        from omlx.cli import quantize_command

        src = tmp_path / "src-model"
        src.mkdir()
        (src / "config.json").write_text('{"model_type": "llama"}\n')
        out_dir = tmp_path / "out-model"

        def _failing_quantize(_src, _dst, **kwargs):
            kwargs["progress_cb"]("quantizing", 42.0, "Layer 4/10")
            raise exc

        args = argparse.Namespace(
            model_path=str(src),
            output_dir=str(out_dir),
            preset="w6s",
            no_hadamard=False,
            no_mse_clip=False,
            include_quantized=False,
            quantize_experts=False,
            hessian_refine=False,
            target_bpw=None,
            streaming=False,
            no_preserve_mtp=False,
            allow_low_memory=False,
        )
        with (
            patch.object(
                sym_block_int, "quantize_checkpoint", side_effect=_failing_quantize
            ),
            patch.object(sys.stdout, "isatty", return_value=True),
        ):
            rc = quantize_command(args)

        assert rc == expected_rc
        captured = capsys.readouterr()
        assert captured.out.endswith("\n")
        assert "Traceback" not in captured.err
        assert expected_err in captured.err
        if isinstance(exc, KeyboardInterrupt):
            assert str(out_dir) in captured.err

    def test_quantize_help_has_force_flag(self):
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "quantize", "--help"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert result.returncode == 0
        assert "--force" in result.stdout

    @pytest.mark.parametrize("bad_bpw", ["0", "-2", "-4.5", "nan", "inf", "-inf"])
    def test_quantize_parser_rejects_invalid_target_bpw(
        self, monkeypatch, capsys, bad_bpw
    ):
        from omlx import cli

        monkeypatch.setattr(
            sys,
            "argv",
            ["omlx", "quantize", "src", "dst", "--target-bpw", bad_bpw],
        )
        with patch.object(cli, "quantize_command") as mock_quant:
            with pytest.raises(SystemExit) as exc:
                cli.main()
            assert exc.value.code != 0
            mock_quant.assert_not_called()
        err = capsys.readouterr().err
        assert "--target-bpw" in err

    @pytest.mark.parametrize("use_force", [False, True])
    def test_quantize_command_rejects_inplace_and_symlink(
        self, tmp_path, capsys, use_force
    ):
        from omlx import sym_block_int
        from omlx.cli import quantize_command

        src = tmp_path / "src-model"
        src.mkdir()
        (src / "config.json").write_text('{"model_type": "llama"}\n')
        src_link = tmp_path / "src-link"
        src_link.symlink_to(src)

        for dst in (src, src_link):
            args = argparse.Namespace(
                model_path=str(src),
                output_dir=str(dst),
                preset="w6s",
                no_hadamard=False,
                no_mse_clip=False,
                include_quantized=False,
                quantize_experts=False,
                hessian_refine=False,
                target_bpw=None,
                streaming=False,
                no_preserve_mtp=False,
                allow_low_memory=False,
                force=use_force,
            )
            with patch.object(sym_block_int, "quantize_checkpoint") as mock_quant:
                rc = quantize_command(args)
            assert rc == 1
            mock_quant.assert_not_called()
            err = capsys.readouterr().err
            assert "Traceback" not in err
            assert "must differ" in err

    @pytest.mark.parametrize("use_force", [False, True])
    def test_quantize_command_rejects_regular_file_output(
        self, tmp_path, capsys, use_force
    ):
        from omlx import sym_block_int
        from omlx.cli import quantize_command

        src = tmp_path / "src-model"
        src.mkdir()
        (src / "config.json").write_text('{"model_type": "llama"}\n')
        out_file = tmp_path / "not-a-dir"
        out_file.write_text("existing file\n")

        args = argparse.Namespace(
            model_path=str(src),
            output_dir=str(out_file),
            preset="w6s",
            no_hadamard=False,
            no_mse_clip=False,
            include_quantized=False,
            quantize_experts=False,
            hessian_refine=False,
            target_bpw=None,
            streaming=False,
            no_preserve_mtp=False,
            allow_low_memory=False,
            force=use_force,
        )
        with patch.object(sym_block_int, "quantize_checkpoint") as mock_quant:
            rc = quantize_command(args)
        assert rc == 1
        mock_quant.assert_not_called()
        err = capsys.readouterr().err
        assert "Traceback" not in err
        assert "not a directory" in err

    def test_quantize_command_overwrite_guard_empty_nonempty_and_force(
        self, tmp_path, capsys
    ):
        from omlx import sym_block_int
        from omlx.cli import quantize_command

        src = tmp_path / "src-model"
        src.mkdir()
        (src / "config.json").write_text('{"model_type": "llama"}\n')

        empty_out = tmp_path / "empty-out"
        empty_out.mkdir()
        nonempty_out = tmp_path / "nonempty-out"
        nonempty_out.mkdir()
        (nonempty_out / "model.safetensors").write_bytes(b"stale")

        fake_qcfg = {
            "layers": {"layers.0.self_attn.q_proj": {"bits": 6}},
            "switch_layers": {},
            "hadamard": True,
            "mse_clip": True,
        }

        def _make_args(out_path: Path, *, force: bool) -> argparse.Namespace:
            return argparse.Namespace(
                model_path=str(src),
                output_dir=str(out_path),
                preset="w6s",
                no_hadamard=False,
                no_mse_clip=False,
                include_quantized=False,
                quantize_experts=False,
                hessian_refine=False,
                target_bpw=None,
                streaming=False,
                no_preserve_mtp=False,
                allow_low_memory=True,
                force=force,
            )

        with patch.object(
            sym_block_int, "quantize_checkpoint", return_value=fake_qcfg
        ) as mock_quant:
            rc_empty = quantize_command(_make_args(empty_out, force=False))
        assert rc_empty == 0
        mock_quant.assert_called_once()

        with patch.object(
            sym_block_int, "quantize_checkpoint", return_value=fake_qcfg
        ) as mock_quant:
            rc_blocked = quantize_command(_make_args(nonempty_out, force=False))
        assert rc_blocked == 1
        mock_quant.assert_not_called()
        err = capsys.readouterr().err
        assert "Traceback" not in err
        assert "--force" in err

        with patch.object(
            sym_block_int, "quantize_checkpoint", return_value=fake_qcfg
        ) as mock_quant:
            rc_forced = quantize_command(_make_args(nonempty_out, force=True))
        assert rc_forced == 0
        mock_quant.assert_called_once()

    def test_quantize_command_expands_tilde_paths(self, tmp_path, monkeypatch):
        from omlx import sym_block_int
        from omlx.cli import quantize_command

        monkeypatch.setenv("HOME", str(tmp_path))
        src = tmp_path / "models" / "src-model"
        src.mkdir(parents=True)
        (src / "config.json").write_text('{"model_type": "llama"}\n')
        out_dir = tmp_path / "models" / "out-model"

        fake_qcfg = {
            "layers": {"layers.0.self_attn.q_proj": {"bits": 6}},
            "switch_layers": {},
            "hadamard": True,
            "mse_clip": True,
        }
        args = argparse.Namespace(
            model_path="~/models/src-model",
            output_dir="~/models/out-model",
            preset="w6s",
            no_hadamard=False,
            no_mse_clip=False,
            include_quantized=False,
            quantize_experts=False,
            hessian_refine=False,
            target_bpw=None,
            streaming=False,
            no_preserve_mtp=False,
            allow_low_memory=True,
            force=False,
        )
        with patch.object(
            sym_block_int, "quantize_checkpoint", return_value=fake_qcfg
        ) as mock_quant:
            rc = quantize_command(args)
        assert rc == 0
        mock_quant.assert_called_once()
        assert mock_quant.call_args[0][0] == str(src.resolve())
        assert mock_quant.call_args[0][1] == str(out_dir.resolve())

    @pytest.mark.parametrize(
        "est_exc",
        [
            ValueError("bad safetensors header"),
            KeyError("weight"),
            OSError("unreadable shard"),
            struct.error("truncated header"),
        ],
    )
    def test_quantize_command_fallback_preflight_on_estimator_errors(
        self, tmp_path, capsys, monkeypatch, est_exc
    ):
        import shutil
        from types import SimpleNamespace

        from omlx import sym_block_int
        from omlx.cli import quantize_command

        src = tmp_path / "src-model"
        src.mkdir()
        (src / "config.json").write_text('{"model_type": "llama"}\n')
        (src / "model.safetensors").write_bytes(b"\x00" * 10_000)
        out_dir = tmp_path / "out-model"

        def _fail_estimate(*_a, **_kw):
            raise est_exc

        monkeypatch.setattr(sym_block_int, "estimate_sym_block_int", _fail_estimate)
        monkeypatch.setattr(
            shutil,
            "disk_usage",
            lambda _p: shutil._ntuple_diskusage(total=20_000, used=15_000, free=5_000),
        )
        monkeypatch.setattr(
            "omlx.utils.psutil_compat.virtual_memory",
            lambda: SimpleNamespace(available=64_000_000_000),
        )

        args = argparse.Namespace(
            model_path=str(src),
            output_dir=str(out_dir),
            preset="w6s",
            no_hadamard=False,
            no_mse_clip=False,
            include_quantized=False,
            quantize_experts=False,
            hessian_refine=False,
            target_bpw=None,
            streaming=False,
            no_preserve_mtp=False,
            allow_low_memory=True,
            force=False,
        )
        with patch.object(sym_block_int, "quantize_checkpoint") as mock_quant:
            rc = quantize_command(args)

        assert rc == 1
        mock_quant.assert_not_called()
        err = capsys.readouterr().err
        assert "Traceback" not in err
        assert "Warning:" in err
        assert "Insufficient free disk space" in err

    def test_quantize_command_fallback_preflight_checks_ram_guardrail(
        self, tmp_path, capsys, monkeypatch
    ):
        import shutil

        from omlx import sym_block_int
        from omlx.cli import quantize_command

        src = tmp_path / "src-model"
        src.mkdir()
        (src / "config.json").write_text('{"model_type": "llama"}\n')
        (src / "model.safetensors").write_bytes(b"\x00" * 10_000)
        out_dir = tmp_path / "out-model"

        monkeypatch.setattr(
            sym_block_int,
            "estimate_sym_block_int",
            lambda *_a, **_kw: (_ for _ in ()).throw(ValueError("corrupt header")),
        )
        monkeypatch.setattr(
            shutil,
            "disk_usage",
            lambda _p: shutil._ntuple_diskusage(
                total=100_000_000_000, used=20_000_000_000, free=80_000_000_000
            ),
        )
        monkeypatch.setattr(
            "omlx.utils.psutil_compat.virtual_memory",
            lambda: SimpleNamespace(available=1_000_000),
        )

        args = argparse.Namespace(
            model_path=str(src),
            output_dir=str(out_dir),
            preset="w6s",
            no_hadamard=False,
            no_mse_clip=False,
            include_quantized=False,
            quantize_experts=False,
            hessian_refine=False,
            target_bpw=None,
            streaming=False,
            no_preserve_mtp=False,
            allow_low_memory=False,
            force=False,
        )
        with patch.object(sym_block_int, "quantize_checkpoint") as mock_quant:
            rc = quantize_command(args)

        assert rc == 1
        mock_quant.assert_not_called()
        err = capsys.readouterr().err
        assert "Traceback" not in err
        assert "Warning:" in err
        assert "--allow-low-memory" in err


class TestCli401GuidanceAndKeylessLoopback:
    """Tests for actionable HTTP 401 guidance and keyless loopback CLI commands."""

    @staticmethod
    def _fake_401_response(detail: str):
        resp = MagicMock()
        resp.status_code = 401
        resp.reason = "Unauthorized"
        resp.json.return_value = {"detail": detail}
        resp.text = json.dumps({"detail": detail})
        return resp

    def test_raise_for_http_error_distinguishes_401_causes(self):
        from omlx.cli_models import CLIError, _raise_for_http_error

        with pytest.raises(CLIError) as missing_exc:
            _raise_for_http_error(
                self._fake_401_response("Admin authentication required"),
                has_api_key=False,
            )
        assert "Pass --api-key or set OMLX_API_KEY." in missing_exc.value.message

        with pytest.raises(CLIError) as invalid_exc:
            _raise_for_http_error(
                self._fake_401_response("Invalid API key"),
                has_api_key=True,
            )
        assert "Check the value passed to --api-key or OMLX_API_KEY" in (
            invalid_exc.value.message
        )
        assert "omit it if the server has no API key configured" in (
            invalid_exc.value.message
        )

        with pytest.raises(CLIError) as unconfigured_exc:
            _raise_for_http_error(
                self._fake_401_response(
                    "Admin authentication required: no API key is configured on the server "
                    "(keyless access is only allowed over direct loopback)"
                ),
                has_api_key=False,
            )
        assert "Configure an API key on the server" in unconfigured_exc.value.message
        assert "connect directly over loopback" in unconfigured_exc.value.message

    def test_all_six_cli_model_commands_succeed_keyless_on_unconfigured_loopback(
        self, monkeypatch
    ):
        import asyncio
        from http.server import BaseHTTPRequestHandler, HTTPServer
        from urllib.parse import urlsplit

        from starlette.requests import Request

        import omlx.admin.auth as admin_auth
        from omlx.cli_models import (
            load_command,
            ls_command,
            ps_command,
            pull_command,
            rm_command,
            unload_command,
        )

        gs = SimpleNamespace(
            auth=SimpleNamespace(api_key=None, skip_api_key_verification=False),
            server=SimpleNamespace(host="127.0.0.1", port=8000),
        )
        monkeypatch.setattr(admin_auth, "_get_global_settings", lambda: gs)
        monkeypatch.setattr(admin_auth, "_web_ui_enabled", False)
        monkeypatch.delenv("OMLX_API_KEY", raising=False)

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def _send_json(self, code: int, payload: dict):
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _check_admin(self) -> bool:
                srv_port = int(getattr(self.server, "server_port", 8000))
                path = urlsplit(self.path).path
                req = Request(
                    {
                        "type": "http",
                        "http_version": "1.1",
                        "method": self.command,
                        "scheme": "http",
                        "path": path,
                        "raw_path": path.encode(),
                        "query_string": b"",
                        "root_path": "",
                        "headers": [
                            (key.lower().encode("latin-1"), value.encode("latin-1"))
                            for key, value in self.headers.items()
                        ],
                        "client": self.client_address,
                        "server": ("127.0.0.1", srv_port),
                    }
                )
                try:
                    return asyncio.run(admin_auth.require_admin(req))
                except Exception as exc:
                    status = getattr(exc, "status_code", 401)
                    detail = getattr(exc, "detail", "Admin authentication required")
                    self._send_json(status, {"detail": detail})
                    return False

            def do_GET(self):
                path = urlsplit(self.path).path
                if path == "/health":
                    self._send_json(200, {"status": "ok"})
                    return
                if not self._check_admin():
                    return
                if path == "/admin/api/models":
                    self._send_json(
                        200,
                        {
                            "models": [
                                {
                                    "id": "demo-model",
                                    "loaded": False,
                                    "estimated_size": 1024,
                                }
                            ]
                        },
                    )
                elif path == "/admin/api/activity":
                    self._send_json(200, {"active_models": {"models": []}})
                elif path == "/admin/api/hf/tasks":
                    self._send_json(
                        200,
                        {
                            "tasks": [
                                {
                                    "task_id": "t1",
                                    "status": "completed",
                                    "total_size": 100,
                                    "downloaded_size": 100,
                                }
                            ]
                        },
                    )
                else:
                    self._send_json(404, {"detail": "not found"})

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                if length:
                    self.rfile.read(length)
                if not self._check_admin():
                    return
                path = urlsplit(self.path).path
                if path == "/admin/api/hf/download":
                    self._send_json(
                        200,
                        {
                            "task": {
                                "task_id": "t1",
                                "status": "completed",
                                "total_size": 100,
                                "downloaded_size": 100,
                            }
                        },
                    )
                elif path.endswith("/load"):
                    self._send_json(200, {"message": "Loaded demo-model"})
                elif path.endswith("/unload"):
                    self._send_json(200, {"message": "Unloaded demo-model"})
                else:
                    self._send_json(404, {"detail": "not found"})

            def do_DELETE(self):
                if not self._check_admin():
                    return
                self._send_json(200, {"message": "Removed demo-model"})

        server = HTTPServer(("127.0.0.1", 0), _Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with patch("omlx.cli_models.GlobalSettings.load", return_value=gs):
                assert (
                    ls_command(
                        SimpleNamespace(
                            host="127.0.0.1", port=port, api_key=None, json=False
                        )
                    )
                    == 0
                )
                assert (
                    ps_command(
                        SimpleNamespace(
                            host="127.0.0.1", port=port, api_key=None, json=False
                        )
                    )
                    == 0
                )
                assert (
                    pull_command(
                        SimpleNamespace(
                            host="127.0.0.1",
                            port=port,
                            api_key=None,
                            repo_id="org/demo-model",
                            source="hf",
                            token="",
                        ),
                        poll_interval=0.01,
                    )
                    == 0
                )
                assert (
                    load_command(
                        SimpleNamespace(
                            host="127.0.0.1",
                            port=port,
                            api_key=None,
                            model_id="demo-model",
                        )
                    )
                    == 0
                )
                assert (
                    unload_command(
                        SimpleNamespace(
                            host="127.0.0.1",
                            port=port,
                            api_key=None,
                            model_id="demo-model",
                        )
                    )
                    == 0
                )
                assert (
                    rm_command(
                        SimpleNamespace(
                            host="127.0.0.1",
                            port=port,
                            api_key=None,
                            model_id="demo-model",
                            yes=True,
                        )
                    )
                    == 0
                )

                # Once an API key is configured, keyless CLI calls immediately fail with 401.
                gs.auth.api_key = "configured-key-1234"
                assert (
                    ls_command(
                        SimpleNamespace(
                            host="127.0.0.1", port=port, api_key=None, json=False
                        )
                    )
                    == 0
                )
                # Note: resolve_connection reads gs.auth.api_key when present locally;
                # simulate a separate client with no local settings key.
                empty_gs = SimpleNamespace(
                    auth=SimpleNamespace(api_key=None, skip_api_key_verification=False),
                    server=SimpleNamespace(host="127.0.0.1", port=port),
                )
                with patch(
                    "omlx.cli_models.GlobalSettings.load", return_value=empty_gs
                ):
                    assert (
                        ls_command(
                            SimpleNamespace(
                                host="127.0.0.1", port=port, api_key=None, json=False
                            )
                        )
                        == 1
                    )
        finally:
            server.shutdown()
            server.server_close()


class TestCLIStatusAndLogs:
    """Tests for `omlx status`, `omlx logs`, and `/admin/api/logs` access filtering."""

    def test_help_lists_status_and_logs(self):
        main_help = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert main_help.returncode == 0
        assert "status" in main_help.stdout
        assert "logs" in main_help.stdout

        status_help = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "status", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert status_help.returncode == 0
        for flag in ("--json", "--quiet", "--host", "--port", "--api-key"):
            assert flag in status_help.stdout

        logs_help = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "logs", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert logs_help.returncode == 0
        for flag in (
            "--lines",
            "--file",
            "--list-files",
            "--filter",
            "--json",
            "--follow",
            "--interval",
            "--host",
            "--port",
            "--api-key",
        ):
            assert flag in logs_help.stdout

    @pytest.mark.parametrize(
        "argv",
        [
            ["logs", "--lines", "0"],
            ["logs", "--lines", "-5"],
            ["logs", "--interval", "0"],
            ["logs", "--interval", "-1.5"],
            ["logs", "--follow", "--list-files"],
            ["logs", "--follow", "--file", "server.log.2026-12-17"],
        ],
    )
    def test_logs_cli_rejects_invalid_args_before_http(self, argv):
        from omlx import cli

        with (
            patch.object(sys, "argv", ["omlx", *argv]),
            patch("requests.request") as mock_request,
            pytest.raises(SystemExit) as exc_info,
        ):
            cli.main()
        assert exc_info.value.code == 2
        mock_request.assert_not_called()

    def test_cli_dispatches_status_and_logs(self):
        from omlx import cli, cli_models

        captured: dict[str, object] = {}

        def _capture(name):
            def _fn(args):
                captured["name"] = name
                captured["args"] = args
                return 0

            return _fn

        with (
            patch.object(
                sys,
                "argv",
                ["omlx", "status", "--json", "--host", "127.0.0.1", "--port", "9000"],
            ),
            patch.object(cli_models, "status_command", _capture("status")),
            pytest.raises(SystemExit) as exc_info,
        ):
            cli.main()
        assert exc_info.value.code == 0
        assert captured["name"] == "status"
        assert captured["args"].json is True
        assert captured["args"].port == 9000

        with (
            patch.object(
                sys,
                "argv",
                [
                    "omlx",
                    "logs",
                    "-n",
                    "50",
                    "-q",
                    "error",
                    "--file",
                    "server.log.2026-12-17",
                    "--json",
                ],
            ),
            patch.object(cli_models, "logs_command", _capture("logs")),
            pytest.raises(SystemExit) as exc_info,
        ):
            cli.main()
        assert exc_info.value.code == 0
        assert captured["name"] == "logs"
        assert captured["args"].lines == 50
        assert captured["args"].filter == "error"
        assert captured["args"].file == "server.log.2026-12-17"
        assert captured["args"].json is True

    def test_status_healthy_human_json_and_quiet(self, capsys):
        from omlx.cli_models import status_command

        health_resp = MagicMock(status_code=200)
        health_resp.json.return_value = {
            "status": "healthy",
            "pid": 4242,
            "engine_pool": {
                "model_count": 3,
                "loaded_count": 1,
                "final_ceiling": 48 * 1024**3,
                "current_model_memory": 8 * 1024**3,
            },
        }
        health_resp.raise_for_status.return_value = None

        status_resp = MagicMock(status_code=200, headers={})
        status_resp.json.return_value = {
            "status": "ok",
            "version": "0.9.0",
            "uptime_seconds": 3665,
            "models_discovered": 3,
            "models_loaded": 1,
            "models_loading": 0,
            "loaded_models": ["qwen3-8b"],
            "total_requests": 42,
            "active_requests": 1,
            "waiting_requests": 2,
            "model_memory_used": 8 * 1024**3,
            "model_memory_max": 48 * 1024**3,
            "model_memory_used_formatted": "8.00GB",
            "model_memory_max_formatted": "48.00GB",
        }

        with (
            patch("omlx.cli_models.requests.get", return_value=health_resp),
            patch("omlx.cli_models.requests.request", return_value=status_resp),
        ):
            rc = status_command(
                SimpleNamespace(
                    host="127.0.0.1", port=8000, api_key="", json=False, quiet=False
                )
            )
            assert rc == 0
            out = capsys.readouterr().out
            assert "healthy" in out
            assert "http://127.0.0.1:8000" in out
            assert "4242" in out
            assert "0.9.0" in out
            assert "1h 1m" in out
            assert "qwen3-8b" in out
            assert "8.00GB / 48.00GB" in out
            assert "1 active, 2 waiting, 42 total" in out

            rc = status_command(
                SimpleNamespace(
                    host="127.0.0.1", port=8000, api_key="", json=True, quiet=False
                )
            )
            assert rc == 0
            payload = json.loads(capsys.readouterr().out)
            assert payload["running"] is True
            assert payload["status"] == "healthy"
            assert payload["url"] == "http://127.0.0.1:8000"
            assert payload["pid"] == 4242
            assert payload["version"] == "0.9.0"
            assert payload["uptime_seconds"] == 3665
            assert payload["loaded_models"] == ["qwen3-8b"]
            assert payload["memory"]["used_formatted"] == "8.00GB"
            assert payload["requests"] == {"active": 1, "waiting": 2, "total": 42}

            rc = status_command(
                SimpleNamespace(
                    host="127.0.0.1", port=8000, api_key="", json=False, quiet=True
                )
            )
            assert rc == 0
            captured = capsys.readouterr()
            assert captured.out == ""
            assert captured.err == ""

    def test_status_loading_state(self, capsys):
        from omlx.cli_models import status_command

        health_resp = MagicMock(status_code=503)
        health_resp.json.return_value = {
            "status": "loading",
            "pid": 5150,
            "engine_pool": {"model_count": 2, "loaded_count": 0},
        }
        status_resp = MagicMock(status_code=200, headers={})
        status_resp.json.return_value = {
            "status": "ok",
            "version": "0.9.0",
            "uptime_seconds": 12,
            "models_discovered": 2,
            "models_loaded": 0,
            "models_loading": 1,
            "loaded_models": [],
            "total_requests": 0,
            "active_requests": 0,
            "waiting_requests": 0,
            "model_memory_used": 0,
            "model_memory_max": None,
            "model_memory_used_formatted": "0B",
            "model_memory_max_formatted": "unlimited",
        }

        with (
            patch("omlx.cli_models.requests.get", return_value=health_resp),
            patch("omlx.cli_models.requests.request", return_value=status_resp),
        ):
            rc = status_command(
                SimpleNamespace(
                    host="127.0.0.1", port=8000, api_key="", json=False, quiet=False
                )
            )
            assert rc == 0
            out = capsys.readouterr().out
            assert "loading" in out
            assert "5150" in out
            assert "1 loading" in out

            rc = status_command(
                SimpleNamespace(
                    host="127.0.0.1", port=8000, api_key="", json=True, quiet=False
                )
            )
            assert rc == 0
            payload = json.loads(capsys.readouterr().out)
            assert payload["running"] is True
            assert payload["status"] == "loading"
            assert payload["pid"] == 5150

    def test_status_stopped_state_and_quiet(self, capsys):
        import requests as req_mod

        from omlx.cli_models import status_command

        with patch(
            "omlx.cli_models.requests.get",
            side_effect=req_mod.ConnectionError("refused"),
        ):
            rc = status_command(
                SimpleNamespace(
                    host="127.0.0.1", port=8000, api_key="", json=False, quiet=False
                )
            )
            assert rc == 1
            out = capsys.readouterr().out
            assert "stopped" in out.lower()
            assert "http://127.0.0.1:8000" in out

            rc = status_command(
                SimpleNamespace(
                    host="127.0.0.1", port=8000, api_key="", json=True, quiet=False
                )
            )
            assert rc == 1
            payload = json.loads(capsys.readouterr().out)
            assert payload == {
                "running": False,
                "status": "stopped",
                "url": "http://127.0.0.1:8000",
                "pid": None,
                "version": None,
                "uptime_seconds": None,
                "loaded_models": [],
                "memory": None,
                "requests": None,
            }

            rc = status_command(
                SimpleNamespace(
                    host="127.0.0.1", port=8000, api_key="", json=False, quiet=True
                )
            )
            assert rc == 1
            captured = capsys.readouterr()
            assert captured.out == ""
            assert captured.err == ""

    def test_status_health_ok_but_api_status_401(self, capsys):
        from omlx.cli_models import status_command

        health_resp = MagicMock(status_code=200)
        health_resp.json.return_value = {"status": "healthy", "pid": 9001}
        health_resp.raise_for_status.return_value = None

        unauth_resp = MagicMock(status_code=401, reason="Unauthorized", text="")
        unauth_resp.json.return_value = {"detail": "Invalid API key"}

        with (
            patch("omlx.cli_models.requests.get", return_value=health_resp),
            patch("omlx.cli_models.requests.request", return_value=unauth_resp),
        ):
            rc = status_command(
                SimpleNamespace(
                    host="127.0.0.1", port=8000, api_key="bad", json=False, quiet=False
                )
            )
            assert rc == 0
            captured = capsys.readouterr()
            assert "healthy" in captured.out
            assert "9001" in captured.out
            assert "HTTP 401" in captured.err
            assert "--api-key" in captured.err

    def test_logs_options_and_errors(self, capsys):
        from omlx.cli_models import logs_command

        resp_ok = MagicMock(status_code=200, headers={"ETag": '"e1"'})
        resp_ok.json.return_value = {
            "logs": "2026-12-17 ERROR boom\n",
            "total_lines": 50,
            "log_file": "server.log.2026-12-17",
            "available_files": ["server.log", "server.log.2026-12-17"],
        }

        with patch(
            "omlx.cli_models.requests.request", return_value=resp_ok
        ) as mock_req:
            rc = logs_command(
                SimpleNamespace(
                    host="127.0.0.1",
                    port=8000,
                    api_key="",
                    lines=20000,
                    file="server.log.2026-12-17",
                    list_files=False,
                    filter="error",
                    json=False,
                    follow=False,
                    interval=1.0,
                )
            )
            assert rc == 0
            assert capsys.readouterr().out == "2026-12-17 ERROR boom\n"
            assert mock_req.call_args.kwargs["params"] == {
                "lines": 10000,
                "file": "server.log.2026-12-17",
                "q": "error",
            }

            rc = logs_command(
                SimpleNamespace(
                    host="127.0.0.1",
                    port=8000,
                    api_key="",
                    lines=50,
                    file=None,
                    list_files=True,
                    filter=None,
                    json=False,
                    follow=False,
                    interval=1.0,
                )
            )
            assert rc == 0
            assert capsys.readouterr().out == "server.log\nserver.log.2026-12-17\n"

            rc = logs_command(
                SimpleNamespace(
                    host="127.0.0.1",
                    port=8000,
                    api_key="",
                    lines=50,
                    file=None,
                    list_files=False,
                    filter=None,
                    json=True,
                    follow=False,
                    interval=1.0,
                )
            )
            assert rc == 0
            parsed = json.loads(capsys.readouterr().out)
            assert parsed["log_file"] == "server.log.2026-12-17"
            assert parsed["total_lines"] == 50

        resp_401 = MagicMock(status_code=401, reason="Unauthorized", text="")
        resp_401.json.return_value = {"detail": "Invalid API key"}
        with patch("omlx.cli_models.requests.request", return_value=resp_401):
            rc = logs_command(
                SimpleNamespace(
                    host="127.0.0.1",
                    port=8000,
                    api_key="wrong",
                    lines=50,
                    file=None,
                    list_files=False,
                    filter=None,
                    json=False,
                    follow=False,
                    interval=1.0,
                )
            )
            assert rc == 1
            err = capsys.readouterr().err
            assert "HTTP 401" in err
            assert "--api-key" in err

        resp_404 = MagicMock(status_code=404, reason="Not Found", text="")
        resp_404.json.return_value = {"detail": "Log file not found: missing.log"}
        with patch("omlx.cli_models.requests.request", return_value=resp_404):
            rc = logs_command(
                SimpleNamespace(
                    host="127.0.0.1",
                    port=8000,
                    api_key="",
                    lines=50,
                    file="missing.log",
                    list_files=False,
                    filter=None,
                    json=False,
                    follow=False,
                    interval=1.0,
                )
            )
            assert rc == 1
            assert "HTTP 404" in capsys.readouterr().err

    def test_logs_empty_states_and_json(self, capsys):
        from omlx.cli_models import logs_command

        def _base_args(**overrides):
            defaults = {
                "host": "127.0.0.1",
                "port": 8000,
                "api_key": "",
                "lines": 100,
                "file": None,
                "list_files": False,
                "filter": None,
                "json": False,
                "follow": False,
                "interval": 1.0,
            }
            defaults.update(overrides)
            return SimpleNamespace(**defaults)

        # 1. Empty --list-files: notice on stderr, clean stdout; --json unchanged
        resp_no_files = MagicMock(status_code=200, headers={"ETag": '"e0"'})
        resp_no_files.json.return_value = {
            "logs": "",
            "total_lines": 0,
            "log_file": "server.log",
            "available_files": [],
        }
        with patch("omlx.cli_models.requests.request", return_value=resp_no_files):
            assert logs_command(_base_args(list_files=True)) == 0
            captured = capsys.readouterr()
            assert captured.out == ""
            assert "No log files found." in captured.err
            assert "omlx serve" in captured.err

            assert logs_command(_base_args(list_files=True, json=True)) == 0
            captured = capsys.readouterr()
            assert captured.err == ""
            assert json.loads(captured.out) == {"available_files": []}

            # 2. Missing log files (total_lines == 0, available_files == [])
            assert logs_command(_base_args()) == 0
            captured = capsys.readouterr()
            assert captured.out == ""
            assert "No log files found." in captured.err

            # --json stays untouched
            assert logs_command(_base_args(json=True)) == 0
            captured = capsys.readouterr()
            assert captured.err == ""
            assert json.loads(captured.out) == {
                "logs": "",
                "total_lines": 0,
                "log_file": "server.log",
                "available_files": [],
            }

        # 3. Empty log file (total_lines == 0, available_files non-empty)
        resp_empty_file = MagicMock(status_code=200, headers={"ETag": '"e1"'})
        resp_empty_file.json.return_value = {
            "logs": "",
            "total_lines": 0,
            "log_file": "server.log",
            "available_files": ["server.log"],
        }
        with patch("omlx.cli_models.requests.request", return_value=resp_empty_file):
            assert logs_command(_base_args()) == 0
            captured = capsys.readouterr()
            assert captured.out == ""
            assert "Log file 'server.log' is empty." in captured.err
            assert "omlx logs --list-files" in captured.err

        # 4. Zero -q filter matches (total_lines > 0, empty logs)
        resp_no_match = MagicMock(status_code=200, headers={"ETag": '"e2"'})
        resp_no_match.json.return_value = {
            "logs": "",
            "total_lines": 42,
            "log_file": "server.log",
            "available_files": ["server.log"],
        }
        with patch("omlx.cli_models.requests.request", return_value=resp_no_match):
            assert logs_command(_base_args(filter="needle")) == 0
            captured = capsys.readouterr()
            assert captured.out == ""
            assert "No log lines matching 'needle' in server.log." in captured.err
            assert "omlx logs" in captured.err

            assert logs_command(_base_args(filter="needle", json=True)) == 0
            captured = capsys.readouterr()
            assert captured.err == ""
            assert json.loads(captured.out)["total_lines"] == 42

    def test_logs_follow_etag_304_growth_rotation_and_interrupt(self, capsys):
        from omlx.cli_models import logs_command

        resp_initial = MagicMock(status_code=200, headers={"ETag": '"etag-1"'})
        resp_initial.json.return_value = {
            "logs": "line 1\nline 2\n",
            "total_lines": 2,
            "log_file": "server.log",
            "available_files": ["server.log"],
        }

        resp_304 = MagicMock(status_code=304, headers={"ETag": '"etag-1"'})
        resp_304.json.side_effect = ValueError("empty")

        resp_grown = MagicMock(status_code=200, headers={"ETag": '"etag-2"'})
        resp_grown.json.return_value = {
            "logs": "line 1\nline 2\nline 3\n",
            "total_lines": 3,
            "log_file": "server.log",
            "available_files": ["server.log"],
        }

        resp_rotated = MagicMock(status_code=200, headers={"ETag": '"etag-3"'})
        resp_rotated.json.return_value = {
            "logs": "rotated 1\n",
            "total_lines": 1,
            "log_file": "server.log",
            "available_files": ["server.log", "server.log.2026-12-17"],
        }

        sleep_calls = 0

        def _fake_sleep(_interval):
            nonlocal sleep_calls
            sleep_calls += 1
            if sleep_calls >= 4:
                raise KeyboardInterrupt

        with (
            patch(
                "omlx.cli_models.requests.request",
                side_effect=[resp_initial, resp_304, resp_grown, resp_rotated],
            ) as mock_req,
            patch("omlx.cli_models.time.sleep", side_effect=_fake_sleep),
        ):
            rc = logs_command(
                SimpleNamespace(
                    host="127.0.0.1",
                    port=8000,
                    api_key="",
                    lines=100,
                    file=None,
                    list_files=False,
                    filter=None,
                    json=False,
                    follow=True,
                    interval=0.25,
                )
            )

        assert rc == 0
        assert capsys.readouterr().out == "line 1\nline 2\nline 3\nrotated 1\n"
        assert mock_req.call_count == 4
        assert "If-None-Match" not in mock_req.call_args_list[0].kwargs["headers"]
        assert (
            mock_req.call_args_list[1].kwargs["headers"]["If-None-Match"] == '"etag-1"'
        )
        assert (
            mock_req.call_args_list[2].kwargs["headers"]["If-None-Match"] == '"etag-1"'
        )
        assert (
            mock_req.call_args_list[3].kwargs["headers"]["If-None-Match"] == '"etag-2"'
        )

    def test_admin_stats_access_filter_suppresses_logs_endpoint(self):
        import logging

        from omlx.logging_config import AdminStatsAccessFilter

        access_filter = AdminStatsAccessFilter()
        logs_record = logging.LogRecord(
            name="uvicorn.access",
            level=logging.INFO,
            pathname="",
            lineno=0,
            msg='127.0.0.1 - "GET /admin/api/logs?lines=100 HTTP/1.1" 304',
            args=(),
            exc_info=None,
        )
        health_record = logging.LogRecord(
            name="uvicorn.access",
            level=logging.INFO,
            pathname="",
            lineno=0,
            msg='127.0.0.1 - "GET /health HTTP/1.1" 200',
            args=(),
            exc_info=None,
        )
        assert access_filter.filter(logs_record) is False
        assert access_filter.filter(health_record) is True
