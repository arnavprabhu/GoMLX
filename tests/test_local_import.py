# SPDX-License-Identifier: Apache-2.0
"""Tests for local model import (core module, admin API, symlink deletion, and CLI)."""

from __future__ import annotations

import errno
import http.server
import json
import math
import os
import struct
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException

import omlx.admin.routes as admin_routes
from omlx.admin.local_import import (
    LocalImportError,
    execute_local_import,
    plan_local_import,
    validate_user_repo,
)
from omlx.cli_models import _is_loopback_server_url, import_command
from omlx.model_discovery import discover_models
from omlx.settings import GlobalSettings


def _gguf_value(value) -> bytes:
    if isinstance(value, int):
        return struct.pack("<II", 4, value)
    if isinstance(value, float):
        return struct.pack("<If", 6, value)
    if isinstance(value, str):
        data = value.encode()
        return struct.pack("<IQ", 8, len(data)) + data
    if all(isinstance(item, str) for item in value):
        items = b"".join(
            struct.pack("<Q", len(item.encode())) + item.encode() for item in value
        )
        return struct.pack("<IIQ", 9, 8, len(value)) + items
    if value and all(isinstance(item, bool) for item in value):
        items = b"".join(struct.pack("<?", item) for item in value)
        return struct.pack("<IIQ", 9, 7, len(value)) + items
    items = b"".join(struct.pack("<i", item) for item in value)
    return struct.pack("<IIQ", 9, 5, len(value)) + items


@pytest.fixture
def write_gguf():
    def write(path: Path, metadata: dict, size: int = 0, tensors=()) -> Path:
        header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(metadata))
        for key, value in metadata.items():
            header += struct.pack("<Q", len(key)) + key.encode() + _gguf_value(value)
        data = b""
        for name, shape in tensors:
            header += struct.pack("<Q", len(name)) + name.encode()
            header += struct.pack(f"<I{len(shape)}QI", len(shape), *shape, 0)
            header += struct.pack("<Q", len(data))
            data += b"\0" * (4 * math.prod(shape))
        if tensors:
            header += b"\0" * (-len(header) % 32)
        header += data
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(header + b"\0" * max(0, size - len(header)))
        return path

    return write


def _make_mlx_dir(path: Path, *, model_type: str = "llama") -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(
        json.dumps({"model_type": model_type, "hidden_size": 64}),
        encoding="utf-8",
    )
    (path / "model.safetensors").write_bytes(b"weights-data-1234")
    return path


class TestValidateUserRepo:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("my-model", ("my-model",)),
            ("local/my-model", ("local", "my-model")),
            ("  org/Model_v1.0  ", ("org", "Model_v1.0")),
        ],
    )
    def test_valid_user_repo(self, raw, expected):
        assert validate_user_repo(raw) == expected

    @pytest.mark.parametrize(
        "raw",
        [
            "",
            "   ",
            "../evil",
            "local/../evil",
            "..",
            ".",
            "/abs/path",
            "trailing/",
            "a/b/c",
            ".hidden",
            "local/.hidden",
            "local\\evil",
            "bad:name",
            "null\x00byte",
        ],
    )
    def test_invalid_user_repo_rejected(self, raw):
        with pytest.raises(LocalImportError) as exc_info:
            validate_user_repo(raw)
        assert exc_info.value.status_code == 400


class TestPlanAndExecuteLocalImport:
    @pytest.mark.parametrize("mode", ["symbolic-link", "hard-link", "copy"])
    def test_import_single_gguf_all_modes(self, tmp_path, write_gguf, mode):
        src_dir = tmp_path / "downloads"
        gguf_file = write_gguf(
            src_dir / "Qwen3-8B-Q4_K_M.gguf",
            {"general.architecture": "qwen3"},
            size=256,
        )
        models_dir = tmp_path / "models"
        models_dir.mkdir()

        plan = plan_local_import(gguf_file, models_dir, mode=mode)
        assert plan.format == "gguf"
        assert plan.mode == mode
        assert plan.model_id == "Qwen3-8B-Q4_K_M"
        assert plan.destination_path == models_dir / "Qwen3-8B-Q4_K_M"
        assert not plan.destination_path.exists()

        execute_local_import(plan)

        dest_file = plan.destination_path / "Qwen3-8B-Q4_K_M.gguf"
        assert dest_file.exists()
        assert not plan.destination_path.is_symlink()
        if mode == "symbolic-link":
            assert dest_file.is_symlink()
            assert dest_file.resolve() == gguf_file.resolve()
        elif mode == "hard-link":
            assert not dest_file.is_symlink()
            assert os.stat(dest_file).st_ino == os.stat(gguf_file).st_ino
        else:
            assert not dest_file.is_symlink()
            assert os.stat(dest_file).st_ino != os.stat(gguf_file).st_ino
            assert dest_file.read_bytes() == gguf_file.read_bytes()

    def test_import_sharded_gguf_with_mmproj(self, tmp_path, write_gguf):
        src_dir = tmp_path / "sharded"
        shard1 = write_gguf(
            src_dir / "BigModel-Q4_K_M-00001-of-00002.gguf",
            {"general.architecture": "llama"},
            size=128,
        )
        shard2 = write_gguf(
            src_dir / "BigModel-Q4_K_M-00002-of-00002.gguf",
            {"general.architecture": "llama"},
            size=128,
        )
        mmproj = write_gguf(
            src_dir / "mmproj-bf16.gguf",
            {"general.architecture": "clip"},
            size=64,
        )
        models_dir = tmp_path / "models"
        models_dir.mkdir()

        # Passing shard 2 should still discover all shards + mmproj
        plan = plan_local_import(
            shard2, models_dir, mode="symbolic-link", user_repo="local/big-vlm"
        )
        assert plan.format == "gguf"
        assert plan.model_id == "BigModel-Q4_K_M"
        assert plan.destination_path == models_dir / "local" / "big-vlm"
        planned_sources = {item.source for item in plan.files}
        assert planned_sources == {shard1.resolve(), shard2.resolve(), mmproj.resolve()}

        execute_local_import(plan)
        for name in (shard1.name, shard2.name, mmproj.name):
            assert (plan.destination_path / name).is_symlink()

    def test_incomplete_sharded_gguf_rejected(self, tmp_path, write_gguf):
        src_dir = tmp_path / "broken"
        shard1 = write_gguf(
            src_dir / "BigModel-Q4_K_M-00001-of-00003.gguf",
            {"general.architecture": "llama"},
            size=128,
        )
        models_dir = tmp_path / "models"
        models_dir.mkdir()

        with pytest.raises(LocalImportError) as exc_info:
            plan_local_import(shard1, models_dir)
        assert exc_info.value.status_code == 400
        assert "missing shard" in str(exc_info.value).lower()

    def test_import_gguf_folder(self, tmp_path, write_gguf):
        src_dir = tmp_path / "gguf-repo"
        write_gguf(
            src_dir / "Tiny-Q4_K_M.gguf", {"general.architecture": "llama"}, size=128
        )
        write_gguf(
            src_dir / "mmproj-f16.gguf", {"general.architecture": "clip"}, size=64
        )
        models_dir = tmp_path / "models"
        models_dir.mkdir()

        plan = plan_local_import(src_dir, models_dir, mode="symbolic-link")
        assert plan.format == "gguf"
        assert plan.model_id == "Tiny-Q4_K_M"
        assert plan.destination_path == models_dir / "gguf-repo"

        execute_local_import(plan)
        assert not plan.destination_path.is_symlink()
        assert (plan.destination_path / "Tiny-Q4_K_M.gguf").is_symlink()
        assert (plan.destination_path / "mmproj-f16.gguf").is_symlink()

    @pytest.mark.parametrize("mode", ["symbolic-link", "hard-link", "copy"])
    def test_import_mlx_directory_all_modes(self, tmp_path, mode):
        src_dir = _make_mlx_dir(tmp_path / "external" / "my-mlx-model")
        models_dir = tmp_path / "models"
        models_dir.mkdir()

        plan = plan_local_import(
            src_dir, models_dir, mode=mode, user_repo="local/custom-mlx"
        )
        assert plan.format == "mlx"
        assert plan.model_id == "custom-mlx"
        assert plan.destination_path == models_dir / "local" / "custom-mlx"

        execute_local_import(plan)
        dest = plan.destination_path
        assert (dest / "config.json").is_file()
        assert (dest / "model.safetensors").is_file()
        if mode == "symbolic-link":
            assert dest.is_symlink()
            assert dest.resolve() == src_dir.resolve()
        elif mode == "hard-link":
            assert not dest.is_symlink()
            assert (
                os.stat(dest / "model.safetensors").st_ino
                == os.stat(src_dir / "model.safetensors").st_ino
            )
        else:
            assert not dest.is_symlink()
            assert (
                os.stat(dest / "model.safetensors").st_ino
                != os.stat(src_dir / "model.safetensors").st_ino
            )

    def test_existing_destination_requires_overwrite(self, tmp_path):
        src_dir = _make_mlx_dir(tmp_path / "src-model")
        models_dir = tmp_path / "models"
        existing = _make_mlx_dir(models_dir / "src-model")
        (existing / "marker.txt").write_text("old", encoding="utf-8")

        with pytest.raises(LocalImportError) as exc_info:
            plan_local_import(src_dir, models_dir, mode="copy", overwrite=False)
        assert exc_info.value.status_code == 409
        assert "--overwrite" in str(exc_info.value)

        plan = plan_local_import(src_dir, models_dir, mode="copy", overwrite=True)
        execute_local_import(plan)
        assert not (models_dir / "src-model" / "marker.txt").exists()
        assert (models_dir / "src-model" / "config.json").is_file()

    def test_invalid_inputs_rejected(self, tmp_path, write_gguf):
        models_dir = tmp_path / "models"
        models_dir.mkdir()

        # Non-existent path -> 404
        with pytest.raises(LocalImportError) as exc_info:
            plan_local_import(tmp_path / "does-not-exist", models_dir)
        assert exc_info.value.status_code == 404

        # Unsupported file type -> 400
        txt = tmp_path / "notes.txt"
        txt.write_text("hello", encoding="utf-8")
        with pytest.raises(LocalImportError) as exc_info:
            plan_local_import(txt, models_dir)
        assert exc_info.value.status_code == 400

        # Standalone mmproj -> 400
        mmproj = write_gguf(
            tmp_path / "mmproj-bf16.gguf",
            {"general.architecture": "clip"},
            size=64,
        )
        with pytest.raises(LocalImportError) as exc_info:
            plan_local_import(mmproj, models_dir)
        assert exc_info.value.status_code == 400

        # Corrupt .gguf -> 400
        bad_gguf = tmp_path / "corrupt.gguf"
        bad_gguf.write_bytes(b"NOT_A_GGUF_FILE")
        with pytest.raises(LocalImportError) as exc_info:
            plan_local_import(bad_gguf, models_dir)
        assert exc_info.value.status_code == 400

        # Directory without config.json or GGUFs -> 400
        empty_dir = tmp_path / "empty-dir"
        empty_dir.mkdir()
        with pytest.raises(LocalImportError) as exc_info:
            plan_local_import(empty_dir, models_dir)
        assert exc_info.value.status_code == 400

    def test_cross_device_hard_link_error_and_cleanup(self, tmp_path, write_gguf):
        gguf_file = write_gguf(
            tmp_path / "Model-Q4.gguf",
            {"general.architecture": "llama"},
            size=128,
        )
        models_dir = tmp_path / "models"
        models_dir.mkdir()

        plan = plan_local_import(gguf_file, models_dir, mode="hard-link")
        with (
            patch(
                "os.link", side_effect=OSError(errno.EXDEV, "Invalid cross-device link")
            ),
            pytest.raises(LocalImportError) as exc_info,
        ):
            execute_local_import(plan)

        assert exc_info.value.status_code == 400
        msg = str(exc_info.value)
        assert "--symbolic-link" in msg and "--copy" in msg
        assert not plan.destination_path.exists()


class TestAdminImportEndpointAndSymlinkDelete:
    @staticmethod
    def _make_settings(tmp_path: Path) -> GlobalSettings:
        base_path = tmp_path / "base"
        base_path.mkdir(exist_ok=True)
        models_dir = tmp_path / "models"
        models_dir.mkdir(exist_ok=True)
        settings = GlobalSettings(base_path=base_path)
        settings.model.model_dirs = [str(models_dir)]
        return settings

    @pytest.mark.asyncio
    async def test_import_dry_run_makes_no_changes(self, tmp_path):
        settings = self._make_settings(tmp_path)
        models_dir = settings.model.get_model_dir(settings.base_path)
        src_dir = _make_mlx_dir(tmp_path / "external" / "qwen-local")

        mock_pool = MagicMock()
        with (
            patch.object(admin_routes, "_get_global_settings", return_value=settings),
            patch.object(admin_routes, "_get_engine_pool", return_value=mock_pool),
            patch.object(
                admin_routes, "_reload_models", new_callable=AsyncMock
            ) as mock_reload,
        ):
            req = admin_routes.ImportModelRequest(
                path=str(src_dir),
                mode="symbolic-link",
                user_repo="local/qwen-local",
                dry_run=True,
            )
            resp = await admin_routes.import_local_model(req, is_admin=True)

        assert resp["status"] == "ok"
        assert resp["dry_run"] is True
        assert resp["reloaded"] is False
        assert resp["format"] == "mlx"
        assert resp["mode"] == "symbolic-link"
        assert resp["model_id"] == "qwen-local"
        assert resp["destination_path"] == str(models_dir / "local" / "qwen-local")
        assert not (models_dir / "local").exists()
        mock_reload.assert_not_called()

    @pytest.mark.asyncio
    async def test_import_mlx_reloads_and_discovers_then_deletes_symlink_safely(
        self, tmp_path
    ):
        settings = self._make_settings(tmp_path)
        models_dir = settings.model.get_model_dir(settings.base_path)
        # Put source inside a simulated external LM Studio path to ensure unlinking
        # a symlink inside the managed model_dir is not blocked by read-only checks.
        external_dir = _make_mlx_dir(tmp_path / "lmstudio" / "models" / "my-mlx")

        mock_pool = MagicMock()
        mock_pool.get_entry.return_value = None
        mock_pool.get_loaded_model_ids.return_value = []
        mock_pool._entries = {}
        mock_settings_mgr = MagicMock()
        mock_settings_mgr.get_pinned_model_ids.return_value = []

        with (
            patch.object(admin_routes, "_get_global_settings", return_value=settings),
            patch.object(admin_routes, "_get_engine_pool", return_value=mock_pool),
            patch.object(
                admin_routes, "_get_settings_manager", return_value=mock_settings_mgr
            ),
            patch.object(
                admin_routes,
                "_reload_models",
                new_callable=AsyncMock,
                return_value=(True, "Re-discovered 1 models from 1 directory"),
            ) as mock_reload,
            patch.object(
                settings,
                "get_lmstudio_models_dir",
                return_value=(tmp_path / "lmstudio" / "models").resolve(),
            ),
        ):
            req = admin_routes.ImportModelRequest(
                path=str(external_dir),
                mode="symbolic-link",
                user_repo="local/my-mlx",
            )
            resp = await admin_routes.import_local_model(req, is_admin=True)

            assert resp["status"] == "ok"
            assert resp["reloaded"] is True
            assert resp["model_id"] == "my-mlx"
            mock_reload.assert_awaited_once()

            discovered = discover_models(models_dir)
            assert "my-mlx" in discovered

            dest_link = models_dir / "local" / "my-mlx"
            assert dest_link.is_symlink()

            # Deleting the symlinked model must unlink only the symlink and keep external_dir intact
            del_resp = await admin_routes.delete_hf_model(
                model_name="my-mlx", is_admin=True
            )
            assert del_resp["success"] is True
            assert not dest_link.exists() and not dest_link.is_symlink()
            # Empty org folder cleaned up
            assert not (models_dir / "local").exists()
            # Original external model untouched
            assert (external_dir / "config.json").is_file()
            assert (external_dir / "model.safetensors").is_file()

    @pytest.mark.asyncio
    async def test_import_gguf_symlink_discovers_and_deletes_without_removing_source(
        self, tmp_path, write_gguf
    ):
        settings = self._make_settings(tmp_path)
        models_dir = settings.model.get_model_dir(settings.base_path)
        gguf_root = tmp_path / "base" / "gguf"

        external_dir = tmp_path / "external_gguf"
        src_gguf = write_gguf(
            external_dir / "Demo-Q4_K_M.gguf",
            {"general.architecture": "llama"},
            size=256,
        )
        src_mmproj = write_gguf(
            external_dir / "mmproj-bf16.gguf",
            {"general.architecture": "clip"},
            size=64,
        )

        mock_pool = MagicMock()
        mock_pool.get_loaded_model_ids.return_value = []
        mock_pool._entries = {}
        mock_settings_mgr = MagicMock()
        mock_settings_mgr.get_pinned_model_ids.return_value = []

        with (
            patch.object(admin_routes, "_get_global_settings", return_value=settings),
            patch.object(admin_routes, "_get_engine_pool", return_value=mock_pool),
            patch.object(
                admin_routes, "_get_settings_manager", return_value=mock_settings_mgr
            ),
            patch.object(
                admin_routes,
                "_reload_models",
                new_callable=AsyncMock,
                return_value=(True, "Re-discovered 1 models from 1 directory"),
            ),
        ):
            req = admin_routes.ImportModelRequest(
                path=str(src_gguf),
                mode="symbolic-link",
            )
            resp = await admin_routes.import_local_model(req, is_admin=True)
            assert resp["model_id"] == "Demo-Q4_K_M"

            discovered = discover_models(models_dir, gguf_root=gguf_root)
            assert "Demo-Q4_K_M" in discovered
            entry = discovered["Demo-Q4_K_M"]
            mock_pool.get_entry.return_value = entry

            del_resp = await admin_routes.delete_hf_model(
                model_name="Demo-Q4_K_M", is_admin=True
            )
            assert del_resp["success"] is True
            assert not (models_dir / "Demo-Q4_K_M").exists()
            # Original external GGUF and mmproj remain intact!
            assert src_gguf.is_file()
            assert src_mmproj.is_file()

    @pytest.mark.asyncio
    async def test_import_endpoint_returns_409_on_conflict(self, tmp_path):
        settings = self._make_settings(tmp_path)
        models_dir = settings.model.get_model_dir(settings.base_path)
        src_dir = _make_mlx_dir(tmp_path / "external" / "dup-model")
        _make_mlx_dir(models_dir / "dup-model")

        with (
            patch.object(admin_routes, "_get_global_settings", return_value=settings),
            patch.object(admin_routes, "_get_engine_pool", return_value=MagicMock()),
        ):
            req = admin_routes.ImportModelRequest(path=str(src_dir), mode="copy")
            with pytest.raises(HTTPException) as exc_info:
                await admin_routes.import_local_model(req, is_admin=True)
        assert exc_info.value.status_code == 409


class TestCLIImportCommand:
    @pytest.mark.parametrize(
        ("url", "expected"),
        [
            ("http://127.0.0.1:8000", True),
            ("http://localhost:8000", True),
            ("http://[::1]:8000", True),
            ("http://127.0.0.2:8000", True),
            ("http://192.168.1.50:8000", False),
            ("https://remote.example.com:8000", False),
            ("http://10.0.0.5:8000", False),
        ],
    )
    def test_is_loopback_server_url(self, url, expected):
        assert _is_loopback_server_url(url) is expected

    def test_cli_import_help_shows_all_flags(self):
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "import", "--help"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert result.returncode == 0
        for flag in (
            "--symbolic-link",
            "--hard-link",
            "--copy",
            "--user-repo",
            "--dry-run",
            "--overwrite",
            "--json",
            "--host",
            "--port",
            "--api-key",
        ):
            assert flag in result.stdout

    def test_cli_import_mutually_exclusive_modes(self):
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "omlx.cli",
                "import",
                "/tmp/m.gguf",
                "--copy",
                "--symbolic-link",
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert result.returncode != 0
        assert "not allowed with argument" in result.stderr

    def test_cli_import_rejects_remote_host(self, capsys):
        args = SimpleNamespace(
            path="/tmp/model.gguf",
            mode="symbolic-link",
            user_repo=None,
            dry_run=False,
            overwrite=False,
            json=False,
            host="192.168.1.50",
            port=8000,
            api_key=None,
        )
        rc = import_command(args)
        assert rc == 1
        err = capsys.readouterr().err
        assert "remote server" in err.lower()

    def test_cli_import_end_to_end_local_http_server(self, tmp_path, capsys):
        received: list[dict] = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def do_GET(self):
                if self.path == "/health":
                    body = json.dumps({"status": "ok"}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self):
                if self.path == "/admin/api/models/import":
                    length = int(self.headers.get("Content-Length", "0"))
                    payload = json.loads(self.rfile.read(length))
                    received.append(payload)
                    resp = {
                        "status": "ok",
                        "dry_run": payload["dry_run"],
                        "reloaded": not payload["dry_run"],
                        "format": "mlx",
                        "mode": payload["mode"],
                        "model_id": "my-model",
                        "model_ids": ["my-model"],
                        "source_path": payload["path"],
                        "source_files": [payload["path"] + "/config.json"],
                        "destination_path": "/tmp/models/local/my-model",
                        "message": "ok",
                    }
                    body = json.dumps(resp).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

        server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            # 1. Human-readable dry-run
            args = SimpleNamespace(
                path=str(tmp_path / "mlx-src"),
                mode="copy",
                user_repo="local/my-model",
                dry_run=True,
                overwrite=False,
                json=False,
                host="127.0.0.1",
                port=port,
                api_key="",
            )
            rc = import_command(args)
            assert rc == 0
            out = capsys.readouterr().out
            assert "Dry run" in out
            assert "my-model" in out
            assert "/tmp/models/local/my-model" in out
            assert received[-1]["dry_run"] is True
            assert received[-1]["mode"] == "copy"
            assert received[-1]["user_repo"] == "local/my-model"

            # 2. JSON output for real import
            args.dry_run = False
            args.json = True
            rc = import_command(args)
            assert rc == 0
            parsed = json.loads(capsys.readouterr().out)
            assert parsed["model_id"] == "my-model"
            assert parsed["reloaded"] is True
        finally:
            server.shutdown()
            server.server_close()
