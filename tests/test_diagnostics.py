# SPDX-License-Identifier: Apache-2.0
"""Tests for redacted diagnostic bundles, CLI diagnose bundle, and admin log/diagnostic endpoints."""

from __future__ import annotations

import argparse
import io
import json
import types
import zipfile
from pathlib import Path
from unittest.mock import patch

import pytest

from omlx.diagnostics import (
    MAX_LOG_LINES,
    REDACTED,
    build_diagnostic_bundle,
    clamp_log_lines,
    collect_known_secrets,
    filter_log_lines,
    redact_settings_dict,
    redact_text,
    validate_log_filename,
)
from omlx.settings import GlobalSettings, SubKeyEntry


def _make_settings(tmp_path: Path) -> GlobalSettings:
    settings = GlobalSettings(base_path=tmp_path)
    settings.auth.api_key = "omlx-super-secret-api-key-999"
    settings.auth.secret_key = "omlx-jwt-secret-key-888"
    settings.auth.sub_keys = [
        SubKeyEntry(key="omlx-sub-key-777", name="ci", created_at="2026-01-01")
    ]
    settings.huggingface.token = "hf_supersecrethftoken123456"
    settings.integrations.web_search_brave_api_key = "BSAsupersecretbravekey123456"
    return settings


class TestRedaction:
    def test_redact_settings_dict_scrubs_all_sensitive_fields(self, tmp_path: Path):
        settings = _make_settings(tmp_path)
        raw = settings.to_dict()
        raw["network"]["proxy"] = "http://alice:hunter2@proxy.local:8080"

        redacted = redact_settings_dict(raw)

        assert redacted["auth"]["api_key"] == REDACTED
        assert redacted["auth"]["secret_key"] == REDACTED
        assert redacted["auth"]["sub_keys"][0]["key"] == REDACTED
        assert redacted["auth"]["sub_keys"][0]["name"] == "ci"
        assert redacted["huggingface"]["token"] == REDACTED
        assert redacted["integrations"]["web_search_brave_api_key"] == REDACTED
        assert "hunter2" not in redacted["network"]["proxy"]
        assert REDACTED in redacted["network"]["proxy"]
        # Original dict must not be mutated
        assert raw["auth"]["api_key"] == "omlx-super-secret-api-key-999"

    def test_redact_text_scrubs_headers_tokens_env_and_known_secrets(
        self, tmp_path: Path
    ):
        settings = _make_settings(tmp_path)
        secrets = collect_known_secrets(
            settings,
            environ={"OMLX_API_KEY": "env-api-key-12345"},
        )
        sample = "\n".join(
            [
                "Authorization: Bearer tok_live_abc123456789",
                "authorization=Basic dXNlcjpwYXNz",
                "X-API-Key: direct-header-key-42",
                "OMLX_API_KEY=env-api-key-12345",
                "web_search_brave_api_key=BSAsupersecretbravekey123456",
                "Using api_key='omlx-super-secret-api-key-999' and secret_key=omlx-jwt-secret-key-888",
                "Standalone Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig in request",
                "OpenAI key sk-proj1234567890abcdef and HF hf_supersecrethftoken123456",
                "Normal log line: model loaded in 1.2s",
            ]
        )

        cleaned = redact_text(sample, extra_secrets=secrets)

        for forbidden in (
            "tok_live_abc123456789",
            "dXNlcjpwYXNz",
            "direct-header-key-42",
            "env-api-key-12345",
            "BSAsupersecretbravekey123456",
            "omlx-super-secret-api-key-999",
            "omlx-jwt-secret-key-888",
            "eyJhbGciOiJIUzI1NiJ9.payload.sig",
            "sk-proj1234567890abcdef",
            "hf_supersecrethftoken123456",
        ):
            assert forbidden not in cleaned
        assert REDACTED in cleaned
        assert "Normal log line: model loaded in 1.2s" in cleaned


class TestPathTraversalAndLogHelpers:
    @pytest.mark.parametrize(
        "bad_name",
        [
            "",
            "../server.log",
            "..\\server.log",
            "sub/server.log",
            "sub\\server.log",
            "server..log",
            "server.log\x00.txt",
        ],
    )
    def test_validate_log_filename_rejects_traversal(
        self, tmp_path: Path, bad_name: str
    ):
        with pytest.raises(ValueError, match="Invalid file name"):
            validate_log_filename(bad_name, tmp_path)

    def test_validate_log_filename_rejects_escaping_symlink(self, tmp_path: Path):
        log_dir = tmp_path / "logs"
        log_dir.mkdir()
        outside = tmp_path / "secret.txt"
        outside.write_text("top-secret", encoding="utf-8")
        link = log_dir / "server.log"
        link.symlink_to(outside)

        with pytest.raises(ValueError, match="Invalid file name"):
            validate_log_filename("server.log", log_dir)

    def test_validate_log_filename_accepts_valid_names(self, tmp_path: Path):
        assert validate_log_filename("server.log", tmp_path) == "server.log"
        assert (
            validate_log_filename("server.log.2026-12-10", tmp_path)
            == "server.log.2026-12-10"
        )

    def test_clamp_log_lines_bounds(self):
        assert clamp_log_lines(0) == 1
        assert clamp_log_lines(-50) == 1
        assert clamp_log_lines(2000) == 2000
        assert clamp_log_lines(999999) == MAX_LOG_LINES

    def test_filter_log_lines_case_insensitive(self):
        text = "INFO boot\nERROR Memory_Guard triggered\nINFO ok\n"
        assert (
            filter_log_lines(text, "memory_guard") == "ERROR Memory_Guard triggered\n"
        )
        assert filter_log_lines(text, "missing") == ""
        assert filter_log_lines(text, None) == text


class TestDiagnosticBundle:
    def test_build_bundle_contains_expected_files_and_zero_secrets(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv("OMLX_API_KEY", "env-secret-omlx-key-555")
        settings = _make_settings(tmp_path)
        settings.huggingface.endpoint = (
            f"https://mirror.example/{settings.auth.api_key}/v1"
        )
        home = Path.home()
        log_dir = settings.logging.get_log_dir(settings.base_path)
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / "server.log").write_text(
            "\n".join(
                [
                    "2026-12-10 10:00:00,000 - omlx.server - INFO - [-] - Started server",
                    "2026-12-10 10:00:01,000 - omlx.auth - WARNING - [-] - Rejected Authorization: Bearer bearer-secret-xyz999",
                    f"2026-12-10 10:00:02,000 - omlx.server - ERROR - [-] - Leaked {settings.auth.api_key} and OMLX_API_KEY=env-secret-omlx-key-555",
                    f"2026-12-10 10:00:03,000 - omlx.models - INFO - [-] - Loaded {home}/models/qwen",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        zip_bytes, manifest = build_diagnostic_bundle(settings=settings, lines=100)
        assert zip_bytes is not None
        assert manifest["redacted"] is True
        assert manifest["include_logs"] is True

        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
            names = set(zf.namelist())
            assert {
                "manifest.json",
                "system.json",
                "kernels.json",
                "settings.redacted.json",
                "logs/server.log",
            }.issubset(names)

            all_text = "\n".join(
                zf.read(name).decode("utf-8", errors="replace") for name in names
            )
            for secret in (
                "omlx-super-secret-api-key-999",
                "omlx-jwt-secret-key-888",
                "omlx-sub-key-777",
                "hf_supersecrethftoken123456",
                "BSAsupersecretbravekey123456",
                "env-secret-omlx-key-555",
                "bearer-secret-xyz999",
                str(home),
            ):
                assert secret not in all_text

            settings_json = json.loads(zf.read("settings.redacted.json"))
            assert settings_json["auth"]["api_key"] == REDACTED
            assert settings_json["auth"]["secret_key"] == REDACTED
            assert settings_json["integrations"]["web_search_brave_api_key"] == REDACTED
            assert REDACTED in zf.read("logs/server.log").decode("utf-8")

    def test_build_bundle_no_logs_and_size_cap(self, tmp_path: Path):
        settings = _make_settings(tmp_path)
        log_dir = settings.logging.get_log_dir(settings.base_path)
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / "server.log").write_text(
            (
                "2026-12-10 10:00:00,000 - omlx.server - INFO - [-] - "
                + ("x" * 200)
                + "\n"
            )
            * 1000,
            encoding="utf-8",
        )

        no_logs_bytes, no_logs_manifest = build_diagnostic_bundle(
            settings=settings, include_logs=False
        )
        assert no_logs_bytes is not None
        assert no_logs_manifest["include_logs"] is False
        with zipfile.ZipFile(io.BytesIO(no_logs_bytes), "r") as zf:
            assert not any(n.startswith("logs/") for n in zf.namelist())

        capped_bytes, capped_manifest = build_diagnostic_bundle(
            settings=settings, lines=5000, max_archive_bytes=64 * 1024
        )
        assert capped_bytes is not None
        assert capped_manifest["truncated"] is True

    def test_bundle_replaces_home_prefix_in_every_payload(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        home = Path("/Users/exampleuser")
        monkeypatch.setenv("HOME", str(home))
        settings = GlobalSettings(base_path=home / "omlx-data")

        zip_bytes, _ = build_diagnostic_bundle(settings=settings, include_logs=False)

        assert zip_bytes is not None
        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
            all_text = "\n".join(
                zf.read(name).decode("utf-8", errors="replace")
                for name in zf.namelist()
            )
            settings_json = json.loads(zf.read("settings.redacted.json"))
        assert "exampleuser" not in all_text
        assert settings_json["base_path"] == "~/omlx-data"


class TestCliDiagnoseBundle:
    def test_cli_diagnose_bundle_parses_flags_and_writes_zip(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ):
        from omlx import cli

        out_zip = tmp_path / "diag.zip"
        settings = _make_settings(tmp_path)
        with patch("omlx.settings.GlobalSettings.load", return_value=settings):
            args = types.SimpleNamespace(
                target="bundle",
                output=str(out_zip),
                lines=250,
                no_logs=True,
                json=True,
            )
            rc = cli.diagnose_command(args)

        assert rc == 0
        assert out_zip.exists()
        payload = json.loads(capsys.readouterr().out)
        assert payload["output"] == str(out_zip)
        assert payload["manifest"]["include_logs"] is False
        assert payload["manifest"]["redacted"] is True
        with zipfile.ZipFile(out_zip, "r") as zf:
            assert "manifest.json" in zf.namelist()
            assert "settings.redacted.json" in zf.namelist()

    def test_cli_parser_accepts_diagnose_bundle_flags(self, tmp_path: Path):
        from omlx import cli

        out_zip = str(tmp_path / "out.zip")
        captured: list[argparse.Namespace] = []

        def _fake_diagnose(args: argparse.Namespace) -> int:
            captured.append(args)
            return 0

        with (
            patch.object(cli, "diagnose_command", side_effect=_fake_diagnose),
            patch.object(
                cli.sys,
                "argv",
                [
                    "omlx",
                    "diagnose",
                    "bundle",
                    "--output",
                    out_zip,
                    "--lines",
                    "300",
                    "--no-logs",
                ],
            ),
            pytest.raises(SystemExit) as exc_info,
        ):
            cli.main()

        assert exc_info.value.code == 0
        assert len(captured) == 1
        parsed = captured[0]
        assert parsed.target == "bundle"
        assert parsed.output == out_zip
        assert parsed.lines == 300
        assert parsed.no_logs is True


class TestAdminDiagnosticEndpoints:
    def _build_client(self, tmp_path: Path):
        pytest.importorskip("httpx")
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from omlx.admin import routes as admin_routes

        settings = _make_settings(tmp_path)
        log_dir = settings.logging.get_log_dir(settings.base_path)
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / "server.log").write_text(
            "\n".join(
                [
                    "2026-12-10 10:00:00,000 - omlx.server - INFO - [-] - boot ok",
                    "2026-12-10 10:00:01,000 - omlx.memory_monitor - WARNING - [-] - memory_guard triggered Authorization: Bearer secret-token-abc123",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        app = FastAPI()
        app.include_router(admin_routes.router)
        return TestClient(app), admin_routes, settings

    def test_bundle_endpoint_requires_auth_and_streams_redacted_zip(
        self, tmp_path: Path
    ):
        client, admin_routes, settings = self._build_client(tmp_path)

        with patch.object(admin_routes, "_get_global_settings", return_value=settings):
            unauth = client.get("/admin/api/diagnostics/bundle")
            assert unauth.status_code == 401

        client.app.dependency_overrides[admin_routes.require_admin] = lambda: True
        with patch.object(admin_routes, "_get_global_settings", return_value=settings):
            resp = client.get("/admin/api/diagnostics/bundle?lines=50")

        assert resp.status_code == 200
        assert resp.headers["content-type"] == "application/zip"
        assert "attachment;" in resp.headers["content-disposition"]
        with zipfile.ZipFile(io.BytesIO(resp.content), "r") as zf:
            assert "manifest.json" in zf.namelist()
            assert "logs/server.log" in zf.namelist()
            log_text = zf.read("logs/server.log").decode("utf-8")
            assert "secret-token-abc123" not in log_text
            assert REDACTED in log_text

    def test_logs_search_and_download_endpoints(self, tmp_path: Path):
        client, admin_routes, settings = self._build_client(tmp_path)

        with patch.object(admin_routes, "_get_global_settings", return_value=settings):
            assert client.get("/admin/api/logs/download").status_code == 401

        client.app.dependency_overrides[admin_routes.require_admin] = lambda: True
        with patch.object(admin_routes, "_get_global_settings", return_value=settings):
            filtered = client.get("/admin/api/logs?q=memory_guard")
            assert filtered.status_code == 200
            body = filtered.json()
            assert "memory_guard" in body["logs"]
            assert "boot ok" not in body["logs"]
            assert body["total_lines"] == 2

            traversal = client.get("/admin/api/logs/download?file=../settings.json")
            assert traversal.status_code == 400

            redacted_dl = client.get(
                "/admin/api/logs/download?file=server.log&redact=true"
            )
            assert redacted_dl.status_code == 200
            assert "attachment;" in redacted_dl.headers["content-disposition"]
            assert "secret-token-abc123" not in redacted_dl.text
            assert REDACTED in redacted_dl.text

            raw_dl = client.get("/admin/api/logs/download?file=server.log&redact=false")
            assert raw_dl.status_code == 200
            assert "secret-token-abc123" in raw_dl.text
