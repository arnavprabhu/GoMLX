# SPDX-License-Identifier: Apache-2.0
"""Tests for imperative profile, template, alias, and extended load CLI commands."""

from __future__ import annotations

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import Any
from urllib.parse import unquote, urlparse

import pytest

from omlx.cli import (
    _register_load_parser,
    _register_profile_template_alias_parsers,
)
from omlx.cli_models import CLIError, _raise_for_http_error, load_command
from omlx.cli_profiles import (
    alias_command,
    coerce_setting_value,
    load_settings_file,
    merge_profile_settings,
    parse_set_entries,
    profile_command,
    template_command,
)
from omlx.model_profiles import InvalidProfileNameError
from omlx.model_settings import ModelSettingsManager


@pytest.fixture
def profile_mock_server(tmp_path):
    """Local HTTP server backed by a real ModelSettingsManager for CLI tests."""
    mgr = ModelSettingsManager(tmp_path)
    state: dict[str, Any] = {
        "api_key": "test-secret-key",
        "models": ["Qwen3-8B-4bit", "org/my model", "Llama-3-8B"],
        "requests": [],
        "forced_error": None,  # Optional (method, path_substring, status, payload)
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def _send(self, code: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return {}
            data: dict[str, Any] = json.loads(self.rfile.read(length).decode("utf-8"))
            return data

        def _check_auth(self) -> bool:
            expected = state["api_key"]
            if expected and self.headers.get("Authorization") != f"Bearer {expected}":
                self._send(401, {"detail": "Invalid API key"})
                return False
            return True

        def _check_forced_error(self, method: str, path: str) -> bool:
            forced = state.get("forced_error")
            if forced is not None:
                f_method, f_sub, f_code, f_payload = forced
                if f_method == method and f_sub in path:
                    self._send(f_code, f_payload)
                    return True
            return False

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/health":
                self._send(200, {"status": "ok"})
                return
            if not self._check_auth():
                return
            state["requests"].append(("GET", path, None))
            if self._check_forced_error("GET", path):
                return

            if path == "/admin/api/models":
                models_out = []
                for mid in state["models"]:
                    ms = mgr.get_settings(mid)
                    models_out.append({"id": mid, "settings": ms.to_dict()})
                self._send(200, {"models": models_out})
                return

            if path == "/admin/api/profile-templates":
                self._send(200, {"templates": mgr.list_templates()})
                return

            if path.startswith("/admin/api/models/") and path.endswith("/profiles"):
                raw_mid = path[len("/admin/api/models/") : -len("/profiles")]
                model_id = unquote(raw_mid)
                if model_id not in state["models"]:
                    self._send(404, {"detail": f"Model not found: {model_id}"})
                    return
                self._send(200, {"profiles": mgr.list_profiles(model_id)})
                return

            self._send(404, {"detail": f"Unknown path: {path}"})

        def do_POST(self):
            path = urlparse(self.path).path
            if not self._check_auth():
                return
            body = self._read_json()
            state["requests"].append(("POST", path, body))
            if self._check_forced_error("POST", path):
                return

            if path == "/admin/api/profile-templates":
                try:
                    tmpl = mgr.save_template(
                        name=body["name"],
                        display_name=body.get("display_name") or body["name"],
                        description=body.get("description"),
                        settings=body.get("settings") or {},
                    )
                except InvalidProfileNameError as exc:
                    self._send(400, {"detail": str(exc)})
                    return
                except ValueError as exc:
                    self._send(409, {"detail": str(exc)})
                    return
                self._send(200, {"template": tmpl})
                return

            if path.startswith("/admin/api/models/") and path.endswith("/profiles"):
                raw_mid = path[len("/admin/api/models/") : -len("/profiles")]
                model_id = unquote(raw_mid)
                if model_id not in state["models"]:
                    self._send(404, {"detail": f"Model not found: {model_id}"})
                    return
                try:
                    profile = mgr.save_profile(
                        model_id=model_id,
                        name=body["name"],
                        display_name=body.get("display_name") or body["name"],
                        description=body.get("description"),
                        settings=body.get("settings") or {},
                        expose_as_model=bool(body.get("expose_as_model", False)),
                        api_name=body.get("api_name"),
                        reserved_model_ids=set(state["models"]),
                    )
                except InvalidProfileNameError as exc:
                    self._send(400, {"detail": str(exc)})
                    return
                except ValueError as exc:
                    self._send(409, {"detail": str(exc)})
                    return
                if body.get("also_save_as_template"):
                    mgr.upsert_template(
                        name=body["name"],
                        display_name=body.get("display_name") or body["name"],
                        description=body.get("description"),
                        settings=body.get("settings") or {},
                    )
                self._send(200, {"profile": profile})
                return

            if (
                path.startswith("/admin/api/models/")
                and "/profiles/" in path
                and path.endswith("/apply")
            ):
                rest = path[len("/admin/api/models/") : -len("/apply")]
                raw_mid, _, raw_name = rest.partition("/profiles/")
                model_id = unquote(raw_mid)
                name = unquote(raw_name)
                applied = mgr.apply_profile(model_id, name)
                if applied is None:
                    self._send(404, {"detail": f"Profile not found: {name}"})
                    return
                self._send(200, {"model_id": model_id, "settings": applied.to_dict()})
                return

            if (
                path.startswith("/admin/api/models/")
                and "/profile-templates/" in path
                and path.endswith("/apply")
            ):
                rest = path[len("/admin/api/models/") : -len("/apply")]
                raw_mid, _, raw_name = rest.partition("/profile-templates/")
                model_id = unquote(raw_mid)
                name = unquote(raw_name)
                applied = mgr.apply_template(model_id, name)
                if applied is None:
                    self._send(404, {"detail": f"Template not found: {name}"})
                    return
                self._send(200, {"model_id": model_id, "settings": applied.to_dict()})
                return

            if path.startswith("/admin/api/models/") and path.endswith("/load"):
                raw_mid = path[len("/admin/api/models/") : -len("/load")]
                model_id = unquote(raw_mid)
                if model_id not in state["models"]:
                    self._send(404, {"detail": f"Model not found: {model_id}"})
                    return
                self._send(
                    200,
                    {
                        "status": "ok",
                        "model_id": model_id,
                        "message": f"Loaded {model_id}",
                    },
                )
                return

            self._send(404, {"detail": f"Unknown path: {path}"})

        def do_PUT(self):
            path = urlparse(self.path).path
            if not self._check_auth():
                return
            body = self._read_json()
            state["requests"].append(("PUT", path, body))
            if self._check_forced_error("PUT", path):
                return

            if path.startswith("/admin/api/profile-templates/"):
                name = unquote(path[len("/admin/api/profile-templates/") :])
                try:
                    updated = mgr.update_template(
                        name=name,
                        new_name=body.get("new_name"),
                        display_name=body.get("display_name"),
                        description=body.get("description"),
                        settings=body.get("settings"),
                    )
                except InvalidProfileNameError as exc:
                    self._send(400, {"detail": str(exc)})
                    return
                except ValueError as exc:
                    self._send(409, {"detail": str(exc)})
                    return
                if updated is None:
                    self._send(404, {"detail": f"Template not found: {name}"})
                    return
                self._send(200, {"template": updated})
                return

            if path.startswith("/admin/api/models/") and "/profiles/" in path:
                rest = path[len("/admin/api/models/") :]
                raw_mid, _, raw_name = rest.partition("/profiles/")
                model_id = unquote(raw_mid)
                name = unquote(raw_name)
                try:
                    updated = mgr.update_profile(
                        model_id=model_id,
                        name=name,
                        new_name=body.get("new_name"),
                        display_name=body.get("display_name"),
                        description=body.get("description"),
                        settings=body.get("settings"),
                        expose_as_model=body.get("expose_as_model"),
                        api_name=body.get("api_name"),
                        reserved_model_ids=set(state["models"]),
                    )
                except InvalidProfileNameError as exc:
                    self._send(400, {"detail": str(exc)})
                    return
                except ValueError as exc:
                    self._send(409, {"detail": str(exc)})
                    return
                if updated is None:
                    self._send(404, {"detail": f"Profile not found: {name}"})
                    return
                self._send(200, {"profile": updated})
                return

            if path.startswith("/admin/api/models/") and path.endswith("/settings"):
                raw_mid = path[len("/admin/api/models/") : -len("/settings")]
                model_id = unquote(raw_mid)
                if model_id not in state["models"]:
                    self._send(404, {"detail": f"Model not found: {model_id}"})
                    return
                current = mgr.get_settings(model_id)
                if "model_alias" in body:
                    raw_alias = body["model_alias"]
                    alias_val = (
                        raw_alias.strip() if isinstance(raw_alias, str) else None
                    ) or None
                    if alias_val is not None:
                        for other_id, other_ms in mgr.get_all_settings().items():
                            if (
                                other_id != model_id
                                and other_ms.model_alias == alias_val
                            ):
                                self._send(
                                    400,
                                    {
                                        "detail": (
                                            f"Alias '{alias_val}' is already used "
                                            f"by model '{other_id}'"
                                        )
                                    },
                                )
                                return
                        if alias_val in state["models"] and alias_val != model_id:
                            self._send(
                                400,
                                {
                                    "detail": (
                                        f"Alias '{alias_val}' conflicts with "
                                        f"model directory name '{alias_val}'"
                                    )
                                },
                            )
                            return
                    current.model_alias = alias_val
                    mgr.set_settings(model_id, current)
                self._send(
                    200,
                    {
                        "success": True,
                        "model_id": model_id,
                        "settings": current.to_dict(),
                    },
                )
                return

            self._send(404, {"detail": f"Unknown path: {path}"})

        def do_DELETE(self):
            path = urlparse(self.path).path
            if not self._check_auth():
                return
            state["requests"].append(("DELETE", path, None))
            if self._check_forced_error("DELETE", path):
                return

            if path.startswith("/admin/api/profile-templates/"):
                name = unquote(path[len("/admin/api/profile-templates/") :])
                if not mgr.delete_template(name):
                    self._send(404, {"detail": f"Template not found: {name}"})
                    return
                self._send(200, {"deleted": True, "name": name})
                return

            if path.startswith("/admin/api/models/") and "/profiles/" in path:
                rest = path[len("/admin/api/models/") :]
                raw_mid, _, raw_name = rest.partition("/profiles/")
                model_id = unquote(raw_mid)
                name = unquote(raw_name)
                if not mgr.delete_profile(model_id, name):
                    self._send(404, {"detail": f"Profile not found: {name}"})
                    return
                self._send(200, {"deleted": True, "name": name})
                return

            self._send(404, {"detail": f"Unknown path: {path}"})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield port, state, mgr
    finally:
        server.shutdown()
        server.server_close()


class TestSetCoercionAndFromFile:
    """Unit tests for --set type coercion and --from-file parsing."""

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("true", True),
            ("True", True),
            ("FALSE", False),
            ("null", None),
            ("None", None),
            ("0", 0),
            ("32768", 32768),
            ("-5", -5),
            ("0.7", 0.7),
            ("2.5", 2.5),
            ("1e-4", 1e-4),
            ("nan", "nan"),
            ("inf", "inf"),
            ("qwen3", "qwen3"),
            ('{"enable_thinking": false}', {"enable_thinking": False}),
            ('["enable_thinking", "seed"]', ["enable_thinking", "seed"]),
            ("{not-json", "{not-json"),
        ],
    )
    def test_coerce_setting_value(self, raw, expected):
        result = coerce_setting_value(raw)
        assert result == expected
        assert type(result) is type(expected)

    def test_parse_set_entries_supports_equals_in_value(self):
        parsed = parse_set_entries(
            [
                "temperature=0.2",
                "max_context_window=32768",
                "enable_thinking=false",
                'guided_grammar=root ::= "a=b"',
            ]
        )
        assert parsed == {
            "temperature": 0.2,
            "max_context_window": 32768,
            "enable_thinking": False,
            "guided_grammar": 'root ::= "a=b"',
        }

    @pytest.mark.parametrize("bad", ["no_equals", "=0.5", "   =1"])
    def test_parse_set_entries_rejects_invalid_syntax(self, bad):
        with pytest.raises(CLIError) as exc_info:
            parse_set_entries([bad])
        assert exc_info.value.exit_code == 2

    def test_load_settings_file_and_merge_precedence(self, tmp_path):
        flat = tmp_path / "flat.json"
        flat.write_text(
            json.dumps({"temperature": 0.5, "top_p": 0.9}), encoding="utf-8"
        )
        merged = merge_profile_settings(str(flat), ["temperature=0.1", "top_k=40"])
        assert merged == {"temperature": 0.1, "top_p": 0.9, "top_k": 40}

        # Wrapped profile export (e.g. from `profile show --json`)
        wrapped = tmp_path / "wrapped.json"
        wrapped.write_text(
            json.dumps({"name": "coding", "settings": {"temperature": 0.2}}),
            encoding="utf-8",
        )
        assert load_settings_file(str(wrapped)) == {"temperature": 0.2}

        bad_json = tmp_path / "bad.json"
        bad_json.write_text("{not valid json", encoding="utf-8")
        with pytest.raises(CLIError) as exc_json:
            load_settings_file(str(bad_json))
        assert exc_json.value.exit_code == 2

        non_obj = tmp_path / "list.json"
        non_obj.write_text("[1, 2, 3]", encoding="utf-8")
        with pytest.raises(CLIError) as exc_list:
            load_settings_file(str(non_obj))
        assert exc_list.value.exit_code == 2

        with pytest.raises(CLIError):
            load_settings_file(str(tmp_path / "missing.json"))


class TestCLIParsingAndHelp:
    """Tests for argparse registration, flags, and help documentation."""

    @staticmethod
    def _build_parser() -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(prog="omlx")
        subparsers = parser.add_subparsers(dest="command")
        _register_load_parser(subparsers)
        _register_profile_template_alias_parsers(subparsers)
        return parser

    def test_load_help_documents_saved_vs_ephemeral_flags(self):
        parser = argparse.ArgumentParser(prog="omlx")
        subparsers = parser.add_subparsers(dest="command")
        load_parser = _register_load_parser(subparsers)
        out = load_parser.format_help()
        assert "--profile" in out
        assert "--template" in out
        assert "--alias" in out
        assert "--json" in out
        assert "saved model settings" in out
        assert "ephemeral" in out.lower()

    def test_load_rejects_profile_and_template_together_at_argparse(self, capsys):
        parser = self._build_parser()
        with pytest.raises(SystemExit) as exc:
            parser.parse_args(
                [
                    "load",
                    "Qwen3-8B-4bit",
                    "--profile",
                    "coding",
                    "--template",
                    "fast",
                ]
            )
        assert exc.value.code == 2
        assert "not allowed with argument" in capsys.readouterr().err

    def test_cli_parsing_for_profile_template_alias(self):
        parser = self._build_parser()

        p_args = parser.parse_args(
            [
                "profile",
                "create",
                "Qwen3-8B-4bit",
                "coding",
                "--set",
                "temperature=0.2",
                "--set",
                "enable_thinking=false",
                "--display-name",
                "Coding",
                "--description",
                "Low temp",
                "--expose-as-model",
                "--api-name",
                "code",
                "--save-as-template",
                "--json",
                "--port",
                "9000",
            ]
        )
        assert p_args.command == "profile"
        assert p_args.profile_action == "create"
        assert p_args.model_id == "Qwen3-8B-4bit"
        assert p_args.name == "coding"
        assert p_args.set_values == ["temperature=0.2", "enable_thinking=false"]
        assert p_args.display_name == "Coding"
        assert p_args.description == "Low temp"
        assert p_args.expose_as_model is True
        assert p_args.api_name == "code"
        assert p_args.save_as_template is True
        assert p_args.json is True
        assert p_args.port == 9000

        t_args = parser.parse_args(
            [
                "template",
                "apply",
                "fast",
                "Qwen3-8B-4bit",
                "--json",
                "--host",
                "127.0.0.1",
            ]
        )
        assert t_args.command == "template"
        assert t_args.template_action == "apply"
        assert t_args.name == "fast"
        assert t_args.model_id == "Qwen3-8B-4bit"
        assert t_args.json is True

        a_args = parser.parse_args(
            [
                "alias",
                "set",
                "Qwen3-8B-4bit",
                "default-coder",
                "--api-key",
                "secret",
            ]
        )
        assert a_args.command == "alias"
        assert a_args.alias_action == "set"
        assert a_args.model_id == "Qwen3-8B-4bit"
        assert a_args.alias == "default-coder"
        assert a_args.api_key == "secret"


class TestProfileTemplateAliasEndToEnd:
    """End-to-end tests against the local mock server."""

    def _base_args(self, port: int, **kwargs):
        defaults = {
            "host": "127.0.0.1",
            "port": port,
            "api_key": "test-secret-key",
            "json": False,
        }
        defaults.update(kwargs)
        return SimpleNamespace(**defaults)

    def test_profile_full_crud_and_apply(self, profile_mock_server, capsys, tmp_path):
        port, state, mgr = profile_mock_server
        settings_file = tmp_path / "base.json"
        settings_file.write_text(
            json.dumps({"max_context_window": 32768, "temperature": 0.6}),
            encoding="utf-8",
        )

        # Create with --from-file, --set override, --expose-as-model, --api-name, --save-as-template
        rc = profile_command(
            self._base_args(
                port,
                profile_action="create",
                model_id="Qwen3-8B-4bit",
                name="coding",
                from_file=str(settings_file),
                set_values=["temperature=0.2", "enable_thinking=false"],
                display_name="Coding Mode",
                description="Deterministic coding",
                expose_as_model=True,
                api_name="code",
                save_as_template=True,
            )
        )
        assert rc == 0
        out = capsys.readouterr().out
        assert "coding" in out
        assert "Qwen3-8B-4bit:code" in out
        # Also saved as template
        assert mgr.get_template("coding") is not None

        # List (--json)
        rc = profile_command(
            self._base_args(
                port,
                profile_action="list",
                model_id="Qwen3-8B-4bit",
                json=True,
            )
        )
        assert rc == 0
        listed = json.loads(capsys.readouterr().out)
        assert len(listed["profiles"]) == 1
        assert listed["profiles"][0]["name"] == "coding"
        assert listed["profiles"][0]["settings"]["temperature"] == 0.2
        assert listed["profiles"][0]["settings"]["max_context_window"] == 32768
        assert listed["profiles"][0]["settings"]["enable_thinking"] is False

        # Show (text + --json)
        rc = profile_command(
            self._base_args(
                port,
                profile_action="show",
                model_id="Qwen3-8B-4bit",
                name="coding",
            )
        )
        assert rc == 0
        show_out = capsys.readouterr().out
        assert "Coding Mode" in show_out
        assert "temperature = 0.2" in show_out

        rc = profile_command(
            self._base_args(
                port,
                profile_action="show",
                model_id="Qwen3-8B-4bit",
                name="coding",
                json=True,
            )
        )
        assert rc == 0
        shown = json.loads(capsys.readouterr().out)
        assert shown["name"] == "coding"
        assert shown["api_name"] == "code"

        # Update (rename + settings + --no-expose-as-model)
        rc = profile_command(
            self._base_args(
                port,
                profile_action="update",
                model_id="Qwen3-8B-4bit",
                name="coding",
                new_name="coding-v2",
                set_values=["temperature=0.15"],
                expose_as_model=False,
                json=True,
            )
        )
        assert rc == 0
        updated = json.loads(capsys.readouterr().out)
        assert updated["profile"]["name"] == "coding-v2"
        assert updated["profile"]["expose_as_model"] is False
        assert updated["profile"]["settings"]["temperature"] == 0.15

        # Apply
        rc = profile_command(
            self._base_args(
                port,
                profile_action="apply",
                model_id="Qwen3-8B-4bit",
                name="coding-v2",
                json=True,
            )
        )
        assert rc == 0
        applied = json.loads(capsys.readouterr().out)
        assert applied["settings"]["temperature"] == 0.15

        # Delete
        rc = profile_command(
            self._base_args(
                port,
                profile_action="delete",
                model_id="Qwen3-8B-4bit",
                name="coding-v2",
                json=True,
            )
        )
        assert rc == 0
        deleted = json.loads(capsys.readouterr().out)
        assert deleted == {"deleted": True, "name": "coding-v2"}

        # Duplicate / missing errors
        rc = profile_command(
            self._base_args(
                port,
                profile_action="delete",
                model_id="Qwen3-8B-4bit",
                name="coding-v2",
            )
        )
        assert rc == 1
        assert "404" in capsys.readouterr().err

    def test_template_full_crud_apply_and_universal_filtering(
        self, profile_mock_server, capsys
    ):
        port, _, _ = profile_mock_server

        # Create with both universal (temperature) and model-specific (turboquant_kv_bits)
        rc = template_command(
            self._base_args(
                port,
                template_action="create",
                name="shared-fast",
                set_values=["temperature=0.3", "turboquant_kv_bits=4"],
                display_name="Shared Fast",
                description="Universal sampling",
                json=True,
            )
        )
        assert rc == 0
        created = json.loads(capsys.readouterr().out)
        assert created["template"]["settings"] == {"temperature": 0.3}
        assert "turboquant_kv_bits" not in created["template"]["settings"]

        # Duplicate create returns 409
        rc = template_command(
            self._base_args(
                port,
                template_action="create",
                name="shared-fast",
                set_values=["temperature=0.4"],
            )
        )
        assert rc == 1
        err = capsys.readouterr().err
        assert "409" in err
        assert "already exists" in err

        # List (text)
        rc = template_command(self._base_args(port, template_action="list"))
        assert rc == 0
        assert "shared-fast" in capsys.readouterr().out

        # Show (--json)
        rc = template_command(
            self._base_args(port, template_action="show", name="shared-fast", json=True)
        )
        assert rc == 0
        assert json.loads(capsys.readouterr().out)["name"] == "shared-fast"

        # Update
        rc = template_command(
            self._base_args(
                port,
                template_action="update",
                name="shared-fast",
                set_values=["temperature=0.1", "top_p=0.85"],
                json=True,
            )
        )
        assert rc == 0
        upd = json.loads(capsys.readouterr().out)
        assert upd["template"]["settings"] == {"temperature": 0.1, "top_p": 0.85}

        # Apply to model with slashes/spaces in model_id
        rc = template_command(
            self._base_args(
                port,
                template_action="apply",
                name="shared-fast",
                model_id="org/my model",
                json=True,
            )
        )
        assert rc == 0
        applied = json.loads(capsys.readouterr().out)
        assert applied["model_id"] == "org/my model"
        assert applied["settings"]["temperature"] == 0.1

        # Delete
        rc = template_command(
            self._base_args(
                port, template_action="delete", name="shared-fast", json=True
            )
        )
        assert rc == 0
        assert json.loads(capsys.readouterr().out) == {
            "deleted": True,
            "name": "shared-fast",
        }

    def test_alias_set_list_conflict_and_unset(self, profile_mock_server, capsys):
        port, _, _ = profile_mock_server

        # Initially empty
        rc = alias_command(self._base_args(port, alias_action="list"))
        assert rc == 0
        assert "No model aliases configured." in capsys.readouterr().out

        # Set alias
        rc = alias_command(
            self._base_args(
                port,
                alias_action="set",
                model_id="Qwen3-8B-4bit",
                alias="coder",
            )
        )
        assert rc == 0
        assert "Set alias 'coder' for Qwen3-8B-4bit." in capsys.readouterr().out

        # List (--json)
        rc = alias_command(self._base_args(port, alias_action="list", json=True))
        assert rc == 0
        assert json.loads(capsys.readouterr().out) == {
            "aliases": [{"alias": "coder", "model_id": "Qwen3-8B-4bit"}]
        }

        # Conflict on another model -> non-zero exit + server detail preserved
        rc = alias_command(
            self._base_args(
                port,
                alias_action="set",
                model_id="Llama-3-8B",
                alias="coder",
            )
        )
        assert rc == 1
        err = capsys.readouterr().err
        assert "400" in err
        assert "already used by model 'Qwen3-8B-4bit'" in err

        # Unset
        rc = alias_command(
            self._base_args(
                port, alias_action="unset", model_id="Qwen3-8B-4bit", json=True
            )
        )
        assert rc == 0
        unset_out = json.loads(capsys.readouterr().out)
        assert unset_out["settings"].get("model_alias") is None

        # Now Llama-3-8B can take the alias
        rc = alias_command(
            self._base_args(
                port, alias_action="set", model_id="Llama-3-8B", alias="coder"
            )
        )
        assert rc == 0

    def test_load_with_profile_template_and_alias(self, profile_mock_server, capsys):
        port, state, mgr = profile_mock_server
        mgr.save_profile(
            model_id="Qwen3-8B-4bit",
            name="coding",
            display_name="Coding",
            description=None,
            settings={"temperature": 0.2},
        )
        mgr.save_template(
            name="shared",
            display_name="Shared",
            description=None,
            settings={"temperature": 0.4},
        )

        # Load with --profile and --alias
        state["requests"].clear()
        rc = load_command(
            self._base_args(
                port,
                model_id="Qwen3-8B-4bit",
                profile="coding",
                alias="my-coder",
                context_length=8192,
                pin=True,
            )
        )
        assert rc == 0
        out = capsys.readouterr().out
        assert "Loaded Qwen3-8B-4bit" in out
        assert "alias: my-coder" in out
        assert [(m, p) for m, p, _ in state["requests"]] == [
            ("POST", "/admin/api/models/Qwen3-8B-4bit/profiles/coding/apply"),
            ("PUT", "/admin/api/models/Qwen3-8B-4bit/settings"),
            ("POST", "/admin/api/models/Qwen3-8B-4bit/load"),
        ]
        assert mgr.get_settings("Qwen3-8B-4bit").model_alias == "my-coder"

        # Load with --template, --alias, and --json
        state["requests"].clear()
        rc = load_command(
            self._base_args(
                port,
                model_id="Llama-3-8B",
                template="shared",
                alias="fast-llama",
                json=True,
            )
        )
        assert rc == 0
        loaded_json = json.loads(capsys.readouterr().out)
        assert loaded_json["status"] == "ok"
        assert loaded_json["template"] == "shared"
        assert loaded_json["alias"] == "fast-llama"
        assert [(m, p) for m, p, _ in state["requests"]] == [
            ("POST", "/admin/api/models/Llama-3-8B/profile-templates/shared/apply"),
            ("PUT", "/admin/api/models/Llama-3-8B/settings"),
            ("POST", "/admin/api/models/Llama-3-8B/load"),
        ]

        # Mutual exclusion in _load_impl makes zero HTTP requests
        state["requests"].clear()
        rc = load_command(
            self._base_args(
                port,
                model_id="Qwen3-8B-4bit",
                profile="coding",
                template="shared",
            )
        )
        assert rc == 2
        assert state["requests"] == []
        assert "cannot be combined" in capsys.readouterr().err

        # Alias conflict aborts before /load
        state["requests"].clear()
        rc = load_command(
            self._base_args(
                port,
                model_id="Llama-3-8B",
                alias="my-coder",
            )
        )
        assert rc == 1
        assert [p for _, p, _ in state["requests"]] == [
            "/admin/api/models/Llama-3-8B/settings"
        ]
        assert "already used" in capsys.readouterr().err

    def test_client_side_name_validation_rejects_before_http(
        self, profile_mock_server, capsys
    ):
        port, state, _ = profile_mock_server
        for cmd, kwargs in [
            (
                profile_command,
                {
                    "profile_action": "create",
                    "model_id": "Qwen3-8B-4bit",
                    "name": "Bad Name",
                },
            ),
            (
                template_command,
                {"template_action": "delete", "name": "-leading-dash"},
            ),
            (
                load_command,
                {"model_id": "Qwen3-8B-4bit", "profile": "UPPERCASE"},
            ),
            (
                load_command,
                {"model_id": "Qwen3-8B-4bit", "template": "a" * 33},
            ),
        ]:
            state["requests"].clear()
            rc = cmd(self._base_args(port, **kwargs))
            assert rc == 2
            assert state["requests"] == []
            assert "Invalid profile/template name" in capsys.readouterr().err

    def test_http_400_409_422_errors_surface_detail_verbatim(
        self, profile_mock_server, capsys
    ):
        port, state, _ = profile_mock_server
        state["forced_error"] = (
            "POST",
            "/profiles",
            422,
            {
                "detail": [
                    {
                        "loc": ["body", "settings", "temperature"],
                        "msg": "Input should be a valid number",
                    }
                ]
            },
        )
        rc = profile_command(
            self._base_args(
                port,
                profile_action="create",
                model_id="Qwen3-8B-4bit",
                name="bad-temp",
                set_values=["temperature=abc"],
            )
        )
        assert rc == 1
        err = capsys.readouterr().err
        assert "422" in err
        assert "settings.temperature: Input should be a valid number" in err

        # Direct unit check for string 422 / 400 / 409 details
        for code, detail in [
            (400, "Alias 'x' conflicts with model directory name 'x'"),
            (409, "Profile 'coding' already exists"),
            (422, "Draft model directory not found"),
        ]:
            resp = SimpleNamespace(
                status_code=code,
                reason="Error",
                text="",
                json=lambda d=detail: {"detail": d},
            )
            with pytest.raises(CLIError) as exc_info:
                _raise_for_http_error(resp)
            assert str(code) in exc_info.value.message
            assert detail in exc_info.value.message
