# SPDX-License-Identifier: Apache-2.0
"""Tests for preflight native Metal kernel diagnostics, CLI output, fail-fast loading, and admin stats."""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import time
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Requirement 1: Shared kernel health helper in omlx/custom_kernels/__init__.py
# ---------------------------------------------------------------------------


class TestNativeKernelHealth:
    def test_all_available_reports_ok_and_no_missing(self):
        from omlx import custom_kernels

        all_ok = {
            name: {"available": True, "import_error": None}
            for name in custom_kernels.NATIVE_KERNEL_PACKAGES
        }
        with patch.object(custom_kernels, "native_kernel_status", return_value=all_ok):
            health = custom_kernels.native_kernel_health(install_method="pip")

        assert health["status"] == "ok"
        assert health["all_available"] is True
        assert health["available_count"] == len(custom_kernels.NATIVE_KERNEL_PACKAGES)
        assert health["total_count"] == len(custom_kernels.NATIVE_KERNEL_PACKAGES)
        assert health["missing_packages"] == []
        assert health["affected_model_families"] == []
        assert health["install_method"] == "pip"
        assert health["recovery_command"]
        assert isinstance(health["recovery_steps"], list) and health["recovery_steps"]

    def test_partial_availability_reports_degraded_and_affected_families(self):
        from omlx import custom_kernels

        partial = {
            name: {
                "available": name not in ("quant_matmul", "sparse_index"),
                "import_error": (
                    "ModuleNotFoundError: no native ext"
                    if name in ("quant_matmul", "sparse_index")
                    else None
                ),
            }
            for name in custom_kernels.NATIVE_KERNEL_PACKAGES
        }
        with patch.object(custom_kernels, "native_kernel_status", return_value=partial):
            health = custom_kernels.native_kernel_health(install_method="homebrew")

        assert health["status"] == "degraded"
        assert health["all_available"] is False
        assert health["available_count"] == 3
        assert health["total_count"] == 5
        assert health["missing_packages"] == ["quant_matmul", "sparse_index"]
        for fam in ("GLM-5.2", "MiniMax M3", "Qwen3.5", "gomlx_sym_block_int"):
            assert fam in health["affected_model_families"]
        assert health["install_method"] == "homebrew"
        assert "--with-custom-kernel" in health["recovery_command"]

    def test_all_unavailable_reports_unavailable(self):
        from omlx import custom_kernels

        none_ok = {
            name: {"available": False, "import_error": "not built"}
            for name in custom_kernels.NATIVE_KERNEL_PACKAGES
        }
        with patch.object(custom_kernels, "native_kernel_status", return_value=none_ok):
            health = custom_kernels.native_kernel_health(install_method="dmg")

        assert health["status"] == "unavailable"
        assert health["all_available"] is False
        assert health["available_count"] == 0
        assert health["missing_packages"] == list(custom_kernels.NATIVE_KERNEL_PACKAGES)
        assert health["install_method"] == "dmg"
        assert "releases" in health["recovery_command"]

    @pytest.mark.parametrize(
        ("method", "expected_snippet"),
        [
            ("dmg", "open https://github.com/arnavprabhu/GoMLX/releases"),
            (
                "homebrew",
                "brew reinstall --HEAD arnavprabhu/GoMLX/omlx --with-custom-kernel",
            ),
            ("pip", "OMLX_WITH_CUSTOM_KERNEL=1"),
        ],
    )
    def test_recovery_guidance_tailored_per_install_method(
        self, method: str, expected_snippet: str
    ):
        from omlx import custom_kernels

        guidance = custom_kernels.kernel_recovery_guidance(install_method=method)
        assert guidance["install_method"] == method
        assert expected_snippet in str(guidance["recovery_command"])
        assert "jundot/omlx" not in str(guidance["recovery_command"])
        steps = guidance["recovery_steps"]
        assert isinstance(steps, list)
        assert all("jundot/omlx" not in str(step) for step in steps)
        hint = custom_kernels.format_kernel_recovery_hint(install_method=method)
        assert expected_snippet in hint
        assert "jundot/omlx" not in hint

    def test_health_never_raises_and_completes_under_200ms(self):
        from omlx import custom_kernels

        t0 = time.perf_counter()
        with patch.object(
            custom_kernels,
            "native_kernel_status",
            side_effect=RuntimeError("boom"),
        ):
            health = custom_kernels.native_kernel_health()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        assert health["all_available"] is False
        assert health["status"] == "unavailable"
        assert elapsed_ms < 200.0


# ---------------------------------------------------------------------------
# Requirement 2 & 3: Startup warning + `omlx diagnose kernels [--json]`
# ---------------------------------------------------------------------------


class TestCliKernelDiagnostics:
    def test_startup_warning_prints_when_missing_and_silent_when_ok(self, capsys):
        from omlx import cli, custom_kernels

        missing_health = {
            "status": "unavailable",
            "all_available": False,
            "available_count": 0,
            "total_count": 5,
            "packages": {},
            "missing_packages": ["attention", "quant_matmul"],
            "affected_model_families": ["GLM-5.2", "Qwen3.5", "gomlx_sym_block_int"],
            "install_method": "homebrew",
            "recovery_command": (
                "brew reinstall --HEAD arnavprabhu/GoMLX/omlx --with-custom-kernel"
            ),
            "recovery_steps": [],
        }
        with patch.object(
            custom_kernels, "native_kernel_health", return_value=missing_health
        ):
            cli._print_startup_kernel_warning()

        out = capsys.readouterr().out
        assert "attention, quant_matmul" in out
        assert "GLM-5.2" in out
        assert (
            "brew reinstall --HEAD arnavprabhu/GoMLX/omlx --with-custom-kernel" in out
        )
        assert "omlx diagnose kernels" in out

        ok_health = {**missing_health, "status": "ok", "all_available": True, "available_count": 5}
        with patch.object(
            custom_kernels, "native_kernel_health", return_value=ok_health
        ):
            cli._print_startup_kernel_warning()
        assert capsys.readouterr().out == ""

    def test_startup_warning_never_raises_if_health_crashes(self):
        from omlx import cli, custom_kernels

        with patch.object(
            custom_kernels,
            "native_kernel_health",
            side_effect=RuntimeError("unexpected"),
        ):
            # Must not raise or block server startup
            cli._print_startup_kernel_warning()

    def test_probe_metal_toolchain_success(self):
        from omlx import diagnostics

        fake_proc = subprocess.CompletedProcess(
            args=["xcrun", "metal", "--version"],
            returncode=0,
            stdout=(
                "Apple metal version 32023.850 (metalfe-32023.850.1)\n"
                "Target: air64-apple-darwin25.0.0\n"
                "InstalledDir: /Applications/Xcode.app/Contents/Developer/Toolchains/"
                "XcodeDefault.xctoolchain/usr/metal/32023/bin\n"
            ),
            stderr="",
        )
        with patch.object(subprocess, "run", return_value=fake_proc) as run_mock:
            result = diagnostics.probe_metal_toolchain()

        run_mock.assert_called_once_with(
            ["xcrun", "metal", "--version"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        assert result["available"] is True
        assert (
            result["version"] == "Apple metal version 32023.850 (metalfe-32023.850.1)"
        )
        assert result["path"] == (
            "/Applications/Xcode.app/Contents/Developer/Toolchains/"
            "XcodeDefault.xctoolchain/usr/metal/32023/bin"
        )
        assert result["error"] is None

    def test_probe_metal_toolchain_xcode26_shim_failure(self):
        from omlx import diagnostics

        fake_proc = subprocess.CompletedProcess(
            args=["xcrun", "metal", "--version"],
            returncode=72,
            stdout="",
            stderr=(
                "metal: error: cannot execute tool 'metal' due to missing Metal "
                "Toolchain; use: xcodebuild -downloadComponent MetalToolchain"
            ),
        )
        with patch.object(subprocess, "run", return_value=fake_proc) as run_mock:
            result = diagnostics.probe_metal_toolchain()

        run_mock.assert_called_once_with(
            ["xcrun", "metal", "--version"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        assert result["available"] is False
        assert result["version"] is None
        assert "missing Metal Toolchain" in str(result["error"])

    def test_probe_metal_toolchain_timeout(self):
        from omlx import diagnostics

        with patch.object(
            subprocess,
            "run",
            side_effect=subprocess.TimeoutExpired(
                cmd=["xcrun", "metal", "--version"], timeout=2
            ),
        ):
            result = diagnostics.probe_metal_toolchain()

        assert result["available"] is False
        assert result["version"] is None
        assert "timed out" in str(result["error"])

    def test_probe_metal_toolchain_missing_xcrun(self):
        from omlx import diagnostics

        with patch.object(subprocess, "run", side_effect=FileNotFoundError):
            result = diagnostics.probe_metal_toolchain()

        assert result["available"] is False
        assert result["version"] is None
        assert "xcrun not found" in str(result["error"])

    def test_diagnose_kernels_exits_1_when_missing_and_prints_details(self, capsys):
        from omlx import cli, custom_kernels

        none_ok = {
            name: {"available": False, "import_error": "missing .so"}
            for name in custom_kernels.NATIVE_KERNEL_PACKAGES
        }
        fake_proc = subprocess.CompletedProcess(
            args=["xcrun", "metal", "--version"],
            returncode=72,
            stdout="",
            stderr='metal: error: cannot execute tool "metal" (missing MetalToolchain)',
        )
        with (
            patch.object(custom_kernels, "native_kernel_status", return_value=none_ok),
            patch.object(custom_kernels, "_detect_install_method", return_value="pip"),
            patch.object(subprocess, "run", return_value=fake_proc) as run_mock,
        ):
            rc = cli.diagnose_kernels(as_json=False)

        assert rc == 1
        run_mock.assert_called_once_with(
            ["xcrun", "metal", "--version"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        out = capsys.readouterr().out
        assert "Metal toolchain: MISSING" in out
        assert "xcodebuild -downloadComponent MetalToolchain" in out
        assert 'rm -f "${TMPDIR:-/tmp}/xcrun_db"' in out
        for name in custom_kernels.NATIVE_KERNEL_PACKAGES:
            assert name in out
        assert "OMLX_WITH_CUSTOM_KERNEL=1" in out

    def test_diagnose_kernels_exits_0_when_all_available(self, capsys):
        from omlx import cli, custom_kernels

        all_ok = {
            name: {"available": True, "import_error": None}
            for name in custom_kernels.NATIVE_KERNEL_PACKAGES
        }
        fake_proc = subprocess.CompletedProcess(
            args=["xcrun", "metal", "--version"],
            returncode=0,
            stdout=(
                "Apple metal version 32023.850 (metalfe-32023.850.1)\n"
                "InstalledDir: /Applications/Xcode.app/Contents/Developer/Toolchains/"
                "XcodeDefault.xctoolchain/usr/bin\n"
            ),
            stderr="",
        )
        with (
            patch.object(custom_kernels, "native_kernel_status", return_value=all_ok),
            patch.object(custom_kernels, "_detect_install_method", return_value="dmg"),
            patch.object(subprocess, "run", return_value=fake_proc),
        ):
            rc = cli.diagnose_kernels(as_json=False)

        assert rc == 0
        out = capsys.readouterr().out
        assert "Metal toolchain: OK (Apple metal version 32023.850" in out
        assert "All native Metal custom kernel packages are active." in out

    def test_diagnose_kernels_json_output_and_exit_code(self, capsys):
        from omlx import cli, custom_kernels

        partial = {
            name: {
                "available": name == "attention",
                "import_error": None if name == "attention" else "not built",
            }
            for name in custom_kernels.NATIVE_KERNEL_PACKAGES
        }
        with (
            patch.object(custom_kernels, "native_kernel_status", return_value=partial),
            patch.object(
                custom_kernels, "_detect_install_method", return_value="homebrew"
            ),
            patch.object(subprocess, "run", side_effect=FileNotFoundError),
        ):
            args = types.SimpleNamespace(target="kernels", json=True)
            rc = cli.diagnose_command(args)

        assert rc == 1
        payload = json.loads(capsys.readouterr().out)
        assert payload["status"] == "degraded"
        assert payload["all_available"] is False
        assert payload["available_count"] == 1
        assert payload["total_count"] == 5
        assert payload["install_method"] == "homebrew"
        assert payload["metal_toolchain"]["available"] is False
        assert "error" in payload["metal_toolchain"]
        assert payload["metal_toolchain"]["version"] is None
        assert set(payload["packages"]) == set(custom_kernels.NATIVE_KERNEL_PACKAGES)
        assert (
            payload["recovery_command"]
            == "brew reinstall --HEAD arnavprabhu/GoMLX/omlx --with-custom-kernel"
        )


# ---------------------------------------------------------------------------
# Requirement 6 & 7: Fail-fast sym_block_int loading + fast.py RuntimeErrors
# ---------------------------------------------------------------------------


def _ensure_fake_mlx(monkeypatch):
    """Provide minimal mlx stubs when running on Linux without libmlx."""
    try:
        import mlx.core  # noqa: F401
        return
    except Exception:
        pass

    fake_mx = types.ModuleType("mlx.core")
    fake_mx.array = object
    fake_mx.Dtype = object
    fake_mx.bfloat16 = "bfloat16"
    fake_mx.float16 = "float16"
    fake_mx.float32 = "float32"
    fake_mx.uint32 = "uint32"
    fake_mx.int32 = "int32"
    fake_mx.load = MagicMock(side_effect=AssertionError("mx.load must not be called"))

    class _FakeModule:
        pass

    class _FakeRMSNorm(_FakeModule):
        pass

    fake_nn = types.ModuleType("mlx.nn")
    fake_nn.Module = _FakeModule
    fake_nn.RMSNorm = _FakeRMSNorm
    fake_nn.Linear = _FakeModule

    fake_utils = types.ModuleType("mlx.utils")
    fake_utils.tree_flatten = lambda x: []

    fake_mlx = types.ModuleType("mlx")
    fake_mlx.core = fake_mx
    fake_mlx.nn = fake_nn
    fake_mlx.utils = fake_utils

    monkeypatch.setitem(sys.modules, "mlx", fake_mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)
    monkeypatch.setitem(sys.modules, "mlx.nn", fake_nn)
    monkeypatch.setitem(sys.modules, "mlx.utils", fake_utils)


class TestSymBlockIntFailFastAndErrors:
    def test_load_sym_block_int_fails_fast_before_opening_safetensors(
        self, tmp_path: Path, monkeypatch
    ):
        _ensure_fake_mlx(monkeypatch)
        from omlx import custom_kernels, sym_block_int

        (tmp_path / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "qwen3",
                    "quantization_config": {"quant_method": "gomlx_sym_block_int"},
                }
            )
        )
        # Create a dummy safetensors file to prove it is never opened/loaded.
        (tmp_path / "model.safetensors").write_bytes(b"corrupt-not-opened")

        load_spy = MagicMock(side_effect=AssertionError("mx.load should not be called"))
        monkeypatch.setattr(sym_block_int.mx, "load", load_spy)
        monkeypatch.setattr(sym_block_int.fast, "sym_int_available", lambda: False)
        monkeypatch.setattr(custom_kernels, "_detect_install_method", lambda: "pip")

        with pytest.raises(RuntimeError) as exc_info:
            sym_block_int.load_sym_block_int_model(tmp_path, is_vlm=False)

        msg = str(exc_info.value)
        assert "gomlx_sym_block_int" in msg
        assert "OMLX_WITH_CUSTOM_KERNEL=1" in msg
        assert "omlx diagnose kernels" in msg
        load_spy.assert_not_called()

    def test_install_sym_runtime_logs_warning_when_kernels_absent(
        self, caplog, monkeypatch
    ):
        _ensure_fake_mlx(monkeypatch)
        from omlx import custom_kernels, sym_block_int

        monkeypatch.setattr(sym_block_int.fast, "sym_int_available", lambda: False)
        monkeypatch.setattr(
            custom_kernels, "_detect_install_method", lambda: "homebrew"
        )

        with caplog.at_level(logging.WARNING, logger=sym_block_int.__name__):
            fused = sym_block_int.install_sym_runtime(MagicMock())

        assert fused == 0
        assert any(
            "native Metal kernels" in rec.message
            and "--with-custom-kernel" in rec.message
            for rec in caplog.records
        )

    def test_direct_sym_fwht_128_and_sym_qmv_include_recovery_guidance(
        self, monkeypatch
    ):
        _ensure_fake_mlx(monkeypatch)
        from omlx import custom_kernels
        from omlx.custom_kernels.quant_matmul import fast

        monkeypatch.setattr(fast, "_ext", None)
        monkeypatch.setattr(custom_kernels, "_detect_install_method", lambda: "pip")

        with pytest.raises(RuntimeError) as exc_fwht:
            fast.sym_fwht_128(None)
        assert "sym_fwht_128 native kernel is unavailable" in str(exc_fwht.value)
        assert "OMLX_WITH_CUSTOM_KERNEL=1" in str(exc_fwht.value)
        assert "omlx diagnose kernels" in str(exc_fwht.value)

        with pytest.raises(RuntimeError) as exc_qmv:
            fast.sym_qmv(None, None, None, 6)
        assert "sym_qmv native kernel is unavailable" in str(exc_qmv.value)
        assert "OMLX_WITH_CUSTOM_KERNEL=1" in str(exc_qmv.value)
        assert "omlx diagnose kernels" in str(exc_qmv.value)


# ---------------------------------------------------------------------------
# Requirement 4 & 5: Admin stats payload wiring & Dashboard template/i18n contract
# ---------------------------------------------------------------------------


class TestAdminDashboardKernelContract:
    def test_admin_stats_route_exposes_custom_kernels_alongside_engines(self):
        routes_src = (
            Path(__file__).resolve().parent.parent / "omlx" / "admin" / "routes.py"
        ).read_text(encoding="utf-8")
        assert "engines = await asyncio.to_thread(_get_engine_info)" in routes_src
        assert '"engines": engines,' in routes_src
        assert '"custom_kernels": native_kernel_health(),' in routes_src

    def test_dashboard_templates_and_i18n_keys_present(self):
        repo_root = Path(__file__).resolve().parent.parent
        web_root = repo_root / "apps" / "omlx-web" / "omlx_web"
        status_html = (web_root / "templates" / "dashboard" / "_status.html").read_text(
            encoding="utf-8"
        )
        engines_html = (
            web_root / "templates" / "dashboard" / "blocks" / "_engine_versions.html"
        ).read_text(encoding="utf-8")
        en_json = json.loads(
            (web_root / "i18n" / "en.json").read_text(encoding="utf-8")
        )

        assert "kernel-warning-banner" in status_html
        assert "kernelWarningDismissed" in status_html
        assert "copyKernelRecoveryCommand()" in status_html
        assert "engine-native-kernels" in engines_html
        assert "stats.custom_kernels" in engines_html

        expected_keys = (
            "status.kernels.banner.title",
            "status.kernels.banner.body",
            "status.kernels.banner.copy",
            "status.kernels.banner.copied",
            "status.kernels.banner.dismiss",
            "status.kernels.section_label",
            "status.kernels.active_count",
            "status.kernels.status_ok",
            "status.kernels.status_missing",
        )
        for key in expected_keys:
            assert key in en_json, f"Missing i18n key: {key}"
