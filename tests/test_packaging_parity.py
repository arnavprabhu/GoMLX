# SPDX-License-Identifier: Apache-2.0
"""Tests for scripts/check_packaging_parity.py."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_checker() -> ModuleType:
    script_path = REPO_ROOT / "scripts" / "check_packaging_parity.py"
    spec = importlib.util.spec_from_file_location("check_packaging_parity", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _copy_packaging_fixture(tmp_path: Path) -> Path:
    (tmp_path / ".github" / "workflows").mkdir(parents=True)
    (tmp_path / "packaging").mkdir(parents=True)
    (tmp_path / "omlx").mkdir(parents=True)
    shutil.copy2(REPO_ROOT / "pyproject.toml", tmp_path / "pyproject.toml")
    shutil.copy2(
        REPO_ROOT / ".github" / "workflows" / "build-wheels.yml",
        tmp_path / ".github" / "workflows" / "build-wheels.yml",
    )
    shutil.copy2(
        REPO_ROOT / "packaging" / "venvstacks.toml",
        tmp_path / "packaging" / "venvstacks.toml",
    )
    shutil.copy2(
        REPO_ROOT / "packaging" / "build.py",
        tmp_path / "packaging" / "build.py",
    )
    shutil.copy2(
        REPO_ROOT / "omlx" / "_version.py",
        tmp_path / "omlx" / "_version.py",
    )
    return tmp_path


def test_repo_passes_packaging_parity() -> None:
    checker = _load_checker()
    assert checker.run_checks(REPO_ROOT, offline=True) == []
    assert checker.main(["--repo-root", str(REPO_ROOT), "--offline"]) == 0


def test_fails_when_build_wheels_hardcodes_nanobind_or_mlx(tmp_path: Path) -> None:
    checker = _load_checker()
    repo = _copy_packaging_fixture(tmp_path)
    wf = repo / ".github" / "workflows" / "build-wheels.yml"
    wf.write_text(
        wf.read_text(encoding="utf-8")
        + '\n          pip install "nanobind==3.1.0" "mlx==0.32.5"\n',
        encoding="utf-8",
    )
    errors = checker.check_build_wheels_no_hardcoded_pins(repo)
    assert len(errors) == 1
    assert "hardcoded nanobind/mlx pin" in errors[0]


def test_fails_when_mlx_audio_commits_diverge(tmp_path: Path) -> None:
    checker = _load_checker()
    repo = _copy_packaging_fixture(tmp_path)
    pyproject = repo / "pyproject.toml"
    text = pyproject.read_text(encoding="utf-8")
    updated = text.replace(
        "mlx-audio[tts,stt,sts] @ git+https://github.com/Neywa-Labs/mlx-audio@1157775c1999654b1ebde41ed03d88108e23f88b",
        "mlx-audio[tts,stt,sts] @ git+https://github.com/Neywa-Labs/mlx-audio@0000000000000000000000000000000000000000",
        1,
    )
    assert updated != text
    pyproject.write_text(updated, encoding="utf-8")

    errors = checker.check_mlx_audio_parity(repo)
    assert any("diverge" in err for err in errors)


def test_fails_when_build_py_hardcodes_mlx_audio_git(tmp_path: Path) -> None:
    checker = _load_checker()
    repo = _copy_packaging_fixture(tmp_path)
    build_py = repo / "packaging" / "build.py"
    build_py.write_text(
        build_py.read_text(encoding="utf-8")
        + '\n_MLX_AUDIO_GIT = "git+https://github.com/Neywa-Labs/mlx-audio@deadbeef"\n',
        encoding="utf-8",
    )
    errors = checker.check_mlx_audio_parity(repo)
    assert any("_MLX_AUDIO_GIT" in err for err in errors)


def test_fails_when_venvstacks_template_cannot_render(tmp_path: Path) -> None:
    checker = _load_checker()
    repo = _copy_packaging_fixture(tmp_path)
    template = repo / "packaging" / "venvstacks.toml"
    template.write_text(
        template.read_text(encoding="utf-8").replace(
            'name = "mlx-base"\nruntime = "cpython-3.11"\n# Populated by _generate_venvstacks_toml() — do not hand-edit.\nrequirements = []',
            'name = "mlx-base"\nruntime = "cpython-3.11"\nrequirements = ["hardcoded==1.0"]',
        ),
        encoding="utf-8",
    )
    errors = checker.check_venvstacks_rendering(repo)
    assert any("_generate_venvstacks_toml()" in err for err in errors)


def test_exclude_newer_resolution_invokes_uv_without_git_urls(tmp_path: Path) -> None:
    checker = _load_checker()
    repo = _copy_packaging_fixture(tmp_path)
    captured: dict[str, object] = {}

    def fake_runner(
        cmd: list[str], env: dict[str, str]
    ) -> subprocess.CompletedProcess[str]:
        captured["cmd"] = list(cmd)
        captured["env"] = dict(env)
        captured["reqs"] = Path(cmd[-1]).read_text(encoding="utf-8").splitlines()
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    errors = checker.check_exclude_newer_resolution(
        repo, offline=False, runner=fake_runner
    )
    assert errors == []

    cmd = captured["cmd"]
    assert isinstance(cmd, list)
    assert cmd[1:6] == ["pip", "compile", "--no-config", "--quiet", "--python-platform"]
    assert cmd[6] == "aarch64-apple-darwin"
    assert cmd[7:9] == ["--python-version", "3.11"]
    assert cmd[9] == "--exclude-newer"
    assert cmd[10] == "2026-12-14T00:00:00Z"

    env = captured["env"]
    assert isinstance(env, dict)
    assert env["MACOSX_DEPLOYMENT_TARGET"] == "15.0"

    reqs = captured["reqs"]
    assert isinstance(reqs, list)
    assert "mlx==0.32.5" in reqs
    assert "ddgs==9.16.1" in reqs
    assert "wsproto==1.3.2" in reqs
    assert "zeroconf==0.154.1" in reqs
    assert not any("git+https://" in req for req in reqs)


def test_fails_when_exclude_newer_cutoff_is_stale(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    checker = _load_checker()
    repo = _copy_packaging_fixture(tmp_path)
    template = repo / "packaging" / "venvstacks.toml"
    stale_cutoff = "2026-04-23T00:00:00Z"
    template.write_text(
        template.read_text(encoding="utf-8").replace(
            'exclude-newer = "2026-12-14T00:00:00Z"',
            f'exclude-newer = "{stale_cutoff}"',
        ),
        encoding="utf-8",
    )

    uv_stderr = (
        "error: No solution found when resolving dependencies\n"
        "  cause: Because there is no version of ddgs==9.16.1 and you require ddgs==9.16.1, "
        "we can conclude that your requirements are unsatisfiable.\n"
        f"hint: `ddgs` was filtered by `exclude-newer` to only include packages uploaded before {stale_cutoff}."
    )

    def failing_runner(
        cmd: list[str], env: dict[str, str]
    ) -> subprocess.CompletedProcess[str]:
        assert stale_cutoff in cmd
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr=uv_stderr)

    monkeypatch.setattr(checker, "_run_uv_compile", failing_runner)
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/uv")

    exit_code = checker.main(["--repo-root", str(repo)])
    assert exit_code == 1
    captured_err = capsys.readouterr().err
    assert stale_cutoff in captured_err
    assert "packaging/venvstacks.toml" in captured_err
    assert "pyproject.toml" in captured_err
    assert "ddgs==9.16.1" in captured_err


def test_fails_when_exclude_newer_is_invalid_even_offline(tmp_path: Path) -> None:
    checker = _load_checker()
    repo = _copy_packaging_fixture(tmp_path)
    template = repo / "packaging" / "venvstacks.toml"
    template.write_text(
        template.read_text(encoding="utf-8").replace(
            'exclude-newer = "2026-12-14T00:00:00Z"',
            'exclude-newer = "not-a-date"',
        ),
        encoding="utf-8",
    )
    errors = checker.run_checks(repo, offline=True)
    assert len(errors) == 1
    assert "[tool.uv].exclude-newer" in errors[0]


def test_fails_when_uv_is_missing_in_online_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checker = _load_checker()
    repo = _copy_packaging_fixture(tmp_path)
    monkeypatch.setattr(shutil, "which", lambda name: None)
    errors = checker.check_exclude_newer_resolution(repo, offline=False)
    assert len(errors) == 1
    assert "uv executable not found" in errors[0]
    assert "--offline" in errors[0]
