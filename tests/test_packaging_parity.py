# SPDX-License-Identifier: Apache-2.0
"""Tests for scripts/check_packaging_parity.py."""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path
from types import ModuleType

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
        REPO_ROOT / ".github" / "workflows" / "build-dmg.yml",
        tmp_path / ".github" / "workflows" / "build-dmg.yml",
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
    assert checker.run_checks(REPO_ROOT) == []
    assert checker.main(["--repo-root", str(REPO_ROOT)]) == 0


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


def test_fails_when_build_dmg_omits_build_system_requires(tmp_path: Path) -> None:
    checker = _load_checker()
    repo = _copy_packaging_fixture(tmp_path)
    wf = repo / ".github" / "workflows" / "build-dmg.yml"
    text = wf.read_text(encoding="utf-8")
    updated = text.replace("*data['build-system']['requires'], ", "")
    assert updated != text
    wf.write_text(updated, encoding="utf-8")

    errors = checker.check_build_wheels_no_hardcoded_pins(repo)
    assert errors == [
        ".github/workflows/build-dmg.yml must read [build-system].requires from pyproject.toml"
    ]


def test_fails_when_build_dmg_hardcodes_nanobind_or_mlx(tmp_path: Path) -> None:
    checker = _load_checker()
    repo = _copy_packaging_fixture(tmp_path)
    wf = repo / ".github" / "workflows" / "build-dmg.yml"
    wf.write_text(
        wf.read_text(encoding="utf-8")
        + '\n          pip install "nanobind==3.1.0" "mlx==0.32.5"\n',
        encoding="utf-8",
    )
    errors = checker.check_build_wheels_no_hardcoded_pins(repo)
    assert len(errors) == 1
    assert ".github/workflows/build-dmg.yml:" in errors[0]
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
