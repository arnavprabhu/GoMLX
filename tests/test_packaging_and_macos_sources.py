# SPDX-License-Identifier: Apache-2.0
"""Static source and packaging metadata consistency checks."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]


def test_packaging_pyproject_venvstacks_and_formula_consistency() -> None:
    pyproject = tomllib.loads(
        (_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )
    venvstacks = tomllib.loads(
        (_REPO_ROOT / "packaging/venvstacks.toml").read_text(encoding="utf-8")
    )
    formula_text = (_REPO_ROOT / "Formula/omlx.rb").read_text(encoding="utf-8")

    deps = pyproject["project"]["dependencies"]
    assert len(deps) > 0
    assert "mlx==0.32.5" in deps
    assert "mlx==0.32.5" in pyproject["build-system"]["requires"]
    assert venvstacks["runtimes"][0]["python_implementation"].startswith("cpython@3.11")
    assert "macosx_arm64" in venvstacks["frameworks"][0]["platforms"]
    assert "class Omlx" in formula_text


def test_macos_updater_sources_enforce_diskutil_and_atomic_swap() -> None:
    app_updater_swift = (
        _REPO_ROOT / "apps/omlx-mac/Sources/Updater/AppUpdater.swift"
    ).read_text(encoding="utf-8")
    installer_swift = (
        _REPO_ROOT / "apps/omlx-mac/Sources/Updater/UpdateInstaller.swift"
    ).read_text(encoding="utf-8")
    assert "diskutil" in app_updater_swift
    assert "RENAME_SWAP" in installer_swift


def test_macos_server_log_rotation_source_invariants() -> None:
    server_swift = (
        _REPO_ROOT / "apps/omlx-mac/Sources/Server/ServerProcess.swift"
    ).read_text(encoding="utf-8")
    rotate_call_idx = server_swift.find("ServerLogRotation.rotateIfNeeded(at: logURL)")
    create_call_idx = server_swift.find("createFile(atPath: logURL.path")
    assert rotate_call_idx > 0
    assert create_call_idx > rotate_call_idx
    assert "static let archiveLimit = 7" in server_swift
    assert "guard size > 0 else { return }" in server_swift
    pattern_match = re.search(r'pattern:\s*"([^"]+)"', server_swift)
    assert pattern_match is not None
    assert pattern_match.group(1) == "^[0-9]{4}-[0-9]{2}-[0-9]{2}-[0-9]{6}$"
