# SPDX-License-Identifier: Apache-2.0
"""Tests for diff-scoped and targeted Ruff, Black, and Mypy checks."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from scripts import check_static

REPO_ROOT = Path(__file__).resolve().parent.parent
_ALL_TOOLS = ("ruff", "black", "mypy")
_MISSING_TOOLS = [tool for tool in _ALL_TOOLS if shutil.which(tool) is None]
_REQUIRES_ALL_TOOLS = pytest.mark.skipif(
    bool(_MISSING_TOOLS),
    reason=f"requires static analysis tools on PATH: {', '.join(_MISSING_TOOLS)}",
)
_REQUIRES_RUFF = pytest.mark.skipif(
    shutil.which("ruff") is None,
    reason="requires ruff on PATH",
)
_REQUIRES_MYPY = pytest.mark.skipif(
    shutil.which("mypy") is None,
    reason="requires mypy on PATH",
)


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo,
        text=True,
        capture_output=True,
        check=True,
    )
    return proc.stdout.strip()


def _init_repo(tmp_path: Path, initial_files: dict[str, str]) -> tuple[Path, str]:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "ci@example.com")
    _git(repo, "config", "user.name", "CI Test")
    shutil.copy2(REPO_ROOT / "pyproject.toml", repo / "pyproject.toml")
    for rel, content in initial_files.items():
        target = repo / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial")
    base_sha = _git(repo, "rev-parse", "HEAD")
    return repo, base_sha


def _commit_changes(repo: Path, updates: dict[str, str]) -> None:
    for rel, content in updates.items():
        target = repo / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "change")


@_REQUIRES_RUFF
def test_pyproject_ruff_emits_no_deprecation_warnings() -> None:
    proc = subprocess.run(
        ["ruff", "check", "scripts/check_static.py"],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0
    assert proc.stderr == ""


@_REQUIRES_ALL_TOOLS
def test_clean_new_file_passes_all_checks(tmp_path: Path) -> None:
    repo, base_sha = _init_repo(tmp_path, {})
    _commit_changes(
        repo,
        {
            "pkg/clean.py": ("def add(a: int, b: int) -> int:\n" "    return a + b\n"),
        },
    )
    rc = check_static.main(
        [
            "--check",
            "all",
            "--base",
            base_sha,
            "--head",
            "HEAD",
            "--repo-root",
            str(repo),
        ]
    )
    assert rc == 0


@_REQUIRES_ALL_TOOLS
@pytest.mark.parametrize(
    ("check_name", "content"),
    [
        (
            "ruff",
            "import os\n\n\ndef add(a: int, b: int) -> int:\n    return a + b\n",
        ),
        (
            "black",
            "def add(a:int,b:int)->int:\n    return a+b\n",
        ),
        (
            "mypy",
            "def add(a: int, b: int) -> int:\n    return 'not-an-int'\n",
        ),
    ],
)
def test_new_file_violations_fail_strictly(
    tmp_path: Path, check_name: str, content: str
) -> None:
    repo, base_sha = _init_repo(tmp_path, {})
    _commit_changes(repo, {"pkg/bad.py": content})
    rc = check_static.main(
        [
            "--check",
            check_name,
            "--base",
            base_sha,
            "--head",
            "HEAD",
            "--repo-root",
            str(repo),
        ]
    )
    assert rc != 0
    rc_all = check_static.main(
        [
            "--check",
            "all",
            "--base",
            base_sha,
            "--head",
            "HEAD",
            "--repo-root",
            str(repo),
        ]
    )
    assert rc_all != 0


@_REQUIRES_ALL_TOOLS
def test_legacy_file_compliant_edit_passes_without_reformatting(tmp_path: Path) -> None:
    legacy = (
        "import sys\n"
        "\n"
        "\n"
        "def legacy_bad(x:int)->int:\n"
        "    return 'wrong'\n"
        "\n"
        "\n"
        "def ok_helper(v: int) -> int:\n"
        "    return v + 1\n"
    )
    repo, base_sha = _init_repo(tmp_path, {"pkg/legacy.py": legacy})
    updated = legacy.replace("    return v + 1\n", "    return v + 2\n")
    _commit_changes(repo, {"pkg/legacy.py": updated})
    rc = check_static.main(
        [
            "--check",
            "all",
            "--base",
            base_sha,
            "--head",
            "HEAD",
            "--repo-root",
            str(repo),
        ]
    )
    assert rc == 0


@pytest.mark.parametrize(
    ("check_name", "replacement"),
    [
        ("ruff", "    unused = 1\n    return v + 2\n"),
        ("black", "    return v+2\n"),
        ("mypy", "    return 'bad-type'\n"),
    ],
)
def test_legacy_file_violation_on_changed_line_fails(
    tmp_path: Path, check_name: str, replacement: str
) -> None:
    if shutil.which(check_name) is None:
        pytest.skip(f"requires {check_name} on PATH")
    legacy = (
        "import sys\n"
        "\n"
        "\n"
        "def legacy_bad(x:int)->int:\n"
        "    return 'wrong'\n"
        "\n"
        "\n"
        "def ok_helper(v: int) -> int:\n"
        "    return v + 1\n"
    )
    repo, base_sha = _init_repo(tmp_path, {"pkg/legacy.py": legacy})
    updated = legacy.replace("    return v + 1\n", replacement)
    _commit_changes(repo, {"pkg/legacy.py": updated})
    rc = check_static.main(
        [
            "--check",
            check_name,
            "--base",
            base_sha,
            "--head",
            "HEAD",
            "--repo-root",
            str(repo),
        ]
    )
    assert rc != 0


def test_vendor_files_excluded_across_all_checks(tmp_path: Path) -> None:
    bad_vendor = "import os\n" "def bad(x:int)->int:\n" "    return 'wrong'\n"
    repo, base_sha = _init_repo(tmp_path, {})
    _commit_changes(
        repo,
        {"omlx/patches/demo_compat/vendor/mod.py": bad_vendor},
    )
    rc_diff = check_static.main(
        [
            "--check",
            "all",
            "--base",
            base_sha,
            "--head",
            "HEAD",
            "--repo-root",
            str(repo),
        ]
    )
    assert rc_diff == 0
    rc_target = check_static.main(
        ["--check", "all", "--repo-root", str(repo), "omlx/patches"]
    )
    assert rc_target == 0


@_REQUIRES_MYPY
def test_targeted_file_check_enforces_full_file(tmp_path: Path) -> None:
    repo, _ = _init_repo(
        tmp_path,
        {
            "pkg/target.py": ("def broken(x: int) -> int:\n" "    return 'oops'\n"),
        },
    )
    rc = check_static.main(
        ["--check", "mypy", "--repo-root", str(repo), "pkg/target.py"]
    )
    assert rc != 0


@_REQUIRES_ALL_TOOLS
def test_import_edit_before_class_passes_ruff_and_black(tmp_path: Path) -> None:
    initial = (
        "from typing import Any, Dict\n"
        "\n"
        "\n"
        "class Sample:\n"
        "    def __init__(self, value: Any) -> None:\n"
        "        self.value = value\n"
    )
    repo, base_sha = _init_repo(tmp_path, {"pkg/sample.py": initial})
    updated = initial.replace(
        "from typing import Any, Dict\n", "from typing import Any\n"
    )
    _commit_changes(repo, {"pkg/sample.py": updated})
    rc = check_static.main(
        [
            "--check",
            "all",
            "--base",
            base_sha,
            "--head",
            "HEAD",
            "--repo-root",
            str(repo),
        ]
    )
    assert rc == 0
