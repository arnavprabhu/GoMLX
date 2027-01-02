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
def test_staged_legacy_file_compliant_edit_passes_and_ignores_unstaged(
    tmp_path: Path,
) -> None:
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
    other = "def other(v: int) -> int:\n    return v\n"
    repo, _ = _init_repo(tmp_path, {"pkg/legacy.py": legacy, "pkg/other.py": other})

    (repo / "pkg/legacy.py").write_text(
        legacy.replace("    return v + 1\n", "    return v + 2\n"),
        encoding="utf-8",
    )
    _git(repo, "add", "pkg/legacy.py")

    # Unstaged edit to another tracked file and untracked file with violations
    # must not be swept into --staged mode.
    (repo / "pkg/other.py").write_text(
        "import os\ndef other(v:int)->int:\n    return 'bad'\n",
        encoding="utf-8",
    )
    (repo / "pkg/untracked_bad.py").write_text(
        "import os\ndef bad(x:int)->int:\n    return 'bad'\n",
        encoding="utf-8",
    )

    rc = check_static.main(["--check", "all", "--staged", "--repo-root", str(repo)])
    assert rc == 0


@pytest.mark.parametrize(
    ("check_name", "replacement"),
    [
        ("ruff", "    unused = 1\n    return v + 2\n"),
        ("black", "    return v+2\n"),
        ("mypy", "    return 'bad-type'\n"),
    ],
)
def test_staged_legacy_file_violation_on_changed_line_fails(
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
    repo, _ = _init_repo(tmp_path, {"pkg/legacy.py": legacy})
    (repo / "pkg/legacy.py").write_text(
        legacy.replace("    return v + 1\n", replacement),
        encoding="utf-8",
    )
    _git(repo, "add", "pkg/legacy.py")

    rc = check_static.main(
        ["--check", check_name, "--staged", "--repo-root", str(repo)]
    )
    assert rc != 0


@_REQUIRES_ALL_TOOLS
@pytest.mark.parametrize(
    ("content", "expected_zero"),
    [
        ("def add(a: int, b: int) -> int:\n    return a + b\n", True),
        ("import os\n\n\ndef add(a: int, b: int) -> int:\n    return a + b\n", False),
        ("def add(a:int,b:int)->int:\n    return a+b\n", False),
        ("def add(a: int, b: int) -> int:\n    return 'not-an-int'\n", False),
    ],
)
def test_staged_new_file_enforces_full_file(
    tmp_path: Path, content: str, expected_zero: bool
) -> None:
    repo, _ = _init_repo(tmp_path, {})
    target = repo / "pkg/new_mod.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    _git(repo, "add", "pkg/new_mod.py")

    rc = check_static.main(["--check", "all", "--staged", "--repo-root", str(repo)])
    assert (rc == 0) is expected_zero


@_REQUIRES_ALL_TOOLS
def test_staged_partial_staging_checks_only_staged_lines(tmp_path: Path) -> None:
    initial = (
        "def first(v: int) -> int:\n"
        "    return v + 1\n"
        "\n"
        "\n"
        "def second(v: int) -> int:\n"
        "    return v + 1\n"
    )
    repo, _ = _init_repo(tmp_path, {"pkg/partial.py": initial})

    # Stage a compliant edit in `first`.
    staged_content = initial.replace(
        "def first(v: int) -> int:\n    return v + 1\n",
        "def first(v: int) -> int:\n    return v + 2\n",
    )
    (repo / "pkg/partial.py").write_text(staged_content, encoding="utf-8")
    _git(repo, "add", "pkg/partial.py")

    # Add unstaged Ruff, Black, and Mypy violations in `second`.
    unstaged_content = staged_content.replace(
        "def second(v: int) -> int:\n    return v + 1\n",
        "def second(v: int) -> int:\n    unused = 1\n    return 'bad'+str(v)\n",
    )
    (repo / "pkg/partial.py").write_text(unstaged_content, encoding="utf-8")

    rc_partial = check_static.main(
        ["--check", "all", "--staged", "--repo-root", str(repo)]
    )
    assert rc_partial == 0

    # Once staged, the violations in `second` must fail.
    _git(repo, "add", "pkg/partial.py")
    rc_staged = check_static.main(
        ["--check", "all", "--staged", "--repo-root", str(repo)]
    )
    assert rc_staged != 0


@_REQUIRES_ALL_TOOLS
def test_staged_unstaged_lines_inserted_above_staged_hunk(tmp_path: Path) -> None:
    initial = (
        "def first(v: int) -> int:\n"
        "    return v + 1\n"
        "\n"
        "\n"
        "def second(v: int) -> int:\n"
        "    return v + 1\n"
    )
    repo, _ = _init_repo(tmp_path, {"pkg/shifted.py": initial})

    staged_content = initial.replace(
        "def second(v: int) -> int:\n    return v + 1\n",
        "def second(v: int) -> int:\n    return v + 2\n",
    )
    (repo / "pkg/shifted.py").write_text(staged_content, encoding="utf-8")
    _git(repo, "add", "pkg/shifted.py")

    # Insert unstaged violating lines ABOVE the staged hunk so working-tree line
    # numbers shift relative to the staged diff.
    unstaged_prefix = (
        "import os\n"
        "\n"
        "\n"
        "def bad_top(x:int)->int:\n"
        "    unused = 1\n"
        "    return 'wrong'\n"
        "\n"
        "\n"
    )
    (repo / "pkg/shifted.py").write_text(
        unstaged_prefix + staged_content, encoding="utf-8"
    )

    rc = check_static.main(["--check", "all", "--staged", "--repo-root", str(repo)])
    assert rc == 0


@pytest.mark.parametrize(
    ("check_name", "staged_replacement"),
    [
        ("ruff", "    unused = 1\n    return v + 2\n"),
        ("black", "    return v+2\n"),
        ("mypy", "    return 'bad-type'\n"),
    ],
)
def test_staged_violation_fixed_only_on_disk_still_fails(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    check_name: str,
    staged_replacement: str,
) -> None:
    if shutil.which(check_name) is None:
        pytest.skip(f"requires {check_name} on PATH")
    initial = "def helper(v: int) -> int:\n    return v + 1\n"
    repo, _ = _init_repo(tmp_path, {"pkg/skew.py": initial})

    (repo / "pkg/skew.py").write_text(
        initial.replace("    return v + 1\n", staged_replacement),
        encoding="utf-8",
    )
    _git(repo, "add", "pkg/skew.py")

    # Fix the violation only in the working tree without re-staging.
    (repo / "pkg/skew.py").write_text(
        "def helper(v: int) -> int:\n    return v + 2\n",
        encoding="utf-8",
    )

    rc = check_static.main(
        ["--check", check_name, "--staged", "--repo-root", str(repo)]
    )
    captured = capsys.readouterr()
    combined = captured.out + captured.err
    assert rc != 0
    assert "pkg/skew.py" in combined
    assert "gomlx-staged-" not in combined


@pytest.mark.parametrize(
    ("check_name", "bad_content"),
    [
        ("ruff", "import os\n\n\ndef add(a: int, b: int) -> int:\n    return a + b\n"),
        ("black", "def add(a:int,b:int)->int:\n    return a+b\n"),
        ("mypy", "def add(a: int, b: int) -> int:\n    return 'bad'\n"),
    ],
)
def test_staged_file_deleted_on_disk_still_checked(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    check_name: str,
    bad_content: str,
) -> None:
    if shutil.which(check_name) is None:
        pytest.skip(f"requires {check_name} on PATH")
    repo, _ = _init_repo(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/helper.py": "def inc(x: int) -> int:\n    return x + 1\n",
        },
    )
    target = repo / "pkg/deleted_staged.py"
    target.write_text(bad_content, encoding="utf-8")
    _git(repo, "add", "pkg/deleted_staged.py")
    target.unlink()

    rc_bad = check_static.main(
        ["--check", check_name, "--staged", "--repo-root", str(repo)]
    )
    captured = capsys.readouterr()
    combined = captured.out + captured.err
    assert rc_bad != 0
    assert "pkg/deleted_staged.py" in combined
    assert "gomlx-staged-" not in combined

    clean_content = (
        "from pkg.helper import inc\n"
        "\n"
        "\n"
        "def use_inc(x: int) -> int:\n"
        "    return inc(x)\n"
    )
    target.write_text(clean_content, encoding="utf-8")
    _git(repo, "add", "pkg/deleted_staged.py")
    target.unlink()

    rc_clean = check_static.main(
        ["--check", check_name, "--staged", "--repo-root", str(repo)]
    )
    assert rc_clean == 0


def test_staged_excludes_vendor_files(tmp_path: Path) -> None:
    bad_vendor = "import os\ndef bad(x:int)->int:\n    return 'wrong'\n"
    repo, _ = _init_repo(tmp_path, {})
    target = repo / "omlx/patches/demo_compat/vendor/mod.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(bad_vendor, encoding="utf-8")
    _git(repo, "add", "omlx/patches/demo_compat/vendor/mod.py")

    rc = check_static.main(["--check", "all", "--staged", "--repo-root", str(repo)])
    assert rc == 0


def _repo_with_main_merged_into_feature(
    tmp_path: Path, branch_content: str
) -> tuple[Path, str]:
    repo, initial_sha = _init_repo(
        tmp_path,
        {
            "pkg/branch_side.py": "def branch_helper(v: int) -> int:\n    return v\n",
            "pkg/main_side.py": "def main_helper(v: int) -> int:\n    return v\n",
        },
    )

    _git(repo, "checkout", "-b", "feature")
    _commit_changes(repo, {"pkg/branch_side.py": branch_content})

    _git(repo, "checkout", "main")
    _commit_changes(
        repo,
        {
            "pkg/main_side.py": (
                "import os\ndef main_helper(v:int)->int:\n    return 'wrong'\n"
            ),
        },
    )

    _git(repo, "checkout", "feature")
    _git(repo, "merge", "--no-edit", "main")
    return repo, initial_sha


@_REQUIRES_ALL_TOOLS
def test_merge_commit_excludes_merged_main_violations(tmp_path: Path) -> None:
    clean_branch = "def branch_helper(v: int) -> int:\n    return v + 1\n"
    repo, initial_sha = _repo_with_main_merged_into_feature(tmp_path, clean_branch)

    for base in (initial_sha, check_static.ZERO_SHA):
        rc = check_static.main(
            [
                "--check",
                "all",
                "--base",
                base,
                "--head",
                "HEAD",
                "--repo-root",
                str(repo),
            ]
        )
        assert rc == 0, base


@pytest.mark.parametrize(
    ("check_name", "branch_content"),
    [
        (
            "ruff",
            "import os\n\n\ndef branch_helper(v: int) -> int:\n    return v + 1\n",
        ),
        (
            "black",
            "def branch_helper(v:int)->int:\n    return v+1\n",
        ),
        (
            "mypy",
            "def branch_helper(v: int) -> int:\n    return 'not-an-int'\n",
        ),
    ],
)
def test_merge_commit_still_fails_on_branch_violations(
    tmp_path: Path, check_name: str, branch_content: str
) -> None:
    if shutil.which(check_name) is None:
        pytest.skip(f"requires {check_name} on PATH")
    repo, initial_sha = _repo_with_main_merged_into_feature(tmp_path, branch_content)

    for base in (initial_sha, check_static.ZERO_SHA):
        rc = check_static.main(
            [
                "--check",
                check_name,
                "--base",
                base,
                "--head",
                "HEAD",
                "--repo-root",
                str(repo),
            ]
        )
        assert rc != 0, base


@_REQUIRES_ALL_TOOLS
def test_merge_commit_on_main_checks_merged_changes(tmp_path: Path) -> None:
    repo, prev_main_sha = _init_repo(
        tmp_path,
        {"pkg/mod.py": "def helper(v: int) -> int:\n    return v\n"},
    )
    _git(repo, "checkout", "-b", "feature")
    _commit_changes(
        repo,
        {
            "pkg/mod.py": "import os\ndef helper(v:int)->int:\n    return 'wrong'\n",
        },
    )
    _git(repo, "checkout", "main")
    _git(repo, "merge", "--no-ff", "--no-edit", "feature")

    for base in (prev_main_sha, check_static.ZERO_SHA):
        rc = check_static.main(
            [
                "--check",
                "all",
                "--base",
                base,
                "--head",
                "HEAD",
                "--repo-root",
                str(repo),
            ]
        )
        assert rc != 0, base


_LEGACY_RENAME_SOURCE = (
    "import sys\n"
    "\n"
    "\n"
    "def legacy_bad(x:int)->int:\n"
    "    return 'wrong'\n"
    "\n"
    "\n"
    "def keep_one(v: int) -> int:\n"
    "    return v + 10\n"
    "\n"
    "\n"
    "def ok_helper(v: int) -> int:\n"
    "    return v + 1\n"
)


@_REQUIRES_ALL_TOOLS
def test_renamed_legacy_file_pure_and_compliant_edit_pass(tmp_path: Path) -> None:
    repo, base_sha = _init_repo(tmp_path, {"pkg/legacy.py": _LEGACY_RENAME_SOURCE})

    _git(repo, "mv", "pkg/legacy.py", "pkg/renamed.py")
    assert (
        check_static.main(["--check", "all", "--staged", "--repo-root", str(repo)]) == 0
    )
    _git(repo, "commit", "-m", "pure rename")
    assert (
        check_static.main(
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
        == 0
    )

    prev_sha = _git(repo, "rev-parse", "HEAD")
    _git(repo, "mv", "pkg/renamed.py", "pkg/renamed_again.py")
    compliant = _LEGACY_RENAME_SOURCE.replace(
        "    return v + 1\n", "    return v + 2\n"
    )
    (repo / "pkg/renamed_again.py").write_text(compliant, encoding="utf-8")
    _git(repo, "add", "pkg/renamed_again.py")

    # Unstaged violations on the renamed destination must not leak into --staged.
    (repo / "pkg/renamed_again.py").write_text(
        compliant.replace("    return v + 2\n", "    unused = 1\n    return 'bad'+v\n"),
        encoding="utf-8",
    )
    assert (
        check_static.main(["--check", "all", "--staged", "--repo-root", str(repo)]) == 0
    )

    (repo / "pkg/renamed_again.py").write_text(compliant, encoding="utf-8")
    _git(repo, "add", "pkg/renamed_again.py")
    _git(repo, "commit", "-m", "rename with compliant edit")
    assert (
        check_static.main(
            [
                "--check",
                "all",
                "--base",
                prev_sha,
                "--head",
                "HEAD",
                "--repo-root",
                str(repo),
            ]
        )
        == 0
    )


@pytest.mark.parametrize(
    ("check_name", "replacement"),
    [
        ("ruff", "    unused = 1\n    return v + 2\n"),
        ("black", "    return v+2\n"),
        ("mypy", "    return 'bad-type'\n"),
    ],
)
def test_renamed_file_violation_on_changed_line_fails(
    tmp_path: Path, check_name: str, replacement: str
) -> None:
    if shutil.which(check_name) is None:
        pytest.skip(f"requires {check_name} on PATH")
    repo, base_sha = _init_repo(tmp_path, {"pkg/legacy.py": _LEGACY_RENAME_SOURCE})
    _git(repo, "mv", "pkg/legacy.py", "pkg/renamed.py")
    updated = _LEGACY_RENAME_SOURCE.replace("    return v + 1\n", replacement)
    (repo / "pkg/renamed.py").write_text(updated, encoding="utf-8")
    _git(repo, "add", "pkg/renamed.py")

    status = _git(repo, "diff", "--cached", "--name-status")
    assert any(
        line.startswith("R") and line.endswith("\tpkg/renamed.py")
        for line in status.splitlines()
    ), status

    assert (
        check_static.main(["--check", check_name, "--staged", "--repo-root", str(repo)])
        != 0
    )
    if not _MISSING_TOOLS:
        assert (
            check_static.main(["--check", "all", "--staged", "--repo-root", str(repo)])
            != 0
        )

    _git(repo, "commit", "-m", "rename with violation")
    assert (
        check_static.main(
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
        != 0
    )
    if not _MISSING_TOOLS:
        assert (
            check_static.main(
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
            != 0
        )


@pytest.mark.parametrize(
    ("check_name", "replacement"),
    [
        ("ruff", "    unused = 1\n    return v + 2\n"),
        ("black", "    return v+2\n"),
        ("mypy", "    return 'bad-type'\n"),
    ],
)
def test_copied_file_violation_on_changed_line_fails(
    tmp_path: Path, check_name: str, replacement: str
) -> None:
    if shutil.which(check_name) is None:
        pytest.skip(f"requires {check_name} on PATH")
    repo, base_sha = _init_repo(tmp_path, {"pkg/legacy.py": _LEGACY_RENAME_SOURCE})
    _git(repo, "config", "diff.renames", "copies")

    edited_source = _LEGACY_RENAME_SOURCE.replace(
        "    return v + 10\n", "    return v + 11\n"
    )
    copied_bad = _LEGACY_RENAME_SOURCE.replace("    return v + 1\n", replacement)
    (repo / "pkg/legacy.py").write_text(edited_source, encoding="utf-8")
    (repo / "pkg/copied.py").write_text(copied_bad, encoding="utf-8")
    _git(repo, "add", "pkg/legacy.py", "pkg/copied.py")

    status = _git(repo, "diff", "--cached", "--name-status")
    assert any(
        line.startswith("C") and line.endswith("\tpkg/copied.py")
        for line in status.splitlines()
    ), status

    assert (
        check_static.main(["--check", check_name, "--staged", "--repo-root", str(repo)])
        != 0
    )
    if not _MISSING_TOOLS:
        assert (
            check_static.main(["--check", "all", "--staged", "--repo-root", str(repo)])
            != 0
        )

    _git(repo, "commit", "-m", "copy with violation")
    assert (
        check_static.main(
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
        != 0
    )
    if not _MISSING_TOOLS:
        assert (
            check_static.main(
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
            != 0
        )


@_REQUIRES_ALL_TOOLS
def test_copied_legacy_file_compliant_edit_passes(tmp_path: Path) -> None:
    repo, base_sha = _init_repo(tmp_path, {"pkg/legacy.py": _LEGACY_RENAME_SOURCE})
    _git(repo, "config", "diff.renames", "copies")

    (repo / "pkg/legacy.py").write_text(
        _LEGACY_RENAME_SOURCE.replace("    return v + 10\n", "    return v + 11\n"),
        encoding="utf-8",
    )
    (repo / "pkg/copied.py").write_text(
        _LEGACY_RENAME_SOURCE.replace("    return v + 1\n", "    return v + 2\n"),
        encoding="utf-8",
    )
    _git(repo, "add", "pkg/legacy.py", "pkg/copied.py")

    status = _git(repo, "diff", "--cached", "--name-status")
    assert any(
        line.startswith("C") and line.endswith("\tpkg/copied.py")
        for line in status.splitlines()
    ), status

    assert (
        check_static.main(["--check", "all", "--staged", "--repo-root", str(repo)]) == 0
    )
    _git(repo, "commit", "-m", "copy with compliant edit")
    assert (
        check_static.main(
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
        == 0
    )


def test_renamed_and_copied_vendor_files_remain_excluded(tmp_path: Path) -> None:
    repo, base_sha = _init_repo(tmp_path, {"pkg/source.py": _LEGACY_RENAME_SOURCE})
    _git(repo, "config", "diff.renames", "copies")

    vendor_dir = repo / "omlx/patches/demo_compat/vendor"
    vendor_dir.mkdir(parents=True, exist_ok=True)
    _git(repo, "mv", "pkg/source.py", "omlx/patches/demo_compat/vendor/renamed.py")
    bad_edit = _LEGACY_RENAME_SOURCE.replace(
        "    return v + 1\n", "    unused = 1\n    return 'bad'+str(v)\n"
    )
    (vendor_dir / "renamed.py").write_text(bad_edit, encoding="utf-8")
    _git(repo, "add", "omlx/patches/demo_compat/vendor/renamed.py")

    assert (
        check_static.main(["--check", "all", "--staged", "--repo-root", str(repo)]) == 0
    )
    _git(repo, "commit", "-m", "rename into vendor")
    assert (
        check_static.main(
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
        == 0
    )

    prev_sha = _git(repo, "rev-parse", "HEAD")
    (vendor_dir / "renamed.py").write_text(
        bad_edit.replace("    return v + 10\n", "    return v + 11\n"),
        encoding="utf-8",
    )
    (vendor_dir / "copied.py").write_text(
        bad_edit.replace("    return v + 10\n", "    return 'also-bad'\n"),
        encoding="utf-8",
    )
    _git(
        repo,
        "add",
        "omlx/patches/demo_compat/vendor/renamed.py",
        "omlx/patches/demo_compat/vendor/copied.py",
    )
    assert (
        check_static.main(["--check", "all", "--staged", "--repo-root", str(repo)]) == 0
    )
    _git(repo, "commit", "-m", "copy inside vendor")
    assert (
        check_static.main(
            [
                "--check",
                "all",
                "--base",
                prev_sha,
                "--head",
                "HEAD",
                "--repo-root",
                str(repo),
            ]
        )
        == 0
    )


@_REQUIRES_ALL_TOOLS
def test_black_line_ranges_import_boundary_false_positive_passes(
    tmp_path: Path,
) -> None:
    initial = (
        "import os\n" "\n" "\n" "def helper() -> str:\n" "    return os.getcwd()\n"
    )
    repo, base_sha = _init_repo(tmp_path, {"pkg/mod.py": initial})
    updated = (
        "import os\n"
        "import sys\n"
        "\n"
        "\n"
        "def helper() -> str:\n"
        "    return os.getcwd() + sys.version\n"
    )
    _commit_changes(repo, {"pkg/mod.py": updated})
    assert (
        check_static.main(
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
        == 0
    )
