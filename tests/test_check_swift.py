# SPDX-License-Identifier: Apache-2.0
"""Tests for diff-scoped SwiftLint and swift-format runner."""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import stat
import subprocess
import urllib.error
import zipfile
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from scripts import check_static, check_swift

REPO_ROOT = Path(__file__).resolve().parent.parent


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
    shutil.copy2(REPO_ROOT / ".swiftlint.yml", repo / ".swiftlint.yml")
    shutil.copy2(REPO_ROOT / ".swift-format", repo / ".swift-format")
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


def _make_zip_bytes(member: str, payload: bytes) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(member, payload)
    return buf.getvalue()


def _fake_urlopen(payload: bytes):
    def _open(url: str, timeout: int = 60) -> io.BytesIO:
        return io.BytesIO(payload)

    return _open


# --- Path filtering and scope collection ---


def test_is_first_party_swift_filters_roots_and_excludes_build_dirs() -> None:
    assert check_swift.is_first_party_swift("apps/omlx-mac/Sources/App/oMLXApp.swift")
    assert check_swift.is_first_party_swift(
        "apps/omlx-mac/Tests/oMLXTests/AppTests.swift"
    )
    assert not check_swift.is_first_party_swift(
        "apps/omlx-mac/build/SourcePackages/Foo/Bar.swift"
    )
    assert not check_swift.is_first_party_swift(
        "apps/omlx-mac/.build/checkouts/Pkg/File.swift"
    )
    assert not check_swift.is_first_party_swift(
        "apps/omlx-mac/oMLX.xcodeproj/Generated.swift"
    )
    assert not check_swift.is_first_party_swift("apps/omlx-web/Something.swift")
    assert not check_swift.is_first_party_swift("apps/omlx-mac/README.md")


def test_collect_swift_diff_scope_tracks_added_modified_and_excludes_other_files(
    tmp_path: Path,
) -> None:
    initial = "import Foundation\n\nlet alpha = 1\nlet beta = 2\nlet gamma = 3\n"
    repo, base_sha = _init_repo(
        tmp_path,
        {"apps/omlx-mac/Sources/App/Sample.swift": initial},
    )
    updated = initial.replace("let beta = 2\n", "let beta = 42\n")
    _commit_changes(
        repo,
        {
            "apps/omlx-mac/Sources/App/Sample.swift": updated,
            "apps/omlx-mac/Sources/App/NewFile.swift": "let added = true\n",
            "apps/omlx-mac/build/Generated.swift": "let ignored = 1\n",
            "omlx/server.py": "x = 1\n",
        },
    )

    scope = check_swift.collect_swift_diff_scope(repo, base_sha, "HEAD")
    assert scope.full_files == ["apps/omlx-mac/Sources/App/NewFile.swift"]
    assert scope.modified_ranges == {"apps/omlx-mac/Sources/App/Sample.swift": [(4, 4)]}


def test_collect_swift_target_scope_walks_directories_and_rejects_missing(
    tmp_path: Path,
) -> None:
    repo, _ = _init_repo(
        tmp_path,
        {
            "apps/omlx-mac/Sources/A.swift": "let a = 1\n",
            "apps/omlx-mac/Tests/B.swift": "let b = 2\n",
            "apps/omlx-mac/build/Ignored.swift": "let c = 3\n",
            "apps/omlx-mac/Notes.txt": "ignored\n",
        },
    )
    scope = check_swift.collect_swift_target_scope(repo, ["apps/omlx-mac"])
    assert scope.full_files == [
        "apps/omlx-mac/Sources/A.swift",
        "apps/omlx-mac/Tests/B.swift",
    ]
    assert scope.modified_ranges == {}

    with pytest.raises(FileNotFoundError):
        check_swift.collect_swift_target_scope(repo, ["apps/omlx-mac/Missing.swift"])


def test_staged_materialization_reads_index_and_copies_configs(tmp_path: Path) -> None:
    repo, _ = _init_repo(
        tmp_path,
        {"apps/omlx-mac/Sources/App/Main.swift": "let value = 1\n"},
    )
    target = repo / "apps/omlx-mac/Sources/App/Main.swift"
    target.write_text("let value = 2 // staged\n", encoding="utf-8")
    _git(repo, "add", "apps/omlx-mac/Sources/App/Main.swift")
    # Modify on disk without re-staging; staged materialization must read index.
    target.write_text("let value = 3 // unstaged\n", encoding="utf-8")

    scope = check_swift.collect_swift_diff_scope(repo, None, None, staged=True)
    assert scope.modified_ranges == {"apps/omlx-mac/Sources/App/Main.swift": [(1, 1)]}

    with check_swift._materialize_staged_swift_files(
        repo, scope.all_files
    ) as staged_root:
        assert (staged_root / ".swiftlint.yml").is_file()
        assert (staged_root / ".swift-format").is_file()
        staged_content = (
            staged_root / "apps/omlx-mac/Sources/App/Main.swift"
        ).read_text(encoding="utf-8")
        assert staged_content == "let value = 2 // staged\n"


# --- SwiftLint binary cache and SHA-256 verification ---


def test_get_cache_dir_respects_xdg_and_platform_defaults(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    xdg = tmp_path / "xdg-cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg))
    assert (
        check_swift.get_cache_dir()
        == xdg / "omlx" / "swiftlint" / check_swift.SWIFTLINT_VERSION
    )

    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    monkeypatch.setattr(check_swift.platform, "system", lambda: "Darwin")
    assert (
        check_swift.get_cache_dir()
        == tmp_path
        / "Library"
        / "Caches"
        / "omlx"
        / "swiftlint"
        / check_swift.SWIFTLINT_VERSION
    )

    monkeypatch.setattr(check_swift.platform, "system", lambda: "Linux")
    assert (
        check_swift.get_cache_dir()
        == tmp_path / ".cache" / "omlx" / "swiftlint" / check_swift.SWIFTLINT_VERSION
    )


def test_ensure_swiftlint_binary_downloads_verifies_and_extracts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    bin_payload = b"#!/bin/sh\necho swiftlint\n"
    zip_payload = _make_zip_bytes("swiftlint", bin_payload)
    zip_digest = hashlib.sha256(zip_payload).hexdigest()
    bin_digest = hashlib.sha256(bin_payload).hexdigest()
    cache_root = tmp_path / "cache"

    monkeypatch.setenv("XDG_CACHE_HOME", str(cache_root))
    monkeypatch.setattr(
        check_swift, "get_swiftlint_asset_name", lambda: "portable_swiftlint.zip"
    )
    monkeypatch.setitem(
        check_swift.SWIFTLINT_ASSETS,
        check_swift.SWIFTLINT_VERSION,
        {
            "portable_swiftlint.zip": {
                "zip_sha256": zip_digest,
                "bin_sha256": bin_digest,
                "member": "swiftlint",
            }
        },
    )
    monkeypatch.setattr(
        check_swift.urllib.request, "urlopen", _fake_urlopen(zip_payload)
    )

    binary = check_swift.ensure_swiftlint_binary()
    expected = (
        cache_root / "omlx" / "swiftlint" / check_swift.SWIFTLINT_VERSION / "swiftlint"
    )
    assert binary == expected
    assert binary.read_bytes() == bin_payload
    assert stat.S_IMODE(binary.stat().st_mode) == 0o755
    assert [p.name for p in expected.parent.iterdir()] == ["swiftlint"]


def test_zip_digest_mismatch_rejects_before_chmod_and_cleans_temp(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo, base_sha = _init_repo(tmp_path, {})
    _commit_changes(repo, {"apps/omlx-mac/Sources/New.swift": "let ok = 1\n"})
    cache_root = tmp_path / "cache"

    monkeypatch.setenv("XDG_CACHE_HOME", str(cache_root))
    monkeypatch.setattr(
        check_swift, "get_swiftlint_asset_name", lambda: "portable_swiftlint.zip"
    )
    monkeypatch.setitem(
        check_swift.SWIFTLINT_ASSETS,
        check_swift.SWIFTLINT_VERSION,
        {
            "portable_swiftlint.zip": {
                "zip_sha256": "0" * 64,
                "bin_sha256": "1" * 64,
                "member": "swiftlint",
            }
        },
    )
    monkeypatch.setattr(
        check_swift.urllib.request, "urlopen", _fake_urlopen(b"tampered-zip")
    )

    chmod_calls: list[Path] = []
    orig_chmod = Path.chmod

    def _spy_chmod(self: Path, mode: int, *, follow_symlinks: bool = True) -> None:
        chmod_calls.append(self)
        orig_chmod(self, mode, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(Path, "chmod", _spy_chmod)

    rc = check_swift.main(
        [
            "--check",
            "lint",
            "--base",
            base_sha,
            "--head",
            "HEAD",
            "--repo-root",
            str(repo),
        ]
    )
    assert rc == 1
    assert chmod_calls == []
    assert "SHA-256 mismatch" in capsys.readouterr().err
    cache_dir = cache_root / "omlx" / "swiftlint" / check_swift.SWIFTLINT_VERSION
    assert list(cache_dir.iterdir()) == []


def test_tampered_cache_rejected_before_subprocess(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo, base_sha = _init_repo(tmp_path, {})
    _commit_changes(repo, {"apps/omlx-mac/Sources/New.swift": "let ok = 1\n"})
    cache_root = tmp_path / "cache"
    cache_dir = cache_root / "omlx" / "swiftlint" / check_swift.SWIFTLINT_VERSION
    cache_dir.mkdir(parents=True)
    (cache_dir / "swiftlint").write_bytes(b"corrupted-binary")

    monkeypatch.setenv("XDG_CACHE_HOME", str(cache_root))
    monkeypatch.setattr(
        check_swift, "get_swiftlint_asset_name", lambda: "portable_swiftlint.zip"
    )
    lint_mock = MagicMock()
    monkeypatch.setattr(check_swift, "run_swiftlint", lint_mock)

    rc = check_swift.main(
        [
            "--check",
            "lint",
            "--no-download",
            "--base",
            base_sha,
            "--head",
            "HEAD",
            "--repo-root",
            str(repo),
        ]
    )
    assert rc == 1
    lint_mock.assert_not_called()
    assert "SHA-256 mismatch" in capsys.readouterr().err


def test_missing_pinned_digest_and_no_download_and_url_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cache_root = tmp_path / "cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache_root))
    monkeypatch.setattr(
        check_swift, "get_swiftlint_asset_name", lambda: "portable_swiftlint.zip"
    )

    with pytest.raises(RuntimeError, match="make lint-swift"):
        check_swift.ensure_swiftlint_binary(allow_download=False)

    def _failing_open(url: str, timeout: int = 60) -> io.BytesIO:
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(check_swift.urllib.request, "urlopen", _failing_open)
    with pytest.raises(urllib.error.URLError, match="offline"):
        check_swift.ensure_swiftlint_binary(allow_download=True)
    cache_dir = cache_root / "omlx" / "swiftlint" / check_swift.SWIFTLINT_VERSION
    assert list(cache_dir.iterdir()) == []

    monkeypatch.setattr(check_swift, "SWIFTLINT_VERSION", "9.9.9")
    with pytest.raises(KeyError, match="9.9.9"):
        check_swift.ensure_swiftlint_binary()
    assert capsys.readouterr().err == ""


# --- SwiftLint JSON filtering ---


def test_run_swiftlint_filters_modified_ranges_and_keeps_full_files(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = tmp_path / "repo"
    (repo / "apps/omlx-mac/Sources").mkdir(parents=True)
    (repo / ".swiftlint.yml").write_text("disabled_rules: []\n", encoding="utf-8")
    mod_file = repo / "apps/omlx-mac/Sources/Legacy.swift"
    add_file = repo / "apps/omlx-mac/Sources/Added.swift"
    mod_file.write_text("let a = 1\nlet b = 2\nlet c = 3\n", encoding="utf-8")
    add_file.write_text("let d = 4\n", encoding="utf-8")

    payload = [
        {
            "file": str(mod_file.resolve()),
            "line": 1,
            "character": 5,
            "rule_id": "colon",
            "severity": "Warning",
            "reason": "Untouched legacy violation",
        },
        {
            "file": str(mod_file.resolve()),
            "line": 3,
            "character": None,
            "rule_id": "trailing_newline",
            "severity": "Warning",
            "reason": "Modified line violation",
        },
        {
            "file": str(add_file.resolve()),
            "line": 1,
            "character": 1,
            "rule_id": "empty_count",
            "severity": "Error",
            "reason": "Added file violation",
        },
    ]

    def _fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        assert "--reporter" in cmd and "json" in cmd
        assert "--config" in cmd
        return subprocess.CompletedProcess(
            cmd, 2, stdout=json.dumps(payload), stderr=""
        )

    monkeypatch.setattr(check_swift.subprocess, "run", _fake_run)

    scope = check_static.DiffScope(
        full_files=["apps/omlx-mac/Sources/Added.swift"],
        modified_ranges={"apps/omlx-mac/Sources/Legacy.swift": [(3, 3)]},
    )
    rc = check_swift.run_swiftlint(repo, scope, Path("/fake/swiftlint"))
    out = capsys.readouterr().out
    assert rc == 1
    assert "Untouched legacy violation" not in out
    assert (
        "apps/omlx-mac/Sources/Legacy.swift:3:1: [Warning] trailing_newline: Modified line violation"
        in out
    )
    assert (
        "apps/omlx-mac/Sources/Added.swift:1:1: [Error] empty_count: Added file violation"
        in out
    )


def test_run_swiftlint_passes_when_only_untouched_legacy_lines_violate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = tmp_path / "repo"
    (repo / "apps/omlx-mac/Sources").mkdir(parents=True)
    mod_file = repo / "apps/omlx-mac/Sources/Legacy.swift"
    mod_file.write_text("let a:Int=1\nlet b = 2\n", encoding="utf-8")

    payload = [
        {
            "file": str(mod_file.resolve()),
            "line": 1,
            "character": 6,
            "rule_id": "colon",
            "severity": "Warning",
            "reason": "Legacy line",
        }
    ]
    monkeypatch.setattr(
        check_swift.subprocess,
        "run",
        lambda cmd, **kwargs: subprocess.CompletedProcess(
            cmd, 2, stdout=json.dumps(payload), stderr=""
        ),
    )

    scope = check_static.DiffScope(
        modified_ranges={"apps/omlx-mac/Sources/Legacy.swift": [(2, 2)]}
    )
    assert check_swift.run_swiftlint(repo, scope, Path("/fake/swiftlint")) == 0
    assert capsys.readouterr().out == ""


def test_run_swiftlint_fails_strictly_on_tool_error_or_bad_json(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    repo = tmp_path / "repo"
    scope = check_static.DiffScope(full_files=["apps/omlx-mac/Sources/A.swift"])

    monkeypatch.setattr(
        check_swift.subprocess,
        "run",
        lambda cmd, **kwargs: subprocess.CompletedProcess(
            cmd, 3, stdout="", stderr="invalid config"
        ),
    )
    assert check_swift.run_swiftlint(repo, scope, Path("/fake/swiftlint")) == 3

    monkeypatch.setattr(
        check_swift.subprocess,
        "run",
        lambda cmd, **kwargs: subprocess.CompletedProcess(
            cmd, 0, stdout="not-json", stderr=""
        ),
    )
    assert check_swift.run_swiftlint(repo, scope, Path("/fake/swiftlint")) == 1


# --- swift-format hunk filtering ---


def test_format_diff_overlaps_ranges_filters_untouched_legacy_lines() -> None:
    original = (
        "let legacyBad=1+2\n" "let okOne = 1\n" "let okTwo = 2\n" "let okThree = 3\n"
    )
    formatted = (
        "let legacyBad = 1 + 2\n"
        "let okOne = 1\n"
        "let okTwo = 2\n"
        "let okThree = 3\n"
    )
    assert (
        check_swift.format_diff_overlaps_ranges(
            "apps/omlx-mac/Sources/Demo.swift", original, formatted, [(3, 4)]
        )
        == []
    )
    overlaps = check_swift.format_diff_overlaps_ranges(
        "apps/omlx-mac/Sources/Demo.swift", original, formatted, [(1, 1)]
    )
    assert overlaps
    joined = "".join(overlaps)
    assert "-let legacyBad=1+2" in joined
    assert "+let legacyBad = 1 + 2" in joined


def test_run_swift_format_checks_full_and_modified_ranges_and_missing_xcrun(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = tmp_path / "repo"
    (repo / "apps/omlx-mac/Sources").mkdir(parents=True)
    (repo / ".swift-format").write_text('{"version": 1}\n', encoding="utf-8")
    target = repo / "apps/omlx-mac/Sources/Demo.swift"
    original = "let legacy=1\nlet clean = 2\n"
    formatted = "let legacy = 1\nlet clean = 2\n"
    target.write_text(original, encoding="utf-8")

    scope_clean_edit = check_static.DiffScope(
        modified_ranges={"apps/omlx-mac/Sources/Demo.swift": [(2, 2)]}
    )
    scope_bad_edit = check_static.DiffScope(
        modified_ranges={"apps/omlx-mac/Sources/Demo.swift": [(1, 1)]}
    )

    monkeypatch.setattr(check_swift.shutil, "which", lambda name: None)
    assert check_swift.run_swift_format(repo, scope_clean_edit) == 1
    assert "xcrun" in capsys.readouterr().err

    monkeypatch.setattr(check_swift.shutil, "which", lambda name: "/usr/bin/xcrun")
    orig_run = subprocess.run

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[0] == "xcrun":
            assert "--configuration" in cmd
            return subprocess.CompletedProcess(cmd, 0, stdout=formatted, stderr="")
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=orig_run(cmd, **kwargs).stdout,
            stderr="",
        )

    monkeypatch.setattr(check_swift.subprocess, "run", _fake_run)

    assert check_swift.run_swift_format(repo, scope_clean_edit) == 0
    assert capsys.readouterr().out == ""

    assert check_swift.run_swift_format(repo, scope_bad_edit) == 1
    diff_out = capsys.readouterr().out
    assert "-let legacy=1" in diff_out
    assert "+let legacy = 1" in diff_out


# --- CLI behavior ---


def test_main_no_changed_swift_files_exits_zero_without_tools(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    repo, base_sha = _init_repo(tmp_path, {"README.md": "hello\n"})
    _commit_changes(repo, {"README.md": "hello world\n"})

    ensure_mock = MagicMock()
    format_mock = MagicMock()
    monkeypatch.setattr(check_swift, "ensure_swiftlint_binary", ensure_mock)
    monkeypatch.setattr(check_swift, "run_swift_format", format_mock)

    rc = check_swift.main(
        [
            "--check",
            "all",
            "--base",
            base_sha,
            "--head",
            "HEAD",
            "--no-download",
            "--repo-root",
            str(repo),
        ]
    )
    assert rc == 0
    ensure_mock.assert_not_called()
    format_mock.assert_not_called()


def test_main_format_only_skips_swiftlint_download(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    repo, base_sha = _init_repo(tmp_path, {})
    _commit_changes(repo, {"apps/omlx-mac/Sources/New.swift": "let ok = 1\n"})

    ensure_mock = MagicMock()
    monkeypatch.setattr(check_swift, "ensure_swiftlint_binary", ensure_mock)
    monkeypatch.setattr(check_swift, "run_swift_format", lambda *a, **kw: 0)

    rc = check_swift.main(
        [
            "--check",
            "format",
            "--base",
            base_sha,
            "--head",
            "HEAD",
            "--repo-root",
            str(repo),
        ]
    )
    assert rc == 0
    ensure_mock.assert_not_called()


def test_main_rejects_staged_with_base_or_paths() -> None:
    with pytest.raises(SystemExit) as exc_info:
        check_swift.main(["--staged", "--base", "HEAD~1"])
    assert exc_info.value.code == 2


# --- CI and pre-commit integration ---


def test_ci_and_precommit_wire_swift_checks() -> None:
    ci_text = (REPO_ROOT / ".github/workflows/ci.yml").read_text("utf-8")
    assert "tests/test_check_swift.py" in ci_text
    assert "gomlx-swift-static-checks" in ci_text
    for required_path in ("scripts/check_swift.py", ".swiftlint.yml", ".swift-format"):
        assert required_path in ci_text

    mac_job_start = ci_text.index("  mac-app-build-run:")
    mac_gate_start = ci_text.index("  mac-app-build:")
    mac_job_block = ci_text[mac_job_start:mac_gate_start]
    assert "fetch-depth: 0" in mac_job_block
    assert "Cache SwiftLint CLI" in mac_job_block
    swift_idx = mac_job_block.index("Check Swift lint and format (diff-scoped)")
    xcode_idx = mac_job_block.index("Build and test the macOS app")
    assert swift_idx < xcode_idx
    assert "scripts/check_swift.py --check all" in mac_job_block

    precommit_text = (REPO_ROOT / ".pre-commit-config.yaml").read_text("utf-8")
    assert "id: gomlx-swift-static-checks" in precommit_text
    assert "scripts/check_swift.py --check all --staged" in precommit_text
    assert r"^apps/omlx-mac/.*\.swift$" in precommit_text
