# SPDX-License-Identifier: Apache-2.0
"""Tests for Node syntax checks and diff-scoped Biome lint/format runner."""

from __future__ import annotations

import hashlib
import io
import shutil
import stat
import subprocess
import urllib.error
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from scripts import check_js

REPO_ROOT = Path(__file__).resolve().parent.parent
_REQUIRES_NODE = pytest.mark.skipif(
    shutil.which("node") is None,
    reason="requires node on PATH",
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
    shutil.copy2(REPO_ROOT / "biome.json", repo / "biome.json")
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


def _fake_urlopen(payload: bytes):
    def _open(url: str, timeout: int = 60) -> io.BytesIO:
        return io.BytesIO(payload)

    return _open


def _biome_binary_or_skip() -> Path:
    try:
        return check_js.ensure_biome_binary(allow_download=True)
    except (RuntimeError, KeyError, urllib.error.URLError) as exc:
        pytest.skip(f"Biome binary unavailable: {exc}")
        raise AssertionError("unreachable") from exc


# --- Discovery and vendored exclusion ---


def test_is_vendored_js_matches_all_vendored_patterns() -> None:
    vendored = [
        "apps/omlx-web/omlx_web/static/js/alpine.min.js",
        "apps/omlx-web/omlx_web/static/js/gridstack-all.js",
        "apps/omlx-web/omlx_web/static/js/highlight.min.js",
        "apps/omlx-web/omlx_web/static/js/hljs-bash.min.js",
        "apps/omlx-web/omlx_web/static/js/hljs-javascript.min.js",
        "apps/omlx-web/omlx_web/static/js/hljs-json.min.js",
        "apps/omlx-web/omlx_web/static/js/hljs-python.min.js",
        "apps/omlx-web/omlx_web/static/js/katex-auto-render.min.js",
        "apps/omlx-web/omlx_web/static/js/katex.min.js",
        "apps/omlx-web/omlx_web/static/js/lucide.min.js",
        "apps/omlx-web/omlx_web/static/js/marked-highlight.umd.js",
        "apps/omlx-web/omlx_web/static/js/marked.umd.js",
        "apps/omlx-web/omlx_web/static/js/purify.min.js",
    ]
    for path in vendored:
        assert check_js.is_vendored_js(path) is True
        assert check_js.is_first_party_js(path) is False


def test_discover_js_files_excludes_vendored_and_includes_first_party() -> None:
    discovered = check_js.discover_js_files(REPO_ROOT)
    assert ".github/scripts/triage.js" in discovered
    assert "apps/omlx-web/tailwind.config.js" in discovered
    assert "apps/omlx-web/omlx_web/static/js/feedback.js" in discovered
    assert "apps/omlx-web/omlx_web/static/js/dashboard.js" in discovered
    assert "apps/omlx-web/tests/common_js.test.cjs" in discovered
    assert all(not check_js.is_vendored_js(p) for p in discovered)
    assert "apps/omlx-web/omlx_web/static/js/alpine.min.js" not in discovered
    assert "apps/omlx-web/omlx_web/static/js/gridstack-all.js" not in discovered
    assert "apps/omlx-web/omlx_web/static/js/marked.umd.js" not in discovered
    assert len(discovered) >= 48


def test_vendored_files_excluded_across_diff_staged_and_target_modes(
    tmp_path: Path,
) -> None:
    broken_vendor = "const broken = {{{;\n"
    repo, base_sha = _init_repo(tmp_path, {})
    _commit_changes(
        repo,
        {
            "apps/omlx-web/omlx_web/static/js/vendor.min.js": broken_vendor,
            "apps/omlx-web/omlx_web/static/js/lib.umd.js": broken_vendor,
            "apps/omlx-web/omlx_web/static/js/gridstack-all.js": broken_vendor,
        },
    )
    assert (
        check_js.main(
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
        == 0
    )
    assert (
        check_js.main(
            [
                "--check",
                "all",
                "--no-download",
                "--repo-root",
                str(repo),
                "apps/omlx-web/omlx_web/static/js",
            ]
        )
        == 0
    )

    staged_vendor = repo / "apps/omlx-web/omlx_web/static/js/extra.min.js"
    staged_vendor.write_text(broken_vendor, encoding="utf-8")
    _git(repo, "add", "apps/omlx-web/omlx_web/static/js/extra.min.js")
    assert (
        check_js.main(
            ["--check", "all", "--staged", "--no-download", "--repo-root", str(repo)]
        )
        == 0
    )


# --- Format diff range filtering ---


def test_format_diff_overlaps_ranges_filters_untouched_legacy_lines() -> None:
    original = (
        "const legacyBad=1+2;\n"
        "const okOne = 1;\n"
        "const okTwo = 2;\n"
        "const okThree = 3;\n"
    )
    formatted = (
        "const legacyBad = 1 + 2;\n"
        "const okOne = 1;\n"
        "const okTwo = 2;\n"
        "const okThree = 3;\n"
    )
    assert (
        check_js.format_diff_overlaps_ranges(
            "apps/omlx-web/omlx_web/static/js/demo.js",
            original,
            formatted,
            [(3, 4)],
        )
        == []
    )
    overlaps = check_js.format_diff_overlaps_ranges(
        "apps/omlx-web/omlx_web/static/js/demo.js",
        original,
        formatted,
        [(1, 1)],
    )
    assert overlaps
    joined = "".join(overlaps)
    assert "-const legacyBad=1+2;" in joined
    assert "+const legacyBad = 1 + 2;" in joined


# --- Biome binary cache and SHA-256 verification ---


def test_get_cache_dir_respects_xdg_and_platform_defaults(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    xdg = tmp_path / "xdg-cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg))
    assert check_js.get_cache_dir() == xdg / "omlx" / "biome" / check_js.BIOME_VERSION

    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    monkeypatch.setattr(check_js.platform, "system", lambda: "Darwin")
    assert (
        check_js.get_cache_dir()
        == tmp_path / "Library" / "Caches" / "omlx" / "biome" / check_js.BIOME_VERSION
    )

    monkeypatch.setattr(check_js.platform, "system", lambda: "Linux")
    assert (
        check_js.get_cache_dir()
        == tmp_path / ".cache" / "omlx" / "biome" / check_js.BIOME_VERSION
    )


def test_ensure_biome_binary_downloads_and_verifies_into_user_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    payload = b"#!/bin/sh\necho biome\n"
    digest = hashlib.sha256(payload).hexdigest()
    cache_root = tmp_path / "cache"

    monkeypatch.setenv("XDG_CACHE_HOME", str(cache_root))
    monkeypatch.setattr(check_js, "get_binary_name", lambda: "biome-linux-x64")
    monkeypatch.setitem(
        check_js.BIOME_SHA256,
        check_js.BIOME_VERSION,
        {"biome-linux-x64": digest},
    )
    monkeypatch.setattr(check_js.urllib.request, "urlopen", _fake_urlopen(payload))

    binary = check_js.ensure_biome_binary()

    expected = (
        cache_root / "omlx" / "biome" / check_js.BIOME_VERSION / "biome-linux-x64"
    )
    assert binary == expected
    assert binary.read_bytes() == payload
    assert stat.S_IMODE(binary.stat().st_mode) == 0o755
    assert [p.name for p in expected.parent.iterdir()] == ["biome-linux-x64"]


def test_digest_mismatch_rejects_before_chmod_and_subprocess(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo, base_sha = _init_repo(tmp_path, {})
    _commit_changes(
        repo, {"apps/omlx-web/omlx_web/static/js/new.js": "console.log(1);\n"}
    )
    cache_root = tmp_path / "cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache_root))
    monkeypatch.setattr(check_js, "get_binary_name", lambda: "biome-linux-x64")
    monkeypatch.setitem(
        check_js.BIOME_SHA256,
        check_js.BIOME_VERSION,
        {"biome-linux-x64": "0" * 64},
    )
    monkeypatch.setattr(
        check_js.urllib.request, "urlopen", _fake_urlopen(b"tampered-biome")
    )

    chmod_calls: list[Path] = []
    orig_chmod = Path.chmod

    def _spy_chmod(self: Path, mode: int, *, follow_symlinks: bool = True) -> None:
        chmod_calls.append(self)
        orig_chmod(self, mode, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(Path, "chmod", _spy_chmod)

    rc = check_js.main(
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
    cache_dir = cache_root / "omlx" / "biome" / check_js.BIOME_VERSION
    assert list(cache_dir.iterdir()) == []


def test_tampered_cache_rejected_before_subprocess(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo, base_sha = _init_repo(tmp_path, {})
    _commit_changes(
        repo, {"apps/omlx-web/omlx_web/static/js/new.js": "console.log(1);\n"}
    )
    cache_root = tmp_path / "cache"
    cache_dir = cache_root / "omlx" / "biome" / check_js.BIOME_VERSION
    cache_dir.mkdir(parents=True)
    cached_bin = cache_dir / "biome-linux-x64"
    cached_bin.write_bytes(b"corrupted")

    monkeypatch.setenv("XDG_CACHE_HOME", str(cache_root))
    monkeypatch.setattr(check_js, "get_binary_name", lambda: "biome-linux-x64")
    monkeypatch.setitem(
        check_js.BIOME_SHA256,
        check_js.BIOME_VERSION,
        {"biome-linux-x64": hashlib.sha256(b"expected").hexdigest()},
    )
    lint_mock = MagicMock()
    monkeypatch.setattr(check_js, "run_biome_lint", lint_mock)

    rc = check_js.main(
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


def test_missing_pinned_digest_fails_loudly(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(check_js, "BIOME_VERSION", "9.9.9")
    monkeypatch.setattr(check_js, "get_binary_name", lambda: "biome-linux-x64")

    with pytest.raises(KeyError, match="9.9.9"):
        check_js.ensure_biome_binary()


def test_no_download_fails_when_cache_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo, base_sha = _init_repo(tmp_path, {})
    _commit_changes(
        repo, {"apps/omlx-web/omlx_web/static/js/new.js": "console.log(1);\n"}
    )
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "empty-cache"))
    monkeypatch.setattr(check_js, "get_binary_name", lambda: "biome-linux-x64")
    urlopen_mock = MagicMock()
    monkeypatch.setattr(check_js.urllib.request, "urlopen", urlopen_mock)

    rc = check_js.main(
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
    urlopen_mock.assert_not_called()
    assert "make lint-js" in capsys.readouterr().err


def test_url_error_cleans_up_temp_files(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cache_root = tmp_path / "cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache_root))
    monkeypatch.setattr(check_js, "get_binary_name", lambda: "biome-linux-x64")

    def _failing_open(url: str, timeout: int = 60) -> io.BytesIO:
        raise urllib.error.URLError("network unreachable")

    monkeypatch.setattr(check_js.urllib.request, "urlopen", _failing_open)

    with pytest.raises(urllib.error.URLError, match="network unreachable"):
        check_js.ensure_biome_binary()

    cache_dir = cache_root / "omlx" / "biome" / check_js.BIOME_VERSION
    assert list(cache_dir.iterdir()) == []


# --- Node syntax and end-to-end diff-scoped Biome tests ---


@_REQUIRES_NODE
def test_node_syntax_check_catches_errors_and_passes_valid_js(tmp_path: Path) -> None:
    repo, _ = _init_repo(
        tmp_path,
        {
            ".github/scripts/triage.js": "module.exports = async () => {};\n",
            "apps/omlx-web/omlx_web/static/js/feedback.js": "console.log('ok');\n",
        },
    )
    assert check_js.main(["--check", "syntax", "--repo-root", str(repo)]) == 0

    (repo / ".github/scripts/triage.js").write_text(
        "function broken( {\n", encoding="utf-8"
    )
    assert check_js.main(["--check", "syntax", "--repo-root", str(repo)]) != 0


@_REQUIRES_NODE
def test_diff_scoped_biome_allows_clean_edit_in_legacy_file_and_blocks_bad_edit(
    tmp_path: Path,
) -> None:
    _biome_binary_or_skip()
    legacy = (
        "function legacyBad() {\n"
        "    const x=1+2;\n"
        "    return undeclaredLegacyGlobal + x;\n"
        "}\n"
        "\n"
        "function okHelper(v) {\n"
        "    return v + 1;\n"
        "}\n"
        "\n"
        "console.log(legacyBad(), okHelper(1));\n"
    )
    repo, base_sha = _init_repo(
        tmp_path,
        {"apps/omlx-web/omlx_web/static/js/dashboard.js": legacy},
    )

    clean_update = legacy.replace("    return v + 1;\n", "    return v + 2;\n")
    _commit_changes(
        repo, {"apps/omlx-web/omlx_web/static/js/dashboard.js": clean_update}
    )
    assert (
        check_js.main(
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

    bad_global = clean_update.replace(
        "    return v + 2;\n", "    return v + missingGlobalVar;\n"
    )
    _commit_changes(repo, {"apps/omlx-web/omlx_web/static/js/dashboard.js": bad_global})
    assert (
        check_js.main(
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
        != 0
    )

    bad_format = clean_update.replace("    return v + 2;\n", "    return   v+2;\n")
    _commit_changes(repo, {"apps/omlx-web/omlx_web/static/js/dashboard.js": bad_format})
    assert (
        check_js.main(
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
        != 0
    )


@_REQUIRES_NODE
def test_staged_mode_checks_staged_index_only_and_normalizes_paths(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _biome_binary_or_skip()
    initial = "function helper(v) {\n    return v + 1;\n}\nconsole.log(helper(1));\n"
    repo, _ = _init_repo(
        tmp_path,
        {"apps/omlx-web/omlx_web/static/js/feedback.js": initial},
    )

    target = repo / "apps/omlx-web/omlx_web/static/js/feedback.js"
    target.write_text(
        initial.replace("    return v + 1;\n", "    return undeclaredStaged;\n"),
        encoding="utf-8",
    )
    _git(repo, "add", "apps/omlx-web/omlx_web/static/js/feedback.js")

    # Fix on disk only without re-staging; --staged must still catch the staged error.
    target.write_text(
        initial.replace("    return v + 1;\n", "    return v + 2;\n"),
        encoding="utf-8",
    )
    rc = check_js.main(["--check", "all", "--staged", "--repo-root", str(repo)])
    captured = capsys.readouterr()
    combined = captured.out + captured.err
    assert rc != 0
    assert "apps/omlx-web/omlx_web/static/js/feedback.js" in combined
    assert "gomlx-staged-" not in combined
