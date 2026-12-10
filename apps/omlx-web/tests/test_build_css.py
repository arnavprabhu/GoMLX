"""Unit tests for apps/omlx-web/build_css.py."""

import hashlib
import io
import stat
import subprocess
import urllib.error
from pathlib import Path
from unittest.mock import MagicMock

import build_css
import pytest


def _fake_urlopen(payload: bytes):
    def _open(url: str, timeout: int = 60) -> io.BytesIO:
        return io.BytesIO(payload)

    return _open


def test_get_cache_dir_respects_xdg_and_platform_defaults(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    xdg = tmp_path / "xdg-cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg))
    assert (
        build_css.get_cache_dir()
        == xdg / "omlx" / "tailwindcss" / build_css.TAILWIND_VERSION
    )

    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    monkeypatch.setattr(build_css.platform, "system", lambda: "Darwin")
    assert (
        build_css.get_cache_dir()
        == tmp_path
        / "Library"
        / "Caches"
        / "omlx"
        / "tailwindcss"
        / build_css.TAILWIND_VERSION
    )

    monkeypatch.setattr(build_css.platform, "system", lambda: "Linux")
    assert (
        build_css.get_cache_dir()
        == tmp_path / ".cache" / "omlx" / "tailwindcss" / build_css.TAILWIND_VERSION
    )


def test_ensure_binary_downloads_and_verifies_into_user_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    payload = b"#!/bin/sh\necho tailwind\n"
    digest = hashlib.sha256(payload).hexdigest()
    cache_root = tmp_path / "cache"
    fake_web_dir = tmp_path / "web"
    fake_web_dir.mkdir()

    monkeypatch.setenv("XDG_CACHE_HOME", str(cache_root))
    monkeypatch.setattr(build_css, "WEB_DIR", fake_web_dir)
    monkeypatch.setattr(build_css, "get_binary_name", lambda: "tailwindcss-linux-x64")
    monkeypatch.setitem(
        build_css.TAILWIND_SHA256,
        build_css.TAILWIND_VERSION,
        {"tailwindcss-linux-x64": digest},
    )
    monkeypatch.setattr(build_css.urllib.request, "urlopen", _fake_urlopen(payload))

    binary = build_css.ensure_binary()

    expected = (
        cache_root
        / "omlx"
        / "tailwindcss"
        / build_css.TAILWIND_VERSION
        / "tailwindcss-linux-x64"
    )
    assert binary == expected
    assert binary.read_bytes() == payload
    assert stat.S_IMODE(binary.stat().st_mode) == 0o755
    assert list(fake_web_dir.iterdir()) == []
    assert [p.name for p in expected.parent.iterdir()] == ["tailwindcss-linux-x64"]


def test_digest_mismatch_rejects_before_chmod_and_subprocess(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cache_root = tmp_path / "cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache_root))
    monkeypatch.setattr(build_css, "get_binary_name", lambda: "tailwindcss-linux-x64")
    monkeypatch.setitem(
        build_css.TAILWIND_SHA256,
        build_css.TAILWIND_VERSION,
        {"tailwindcss-linux-x64": "0" * 64},
    )
    monkeypatch.setattr(
        build_css.urllib.request, "urlopen", _fake_urlopen(b"tampered-binary")
    )

    chmod_calls: list[Path] = []
    orig_chmod = Path.chmod

    def _spy_chmod(self: Path, mode: int, *, follow_symlinks: bool = True) -> None:
        chmod_calls.append(self)
        orig_chmod(self, mode, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(Path, "chmod", _spy_chmod)
    run_mock = MagicMock()
    monkeypatch.setattr(build_css.subprocess, "run", run_mock)

    with pytest.raises(SystemExit) as exc_info:
        build_css.main([])

    assert exc_info.value.code == 1
    assert chmod_calls == []
    run_mock.assert_not_called()
    assert "SHA-256 mismatch" in capsys.readouterr().err

    cache_dir = cache_root / "omlx" / "tailwindcss" / build_css.TAILWIND_VERSION
    assert list(cache_dir.iterdir()) == []


def test_tampered_cache_rejected_before_subprocess(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cache_root = tmp_path / "cache"
    cache_dir = cache_root / "omlx" / "tailwindcss" / build_css.TAILWIND_VERSION
    cache_dir.mkdir(parents=True)
    cached_bin = cache_dir / "tailwindcss-linux-x64"
    cached_bin.write_bytes(b"corrupted")

    monkeypatch.setenv("XDG_CACHE_HOME", str(cache_root))
    monkeypatch.setattr(build_css, "get_binary_name", lambda: "tailwindcss-linux-x64")
    monkeypatch.setitem(
        build_css.TAILWIND_SHA256,
        build_css.TAILWIND_VERSION,
        {"tailwindcss-linux-x64": hashlib.sha256(b"expected").hexdigest()},
    )
    run_mock = MagicMock()
    monkeypatch.setattr(build_css.subprocess, "run", run_mock)

    with pytest.raises(SystemExit) as exc_info:
        build_css.main(["--no-download"])

    assert exc_info.value.code == 1
    run_mock.assert_not_called()
    assert "SHA-256 mismatch" in capsys.readouterr().err


def test_missing_pinned_digest_for_version_fails_loudly(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(build_css, "TAILWIND_VERSION", "v9.9.9")
    monkeypatch.setattr(build_css, "get_binary_name", lambda: "tailwindcss-linux-x64")

    with pytest.raises(KeyError, match="v9.9.9"):
        build_css.ensure_binary()


def test_no_download_succeeds_with_verified_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    payload = b"verified-tailwind-binary"
    digest = hashlib.sha256(payload).hexdigest()
    cache_root = tmp_path / "cache"
    cache_dir = cache_root / "omlx" / "tailwindcss" / build_css.TAILWIND_VERSION
    cache_dir.mkdir(parents=True)
    cached_bin = cache_dir / "tailwindcss-linux-x64"
    cached_bin.write_bytes(payload)
    cached_bin.chmod(0o755)

    fake_web_dir = tmp_path / "web"
    output_css = fake_web_dir / "omlx_web" / "static" / "css" / "tailwind.css"

    def _fake_run(cmd: list[str], cwd: Path) -> subprocess.CompletedProcess[bytes]:
        output_css.write_text("/* css */")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setenv("XDG_CACHE_HOME", str(cache_root))
    monkeypatch.setattr(build_css, "WEB_DIR", fake_web_dir)
    monkeypatch.setattr(build_css, "get_binary_name", lambda: "tailwindcss-linux-x64")
    monkeypatch.setitem(
        build_css.TAILWIND_SHA256,
        build_css.TAILWIND_VERSION,
        {"tailwindcss-linux-x64": digest},
    )
    urlopen_mock = MagicMock()
    monkeypatch.setattr(build_css.urllib.request, "urlopen", urlopen_mock)
    run_mock = MagicMock(side_effect=_fake_run)
    monkeypatch.setattr(build_css.subprocess, "run", run_mock)

    with pytest.raises(SystemExit) as exc_info:
        build_css.main(["--no-download"])

    assert exc_info.value.code == 0
    urlopen_mock.assert_not_called()
    run_mock.assert_called_once()
    assert run_mock.call_args.args[0][0] == str(cached_bin)


def test_no_download_fails_when_cache_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "empty-cache"))
    monkeypatch.setattr(build_css, "get_binary_name", lambda: "tailwindcss-linux-x64")
    urlopen_mock = MagicMock()
    monkeypatch.setattr(build_css.urllib.request, "urlopen", urlopen_mock)
    run_mock = MagicMock()
    monkeypatch.setattr(build_css.subprocess, "run", run_mock)

    with pytest.raises(SystemExit) as exc_info:
        build_css.main(["--no-download"])

    assert exc_info.value.code == 1
    urlopen_mock.assert_not_called()
    run_mock.assert_not_called()
    assert "make web" in capsys.readouterr().err


def test_url_error_cleans_up_temp_files_and_exits_cleanly(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cache_root = tmp_path / "cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache_root))
    monkeypatch.setattr(build_css, "get_binary_name", lambda: "tailwindcss-linux-x64")

    def _failing_open(url: str, timeout: int = 60) -> io.BytesIO:
        raise urllib.error.URLError("network unreachable")

    monkeypatch.setattr(build_css.urllib.request, "urlopen", _failing_open)
    run_mock = MagicMock()
    monkeypatch.setattr(build_css.subprocess, "run", run_mock)

    with pytest.raises(SystemExit) as exc_info:
        build_css.main([])

    assert exc_info.value.code == 1
    run_mock.assert_not_called()
    assert "network unreachable" in capsys.readouterr().err
    cache_dir = cache_root / "omlx" / "tailwindcss" / build_css.TAILWIND_VERSION
    assert list(cache_dir.iterdir()) == []
