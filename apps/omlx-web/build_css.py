#!/usr/bin/env python3
"""Build script for Tailwind CSS compilation.

Downloads Tailwind v3 standalone CLI if needed, verifies its SHA-256 digest,
and compiles CSS. Requires no Node.js installation.

Usage:
    make web                           # From the repo root
    cd apps/omlx-web
    python build_css.py                # Build minified CSS
    python build_css.py --check        # Verify committed CSS matches compiled output
    python build_css.py --watch        # Watch mode for development
    python build_css.py --no-download  # Offline mode using cached CLI
"""

import argparse
import hashlib
import hmac
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

TAILWIND_VERSION = "v3.4.17"
TAILWIND_SHA256: dict[str, dict[str, str]] = {
    "v3.4.17": {
        "tailwindcss-macos-arm64": (
            "a1d0c7985759accca0bf12e51ac1dcbf0f6cf2fffb62e6e0f62d091c477a10a3"
        ),
        "tailwindcss-macos-x64": (
            "6cbdad74be776c087ffa5e9a057512c54898f9fe8828d3362212dfe32fc933a3"
        ),
        "tailwindcss-linux-arm64": (
            "69b1378b8133192d7d2feb12a116fa12d035594f58db3eff215879e4ad8cf39b"
        ),
        "tailwindcss-linux-x64": (
            "7d24f7fa191d2193b78cd5f5a42a6093e14409521908529f42d80b11fde1f1d4"
        ),
    }
}
WEB_DIR = Path(__file__).parent


def get_binary_name() -> str:
    """Get platform-specific Tailwind CLI binary name."""
    machine = platform.machine().lower()
    system = platform.system().lower()
    if system == "darwin":
        arch = "arm64" if machine == "arm64" else "x64"
        return f"tailwindcss-macos-{arch}"
    elif system == "linux":
        arch = "arm64" if "aarch64" in machine else "x64"
        return f"tailwindcss-linux-{arch}"
    raise RuntimeError(f"Unsupported platform: {system} {machine}")


def get_cache_dir() -> Path:
    """Get versioned user cache directory for Tailwind CLI binaries."""
    xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg_cache:
        base = Path(xdg_cache).expanduser()
    elif platform.system().lower() == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = Path.home() / ".cache"
    return base / "omlx" / "tailwindcss" / TAILWIND_VERSION


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_binary(allow_download: bool = True) -> Path:
    """Return a SHA-256 verified Tailwind standalone CLI binary from user cache."""
    binary_name = get_binary_name()
    try:
        expected_sha256 = TAILWIND_SHA256[TAILWIND_VERSION][binary_name]
    except KeyError as exc:
        raise KeyError(
            f"No pinned SHA-256 digest for Tailwind CSS {TAILWIND_VERSION} ({binary_name})"
        ) from exc

    cache_dir = get_cache_dir()
    binary_path = cache_dir / binary_name

    if binary_path.exists():
        actual_sha256 = _sha256_file(binary_path)
        if not hmac.compare_digest(actual_sha256, expected_sha256):
            raise RuntimeError(
                f"SHA-256 mismatch for cached {binary_path}: "
                f"expected {expected_sha256}, got {actual_sha256}. "
                "Remove the cached binary and run `make web` to re-download."
            )
        return binary_path

    if not allow_download:
        raise RuntimeError(
            f"Tailwind CSS {TAILWIND_VERSION} binary not found in cache ({binary_path}). "
            "Run `make web` once while online to download and verify it."
        )

    cache_dir.mkdir(parents=True, exist_ok=True)
    url = (
        f"https://github.com/tailwindlabs/tailwindcss/releases/download/"
        f"{TAILWIND_VERSION}/{binary_name}"
    )
    print(f"Downloading Tailwind CSS {TAILWIND_VERSION}...")
    print(f"  {url}")

    fd, tmp_name = tempfile.mkstemp(
        dir=cache_dir, prefix=f".{binary_name}.", suffix=".tmp"
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as dst, urllib.request.urlopen(url, timeout=60) as src:
            shutil.copyfileobj(src, dst)
        actual_sha256 = _sha256_file(tmp_path)
        if not hmac.compare_digest(actual_sha256, expected_sha256):
            raise RuntimeError(
                f"SHA-256 mismatch for {binary_name}: "
                f"expected {expected_sha256}, got {actual_sha256}"
            )
        tmp_path.chmod(0o755)
        os.replace(tmp_path, binary_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    print(f"  Saved to {binary_path}")
    return binary_path


def main(argv: list[str] | None = None) -> None:
    """Compile omlx-web Tailwind CSS using the verified standalone CLI."""
    parser = argparse.ArgumentParser(description="Build omlx-web Tailwind CSS.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--watch",
        action="store_true",
        help="Watch for file changes and rebuild continuously.",
    )
    mode.add_argument(
        "--check",
        action="store_true",
        help="Verify committed tailwind.css matches compiled output without modifying it.",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Fail instead of downloading Tailwind CLI when missing from cache.",
    )
    args = parser.parse_args(argv)

    try:
        binary = ensure_binary(allow_download=not args.no_download)
    except (RuntimeError, KeyError, urllib.error.URLError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    input_css = WEB_DIR / "src" / "input.css"
    output_css = WEB_DIR / "omlx_web" / "static" / "css" / "tailwind.css"
    config = WEB_DIR / "tailwind.config.js"

    if args.check:
        fd, tmp_name = tempfile.mkstemp(prefix="tailwind-check-", suffix=".css")
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            cmd = [
                str(binary),
                "-i",
                str(input_css),
                "-o",
                str(tmp_path),
                "-c",
                str(config),
                "--minify",
            ]
            print(f"Checking: {' '.join(cmd)}")
            result = subprocess.run(cmd, cwd=WEB_DIR)
            if result.returncode != 0:
                sys.exit(result.returncode)
            compiled = tmp_path.read_bytes()
            if not output_css.is_file():
                print(
                    f"Error: {output_css} is missing. Run `make web` to rebuild Tailwind CSS.",
                    file=sys.stderr,
                )
                sys.exit(1)
            if output_css.read_bytes() != compiled:
                print(
                    f"Error: {output_css} is out of date. Run `make web` to rebuild Tailwind CSS.",
                    file=sys.stderr,
                )
                sys.exit(1)
            print(f"Tailwind CSS is up to date: {output_css} ({len(compiled):,} bytes)")
            sys.exit(0)
        finally:
            tmp_path.unlink(missing_ok=True)

    output_css.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(binary),
        "-i",
        str(input_css),
        "-o",
        str(output_css),
        "-c",
        str(config),
        "--minify",
    ]

    if args.watch:
        cmd.append("--watch")
        print("Watching for changes... (Ctrl+C to stop)")

    print(f"Building: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=WEB_DIR)

    if result.returncode == 0 and not args.watch:
        size = output_css.stat().st_size
        print(f"Output: {output_css} ({size:,} bytes)")
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
