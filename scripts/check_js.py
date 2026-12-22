# SPDX-License-Identifier: Apache-2.0
"""Node syntax checker and diff-scoped Biome lint/format runner."""

from __future__ import annotations

import argparse
import difflib
import fnmatch
import hashlib
import hmac
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from scripts import check_static
else:
    try:
        from scripts import check_static
    except ModuleNotFoundError:
        import check_static

BIOME_VERSION = "2.6.11"
BIOME_SHA256: dict[str, dict[str, str]] = {
    "2.6.11": {
        "biome-darwin-arm64": (
            "d8242c51befc5685867cf6d103455e67a54a3de203f2287887806a95352f3f2b"
        ),
        "biome-darwin-x64": (
            "5f0719892639cbc60736db80f904a17dfbe678ac8828400c2aa6f568cae2f8ed"
        ),
        "biome-linux-arm64": (
            "d79702c12ec362865d8865a0ab4932797bb337bf3ab71377180bd7a174a0057e"
        ),
        "biome-linux-x64": (
            "c94c3ec02725db5bbeef2904990238f0321e8ba7c6a9f98b94f294719b0d3173"
        ),
    }
}

JS_ROOTS: tuple[str, ...] = ("apps/omlx-web", ".github/scripts")
JS_EXTENSIONS: tuple[str, ...] = (".js", ".cjs")
VENDORED_JS_DIR = "apps/omlx-web/omlx_web/static/js"
VENDORED_JS_PATTERNS: tuple[str, ...] = ("*.min.js", "*.umd.js", "gridstack-all.js")
ORIG_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+\d+(?:,\d+)? @@")


def is_vendored_js(rel_path: str) -> bool:
    """Return True when rel_path points to a vendored third-party JS library."""
    posix = PurePosixPath(rel_path.replace("\\", "/"))
    if posix.parent.as_posix() != VENDORED_JS_DIR:
        return False
    return any(fnmatch.fnmatch(posix.name, pat) for pat in VENDORED_JS_PATTERNS)


def is_first_party_js(rel_path: str) -> bool:
    """Return True when rel_path is a first-party JS/CJS file under JS_ROOTS."""
    normalized = PurePosixPath(rel_path.replace("\\", "/")).as_posix()
    if not normalized.endswith(JS_EXTENSIONS):
        return False
    if not any(normalized.startswith(f"{root}/") for root in JS_ROOTS):
        return False
    return not is_vendored_js(normalized)


def discover_js_files(repo_root: Path) -> list[str]:
    """Discover all first-party .js and .cjs files under JS_ROOTS."""
    discovered: list[str] = []
    root_resolved = repo_root.resolve()
    for rel_root in JS_ROOTS:
        base_dir = root_resolved / rel_root
        if not base_dir.is_dir():
            continue
        for candidate in base_dir.rglob("*"):
            if not candidate.is_file():
                continue
            rel = candidate.resolve().relative_to(root_resolved).as_posix()
            if is_first_party_js(rel):
                discovered.append(rel)
    discovered.sort()
    return discovered


def get_binary_name() -> str:
    """Return the platform-specific standalone Biome CLI asset name."""
    machine = platform.machine().lower()
    system = platform.system().lower()
    if system == "darwin":
        arch = "arm64" if machine == "arm64" else "x64"
        return f"biome-darwin-{arch}"
    if system == "linux":
        arch = "arm64" if "aarch64" in machine else "x64"
        return f"biome-linux-{arch}"
    raise RuntimeError(f"Unsupported platform: {system} {machine}")


def get_cache_dir() -> Path:
    """Return the versioned user cache directory for standalone Biome binaries."""
    xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg_cache:
        base = Path(xdg_cache).expanduser()
    elif platform.system().lower() == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = Path.home() / ".cache"
    return base / "omlx" / "biome" / BIOME_VERSION


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_biome_binary(allow_download: bool = True) -> Path:
    """Return a SHA-256 verified standalone Biome CLI binary from user cache."""
    binary_name = get_binary_name()
    try:
        expected_sha256 = BIOME_SHA256[BIOME_VERSION][binary_name]
    except KeyError as exc:
        raise KeyError(
            f"No pinned SHA-256 digest for Biome {BIOME_VERSION} ({binary_name})"
        ) from exc

    cache_dir = get_cache_dir()
    binary_path = cache_dir / binary_name

    if binary_path.exists():
        actual_sha256 = _sha256_file(binary_path)
        if not hmac.compare_digest(actual_sha256, expected_sha256):
            raise RuntimeError(
                f"SHA-256 mismatch for cached {binary_path}: "
                f"expected {expected_sha256}, got {actual_sha256}. "
                "Remove the cached binary and re-run `make lint-js` to re-download."
            )
        return binary_path

    if not allow_download:
        raise RuntimeError(
            f"Biome {BIOME_VERSION} binary not found in cache ({binary_path}). "
            "Run `make lint-js` once while online to download and verify it."
        )

    cache_dir.mkdir(parents=True, exist_ok=True)
    url = (
        "https://github.com/biomejs/biome/releases/download/"
        f"%40biomejs/biome%40{BIOME_VERSION}/{binary_name}"
    )
    print(f"Downloading Biome {BIOME_VERSION}...")
    print(f"  {url}")

    fd, tmp_name = tempfile.mkstemp(
        dir=cache_dir, prefix=f".{binary_name}.", suffix=".tmp"
    )
    tmp_path = Path(tmp_name)
    try:
        with (
            os.fdopen(fd, "wb") as dst,
            urllib.request.urlopen(url, timeout=60) as src,
        ):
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


def _filter_js_path(
    repo_root: Path,
    rel_path: str,
    *,
    require_on_disk: bool = True,
) -> str | None:
    normalized = PurePosixPath(rel_path.replace("\\", "/")).as_posix()
    if not is_first_party_js(normalized):
        return None
    if require_on_disk and not (repo_root / normalized).is_file():
        return None
    return normalized


def collect_js_diff_scope(
    repo_root: Path,
    base: str | None,
    head: str | None,
    *,
    staged: bool = False,
) -> check_static.DiffScope:
    """Compute newly added first-party JS files and modified line ranges."""
    scope = check_static.DiffScope()
    if staged:
        diff_args = ["--cached"]
        include_untracked = False
    elif base is not None:
        effective_head = head or "HEAD"
        resolved_base = check_static._resolve_explicit_base(
            base, effective_head, repo_root
        )
        if resolved_base is None:
            tree = check_static._run_git(
                [
                    "diff-tree",
                    "--no-commit-id",
                    "--name-only",
                    "-r",
                    "--root",
                    effective_head,
                ],
                repo_root,
            )
            if tree.returncode != 0:
                raise RuntimeError(tree.stderr.strip() or "git diff-tree failed")
            for raw_path in tree.stdout.splitlines():
                kept = _filter_js_path(repo_root, raw_path)
                if kept is not None:
                    scope.full_files.append(kept)
            scope.full_files.sort()
            return scope
        diff_args = [f"{resolved_base}...{effective_head}"]
        include_untracked = False
    else:
        resolved_base = check_static._resolve_local_base(repo_root)
        diff_args = [resolved_base]
        include_untracked = True

    status_proc = check_static._run_git(
        ["diff", "--name-status", "--diff-filter=ACMR", *diff_args],
        repo_root,
    )
    if status_proc.returncode != 0:
        raise RuntimeError(
            status_proc.stderr.strip() or "git diff --name-status failed"
        )

    full_set: set[str] = set()
    modified_candidates: list[str] = []
    for line in status_proc.stdout.splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        status = parts[0]
        rel_path = _filter_js_path(repo_root, parts[-1], require_on_disk=not staged)
        if rel_path is None:
            continue
        if status.startswith("A"):
            full_set.add(rel_path)
        else:
            modified_candidates.append(rel_path)

    if include_untracked:
        untracked = check_static._run_git(
            ["ls-files", "--others", "--exclude-standard", "--", "*.js", "*.cjs"],
            repo_root,
        )
        if untracked.returncode != 0:
            raise RuntimeError(untracked.stderr.strip() or "git ls-files failed")
        for raw_path in untracked.stdout.splitlines():
            kept = _filter_js_path(repo_root, raw_path)
            if kept is not None:
                full_set.add(kept)

    if modified_candidates:
        diff_proc = check_static._run_git(
            [
                "diff",
                "--unified=0",
                "--diff-filter=CMR",
                *diff_args,
                "--",
                *modified_candidates,
            ],
            repo_root,
        )
        if diff_proc.returncode != 0:
            raise RuntimeError(
                diff_proc.stderr.strip() or "git diff --unified=0 failed"
            )
        parsed = check_static.parse_changed_line_ranges(diff_proc.stdout)
        for path in modified_candidates:
            file_ranges = parsed.get(path)
            if file_ranges and path not in full_set:
                scope.modified_ranges[path] = file_ranges

    scope.full_files = sorted(full_set)
    return scope


def collect_js_target_scope(
    repo_root: Path, paths: list[str]
) -> check_static.DiffScope:
    """Collect explicit target JS/CJS files or directories for full checking."""
    full_set: set[str] = set()
    root_resolved = repo_root.resolve()
    for raw in paths:
        candidate = Path(raw)
        if not candidate.is_absolute():
            candidate = repo_root / candidate
        resolved = candidate.resolve()
        if resolved.is_dir():
            for file_path in resolved.rglob("*"):
                if not file_path.is_file():
                    continue
                rel = file_path.resolve().relative_to(root_resolved).as_posix()
                if is_first_party_js(rel):
                    full_set.add(rel)
        elif resolved.is_file():
            rel = resolved.relative_to(root_resolved).as_posix()
            if is_first_party_js(rel):
                full_set.add(rel)
        else:
            raise FileNotFoundError(f"Path not found: {raw}")
    return check_static.DiffScope(full_files=sorted(full_set))


@contextmanager
def _materialize_staged_js_files(repo_root: Path, files: list[str]) -> Iterator[Path]:
    with check_static._materialize_staged_files(repo_root, files) as staged_root:
        biome_cfg = repo_root / "biome.json"
        if biome_cfg.is_file():
            shutil.copy2(biome_cfg, staged_root / "biome.json")
        yield staged_root


def run_node_check(
    repo_root: Path,
    files: list[str],
    *,
    staged_root: Path | None = None,
) -> int:
    """Run `node --check` on each file and fail strictly on any syntax error."""
    if not files:
        return 0
    if shutil.which("node") is None:
        sys.stderr.write("Error: `node` executable not found on PATH.\n")
        return 1

    check_root = staged_root if staged_root is not None else repo_root
    exit_code = 0
    for rel_path in files:
        proc = subprocess.run(
            ["node", "--check", rel_path],
            cwd=check_root,
            text=True,
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            exit_code = proc.returncode
            if proc.stdout:
                sys.stdout.write(
                    check_static._normalize_staged_text(proc.stdout, staged_root)
                )
            if proc.stderr:
                sys.stderr.write(
                    check_static._normalize_staged_text(proc.stderr, staged_root)
                )
    return exit_code


def _biome_config_args(check_root: Path) -> list[str]:
    cfg = check_root / "biome.json"
    if cfg.is_file():
        return ["--config-path", str(cfg)]
    return []


def run_biome_lint(
    repo_root: Path,
    scope: check_static.DiffScope,
    biome_binary: Path,
    *,
    staged_root: Path | None = None,
) -> int:
    """Run Biome lint and fail on diagnostics in full files or modified lines."""
    files = scope.all_files
    if not files:
        return 0
    check_root = staged_root if staged_root is not None else repo_root
    config_args = _biome_config_args(check_root)
    proc = subprocess.run(
        [
            str(biome_binary),
            "lint",
            *config_args,
            "--max-diagnostics=none",
            "--reporter=rdjson",
            "--",
            *files,
        ],
        cwd=check_root,
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.stderr:
        sys.stderr.write(check_static._normalize_staged_text(proc.stderr, staged_root))
    if proc.returncode not in (0, 1):
        if proc.stdout:
            sys.stderr.write(
                check_static._normalize_staged_text(proc.stdout, staged_root)
            )
        return proc.returncode or 1

    try:
        payload = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError:
        if proc.stdout:
            sys.stderr.write(
                check_static._normalize_staged_text(proc.stdout, staged_root)
            )
        return proc.returncode or 1

    diagnostics = payload.get("diagnostics")
    if not isinstance(diagnostics, list):
        sys.stderr.write("Unexpected Biome rdjson output\n")
        return 1

    full_set = set(scope.full_files)
    violations: list[str] = []
    for item in diagnostics:
        if not isinstance(item, dict):
            continue
        location = item.get("location")
        if not isinstance(location, dict):
            continue
        raw_path = location.get("path")
        loc_range = location.get("range")
        if not isinstance(raw_path, str) or not isinstance(loc_range, dict):
            continue
        rel_path = check_static._normalize_repo_path(check_root, raw_path)
        start = loc_range.get("start")
        if not isinstance(start, dict):
            continue
        start_line = start.get("line")
        start_col = start.get("column", 1)
        if not isinstance(start_line, int):
            continue
        in_scope = rel_path in full_set or check_static._line_in_ranges(
            start_line, scope.modified_ranges.get(rel_path, [])
        )
        if in_scope:
            code_obj = item.get("code")
            code = (
                code_obj.get("value")
                if isinstance(code_obj, dict) and isinstance(code_obj.get("value"), str)
                else "biome"
            )
            message = item.get("message") or ""
            violations.append(f"{rel_path}:{start_line}:{start_col}: {code} {message}")

    for line in violations:
        print(line)
    return 1 if violations else 0


def format_diff_overlaps_ranges(
    rel_path: str,
    original: str,
    formatted: str,
    ranges: list[tuple[int, int]],
) -> list[str]:
    """Return diff lines for formatting hunks that overlap modified line ranges."""
    if original == formatted or not ranges:
        return []

    orig_line_count = len(original.splitlines())
    with tempfile.TemporaryDirectory(prefix="gomlx-js-fmt-") as tmp_dir:
        tmp_root = Path(tmp_dir)
        orig_file = tmp_root / "orig.js"
        fmt_file = tmp_root / "fmt.js"
        orig_file.write_text(original, encoding="utf-8")
        fmt_file.write_text(formatted, encoding="utf-8")
        proc = subprocess.run(
            [
                "git",
                "diff",
                "--no-index",
                "--unified=0",
                "--",
                str(orig_file),
                str(fmt_file),
            ],
            text=True,
            capture_output=True,
            check=False,
        )
        if proc.returncode not in (0, 1):
            raise RuntimeError(proc.stderr.strip() or "git diff --no-index failed")
        diff_text = proc.stdout

    diff_lines: list[str] = []
    include_hunk = False
    for line in diff_text.splitlines(keepends=True):
        match = ORIG_HUNK_RE.match(line)
        if match:
            orig_start = int(match.group(1))
            orig_count = 1 if match.group(2) is None else int(match.group(2))
            if orig_count == 0:
                hunk_start = max(1, orig_start)
                hunk_end = max(1, min(orig_line_count, orig_start + 1))
            else:
                hunk_start = orig_start
                hunk_end = orig_start + orig_count - 1
            include_hunk = check_static._overlaps_any(hunk_start, hunk_end, ranges)
            if include_hunk:
                diff_lines.append(line)
            continue
        if include_hunk and line.startswith(("+", "-", " ", "\\")):
            diff_lines.append(line)

    if not diff_lines:
        return []
    return [f"--- a/{rel_path}\n", f"+++ b/{rel_path}\n", *diff_lines]


def run_biome_format(
    repo_root: Path,
    scope: check_static.DiffScope,
    biome_binary: Path,
    *,
    staged_root: Path | None = None,
) -> int:
    """Run Biome format check on full files and modified line ranges."""
    files = scope.all_files
    if not files:
        return 0
    check_root = staged_root if staged_root is not None else repo_root
    config_args = _biome_config_args(check_root)
    full_set = set(scope.full_files)
    failed = False

    for rel_path in files:
        content = (check_root / rel_path).read_text(encoding="utf-8")
        proc = subprocess.run(
            [
                str(biome_binary),
                "format",
                *config_args,
                f"--stdin-file-path={rel_path}",
            ],
            cwd=check_root,
            input=content,
            text=True,
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            failed = True
            if proc.stderr:
                sys.stderr.write(
                    check_static._normalize_staged_text(proc.stderr, staged_root)
                )
            continue

        formatted = proc.stdout
        if rel_path in full_set:
            if formatted != content:
                failed = True
                diff = difflib.unified_diff(
                    content.splitlines(keepends=True),
                    formatted.splitlines(keepends=True),
                    fromfile=f"a/{rel_path}",
                    tofile=f"b/{rel_path}",
                )
                sys.stdout.writelines(diff)
        else:
            ranges = scope.modified_ranges.get(rel_path, [])
            diff_lines = format_diff_overlaps_ranges(
                rel_path, content, formatted, ranges
            )
            if diff_lines:
                failed = True
                sys.stdout.writelines(diff_lines)

    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for Node syntax checks and diff-scoped Biome checks."""
    parser = argparse.ArgumentParser(
        description="Run Node syntax checks and diff-scoped Biome lint/format checks."
    )
    parser.add_argument(
        "--check",
        choices=("all", "syntax", "lint", "format"),
        default="all",
        help="JavaScript check to run (default: all).",
    )
    parser.add_argument(
        "--base",
        default=None,
        help="Git base commit/ref for diff-scoped Biome checks.",
    )
    parser.add_argument(
        "--head",
        default=None,
        help="Git head commit/ref for diff-scoped Biome checks (used with --base).",
    )
    parser.add_argument(
        "--staged",
        action="store_true",
        help="Check staged changes in the git index (git diff --cached).",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Fail instead of downloading the Biome CLI when missing from cache.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path.cwd(),
        help="Repository root directory (default: current working directory).",
    )
    parser.add_argument(
        "paths",
        nargs="*",
        help="Optional file or directory paths to check in full instead of git diff.",
    )
    args = parser.parse_args(argv)

    if args.staged and (args.base is not None or args.head is not None or args.paths):
        parser.error("--staged cannot be combined with --base, --head, or paths")

    repo_root = args.repo_root.resolve()
    if args.paths:
        scope = collect_js_target_scope(repo_root, args.paths)
        syntax_files = scope.all_files
    elif args.staged:
        scope = collect_js_diff_scope(repo_root, None, None, staged=True)
        syntax_files = scope.all_files
    else:
        scope = collect_js_diff_scope(repo_root, args.base, args.head, staged=False)
        syntax_files = discover_js_files(repo_root)

    checks = ("syntax", "lint", "format") if args.check == "all" else (args.check,)
    needs_biome = any(c in ("lint", "format") for c in checks) and bool(scope.all_files)

    biome_binary: Path | None = None
    if needs_biome:
        try:
            biome_binary = ensure_biome_binary(allow_download=not args.no_download)
        except (RuntimeError, KeyError, urllib.error.URLError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

    exit_code = 0
    staging_ctx = (
        _materialize_staged_js_files(repo_root, scope.all_files)
        if args.staged and scope.all_files
        else nullcontext(None)
    )
    with staging_ctx as staged_root:
        for check in checks:
            if check == "syntax":
                rc = run_node_check(repo_root, syntax_files, staged_root=staged_root)
            elif check == "lint":
                if biome_binary is None:
                    rc = 0
                else:
                    rc = run_biome_lint(
                        repo_root, scope, biome_binary, staged_root=staged_root
                    )
            else:
                if biome_binary is None:
                    rc = 0
                else:
                    rc = run_biome_format(
                        repo_root, scope, biome_binary, staged_root=staged_root
                    )
            if rc != 0:
                exit_code = rc
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
