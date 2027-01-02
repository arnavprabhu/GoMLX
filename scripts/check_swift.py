# SPDX-License-Identifier: Apache-2.0
"""Diff-scoped and targeted SwiftLint and swift-format runner."""

from __future__ import annotations

import argparse
import difflib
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
import zipfile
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

SWIFTLINT_VERSION = "0.65.1"
SWIFTLINT_ASSETS: dict[str, dict[str, dict[str, str]]] = {
    "0.65.1": {
        "portable_swiftlint.zip": {
            "zip_sha256": (
                "c1e429b0599cf1b516f369a2d9ec04eaf0e436f3c12b637df8851fa52ff694d0"
            ),
            "bin_sha256": (
                "52112ece2dfa99c2442a1367f9a365d43784714cf224c3675bf8bc2f18ebd7c8"
            ),
            "member": "swiftlint",
        },
        "swiftlint_linux_amd64.zip": {
            "zip_sha256": (
                "caeed6f4a679c35539ffaf124f6c4ab4a8416917f7d8796279dc52b74026059d"
            ),
            "bin_sha256": (
                "ad74a829e43f6842e20556c9dab0b536bf53a524c4412f826cd42785c30a2b29"
            ),
            "member": "swiftlint-static",
        },
        "swiftlint_linux_arm64.zip": {
            "zip_sha256": (
                "9ffa52f478e6d8eb485d37d14715ffac90abc81c58f3370d598bf75be05605f8"
            ),
            "bin_sha256": (
                "ecd5fceee78248088c596242c1f585944ba9ca9de2b92d246fd6e43a54b1fea4"
            ),
            "member": "swiftlint-static",
        },
    }
}

SWIFT_ROOT = "apps/omlx-mac"
EXCLUDED_SWIFT_PREFIXES: tuple[str, ...] = (
    "apps/omlx-mac/build/",
    "apps/omlx-mac/.build/",
    "apps/omlx-mac/oMLX.xcodeproj/",
)
ORIG_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+\d+(?:,\d+)? @@")


def is_first_party_swift(rel_path: str) -> bool:
    """Return True when rel_path is a first-party Swift file under apps/omlx-mac/."""
    normalized = PurePosixPath(rel_path.replace("\\", "/")).as_posix()
    if not normalized.endswith(".swift"):
        return False
    if not normalized.startswith(f"{SWIFT_ROOT}/"):
        return False
    return not any(normalized.startswith(prefix) for prefix in EXCLUDED_SWIFT_PREFIXES)


def get_swiftlint_asset_name() -> str:
    """Return the platform-specific SwiftLint release archive asset name."""
    machine = platform.machine().lower()
    system = platform.system().lower()
    if system == "darwin":
        return "portable_swiftlint.zip"
    if system == "linux":
        if "aarch64" in machine or machine == "arm64":
            return "swiftlint_linux_arm64.zip"
        return "swiftlint_linux_amd64.zip"
    raise RuntimeError(f"Unsupported platform for SwiftLint: {system} {machine}")


def get_cache_dir() -> Path:
    """Return the versioned user cache directory for standalone SwiftLint binaries."""
    xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg_cache:
        base = Path(xdg_cache).expanduser()
    elif platform.system().lower() == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = Path.home() / ".cache"
    return base / "omlx" / "swiftlint" / SWIFTLINT_VERSION


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_swiftlint_binary(allow_download: bool = True) -> Path:
    """Return a SHA-256 verified SwiftLint CLI binary from user cache."""
    asset_name = get_swiftlint_asset_name()
    try:
        asset_meta = SWIFTLINT_ASSETS[SWIFTLINT_VERSION][asset_name]
    except KeyError as exc:
        raise KeyError(
            f"No pinned SHA-256 digest for SwiftLint {SWIFTLINT_VERSION} ({asset_name})"
        ) from exc

    expected_zip_sha256 = asset_meta["zip_sha256"]
    expected_bin_sha256 = asset_meta["bin_sha256"]
    member_name = asset_meta["member"]

    cache_dir = get_cache_dir()
    binary_path = cache_dir / "swiftlint"

    if binary_path.exists():
        actual_sha256 = _sha256_file(binary_path)
        if not hmac.compare_digest(actual_sha256, expected_bin_sha256):
            raise RuntimeError(
                f"SHA-256 mismatch for cached {binary_path}: "
                f"expected {expected_bin_sha256}, got {actual_sha256}. "
                "Remove the cached binary and re-run `make lint-swift` to re-download."
            )
        return binary_path

    if not allow_download:
        raise RuntimeError(
            f"SwiftLint {SWIFTLINT_VERSION} binary not found in cache ({binary_path}). "
            "Run `make lint-swift` once while online to download and verify it."
        )

    cache_dir.mkdir(parents=True, exist_ok=True)
    url = (
        "https://github.com/realm/SwiftLint/releases/download/"
        f"{SWIFTLINT_VERSION}/{asset_name}"
    )
    print(f"Downloading SwiftLint {SWIFTLINT_VERSION}...")
    print(f"  {url}")

    zip_fd, zip_tmp_name = tempfile.mkstemp(
        dir=cache_dir, prefix=f".{asset_name}.", suffix=".tmp"
    )
    zip_tmp_path = Path(zip_tmp_name)
    bin_tmp_path: Path | None = None
    try:
        with (
            os.fdopen(zip_fd, "wb") as dst,
            urllib.request.urlopen(url, timeout=60) as src,
        ):
            shutil.copyfileobj(src, dst)

        actual_zip_sha256 = _sha256_file(zip_tmp_path)
        if not hmac.compare_digest(actual_zip_sha256, expected_zip_sha256):
            raise RuntimeError(
                f"SHA-256 mismatch for {asset_name}: "
                f"expected {expected_zip_sha256}, got {actual_zip_sha256}"
            )

        bin_fd, bin_tmp_name = tempfile.mkstemp(
            dir=cache_dir, prefix=".swiftlint.", suffix=".tmp"
        )
        bin_tmp_path = Path(bin_tmp_name)
        with zipfile.ZipFile(zip_tmp_path) as archive:
            if member_name not in archive.namelist():
                raise RuntimeError(
                    f"Archive {asset_name} missing expected binary {member_name!r}"
                )
            with (
                archive.open(member_name) as member_src,
                os.fdopen(bin_fd, "wb") as member_dst,
            ):
                shutil.copyfileobj(member_src, member_dst)

        actual_bin_sha256 = _sha256_file(bin_tmp_path)
        if not hmac.compare_digest(actual_bin_sha256, expected_bin_sha256):
            raise RuntimeError(
                f"SHA-256 mismatch for extracted {member_name}: "
                f"expected {expected_bin_sha256}, got {actual_bin_sha256}"
            )

        bin_tmp_path.chmod(0o755)
        os.replace(bin_tmp_path, binary_path)
    except BaseException:
        if bin_tmp_path is not None:
            bin_tmp_path.unlink(missing_ok=True)
        raise
    finally:
        zip_tmp_path.unlink(missing_ok=True)

    print(f"  Saved to {binary_path}")
    return binary_path


def _filter_swift_path(
    repo_root: Path,
    rel_path: str,
    *,
    require_on_disk: bool = True,
) -> str | None:
    normalized = PurePosixPath(rel_path.replace("\\", "/")).as_posix()
    if not is_first_party_swift(normalized):
        return None
    if require_on_disk and not (repo_root / normalized).is_file():
        return None
    return normalized


def _collect_root_tree_swift_files(
    repo_root: Path, effective_head: str
) -> check_static.DiffScope:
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
    kept = [
        path
        for raw in tree.stdout.splitlines()
        if (path := _filter_swift_path(repo_root, raw)) is not None
    ]
    return check_static.DiffScope(full_files=sorted(set(kept)))


def collect_swift_diff_scope(
    repo_root: Path,
    base: str | None,
    head: str | None,
    *,
    staged: bool = False,
) -> check_static.DiffScope:
    """Compute newly added Swift files and modified line ranges from git diff."""
    if staged:
        diff_args = ["--cached"]
        include_untracked = False
    elif base is not None:
        effective_head = head or "HEAD"
        resolved_base = check_static._resolve_explicit_base(
            base, effective_head, repo_root
        )
        if resolved_base is None:
            return _collect_root_tree_swift_files(repo_root, effective_head)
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
        rel_path = _filter_swift_path(repo_root, parts[-1], require_on_disk=not staged)
        if rel_path is None:
            continue
        if parts[0].startswith("A"):
            full_set.add(rel_path)
        else:
            modified_candidates.append(rel_path)

    if include_untracked:
        untracked = check_static._run_git(
            ["ls-files", "--others", "--exclude-standard", "--", "*.swift"],
            repo_root,
        )
        if untracked.returncode != 0:
            raise RuntimeError(untracked.stderr.strip() or "git ls-files failed")
        for raw_path in untracked.stdout.splitlines():
            kept = _filter_swift_path(repo_root, raw_path)
            if kept is not None:
                full_set.add(kept)

    modified_ranges: dict[str, list[tuple[int, int]]] = {}
    if modified_candidates:
        diff_proc = check_static._run_git(
            [
                "diff",
                "--unified=0",
                "--no-color",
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
                modified_ranges[path] = file_ranges

    return check_static.DiffScope(
        full_files=sorted(full_set),
        modified_ranges=modified_ranges,
    )


def collect_swift_target_scope(
    repo_root: Path, paths: list[str]
) -> check_static.DiffScope:
    """Collect explicit target Swift files or directories for full checking."""
    full_set: set[str] = set()
    root_resolved = repo_root.resolve()
    for raw in paths:
        candidate = Path(raw)
        if not candidate.is_absolute():
            candidate = repo_root / candidate
        resolved = candidate.resolve()
        if resolved.is_dir():
            for swift_file in resolved.rglob("*.swift"):
                if not swift_file.is_file():
                    continue
                rel = swift_file.resolve().relative_to(root_resolved).as_posix()
                if is_first_party_swift(rel):
                    full_set.add(rel)
        elif resolved.is_file():
            rel = resolved.relative_to(root_resolved).as_posix()
            if is_first_party_swift(rel):
                full_set.add(rel)
        else:
            raise FileNotFoundError(f"Path not found: {raw}")
    return check_static.DiffScope(full_files=sorted(full_set))


@contextmanager
def _materialize_staged_swift_files(
    repo_root: Path, files: list[str]
) -> Iterator[Path]:
    with check_static._materialize_staged_files(repo_root, files) as staged_root:
        for cfg_name in (".swiftlint.yml", ".swift-format"):
            cfg_path = repo_root / cfg_name
            if cfg_path.is_file():
                shutil.copy2(cfg_path, staged_root / cfg_name)
        yield staged_root


def _swiftlint_config_args(check_root: Path) -> list[str]:
    cfg = check_root / ".swiftlint.yml"
    if cfg.is_file():
        return ["--config", str(cfg)]
    return []


def _swift_format_config_args(check_root: Path) -> list[str]:
    cfg = check_root / ".swift-format"
    if cfg.is_file():
        return ["--configuration", str(cfg)]
    return []


def run_swiftlint(
    repo_root: Path,
    scope: check_static.DiffScope,
    swiftlint_binary: Path,
    *,
    staged_root: Path | None = None,
) -> int:
    """Run SwiftLint and fail on diagnostics in full files or modified lines."""
    files = scope.all_files
    if not files:
        return 0
    check_root = staged_root if staged_root is not None else repo_root
    config_args = _swiftlint_config_args(check_root)
    proc = subprocess.run(
        [
            str(swiftlint_binary),
            "lint",
            *config_args,
            "--no-cache",
            "--reporter",
            "json",
            "--quiet",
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
    if proc.returncode not in (0, 2):
        if proc.stdout:
            sys.stderr.write(
                check_static._normalize_staged_text(proc.stdout, staged_root)
            )
        return proc.returncode or 1

    try:
        raw_items = json.loads(proc.stdout or "[]")
    except json.JSONDecodeError:
        if proc.stdout:
            sys.stderr.write(
                check_static._normalize_staged_text(proc.stdout, staged_root)
            )
        return proc.returncode or 1

    if not isinstance(raw_items, list):
        sys.stderr.write("Unexpected SwiftLint JSON output\n")
        return 1

    full_set = set(scope.full_files)
    violations: list[str] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        raw_file = item.get("file")
        line_num = item.get("line")
        if not isinstance(raw_file, str) or not isinstance(line_num, int):
            continue
        rel_path = check_static._normalize_repo_path(check_root, raw_file)
        in_scope = rel_path in full_set or check_static._line_in_ranges(
            line_num, scope.modified_ranges.get(rel_path, [])
        )
        if not in_scope:
            continue
        raw_col = item.get("character")
        col = raw_col if isinstance(raw_col, int) else 1
        rule_id = item.get("rule_id") or "swiftlint"
        severity = item.get("severity") or "Warning"
        reason = item.get("reason") or ""
        violations.append(
            f"{rel_path}:{line_num}:{col}: [{severity}] {rule_id}: {reason}"
        )

    for line in violations:
        print(line)
    return 1 if violations else 0


def format_diff_overlaps_ranges(
    rel_path: str,
    original: str,
    formatted: str,
    ranges: list[tuple[int, int]],
) -> list[str]:
    """Return diff lines for Swift formatting hunks overlapping modified ranges."""
    if original == formatted or not ranges:
        return []

    orig_line_count = len(original.splitlines())
    with tempfile.TemporaryDirectory(prefix="gomlx-swift-fmt-") as tmp_dir:
        tmp_root = Path(tmp_dir)
        orig_swift = tmp_root / "orig.swift"
        fmt_swift = tmp_root / "fmt.swift"
        orig_swift.write_text(original, encoding="utf-8")
        fmt_swift.write_text(formatted, encoding="utf-8")
        proc = subprocess.run(
            [
                "git",
                "diff",
                "--no-index",
                "--unified=0",
                "--",
                str(orig_swift),
                str(fmt_swift),
            ],
            text=True,
            capture_output=True,
            check=False,
        )
        if proc.returncode not in (0, 1):
            raise RuntimeError(proc.stderr.strip() or "git diff --no-index failed")
        diff_text = proc.stdout

    hunk_lines: list[str] = []
    keep_hunk = False
    for line in diff_text.splitlines(keepends=True):
        match = ORIG_HUNK_RE.match(line)
        if match:
            start = int(match.group(1))
            count = 1 if match.group(2) is None else int(match.group(2))
            if count == 0:
                span_start = max(1, start)
                span_end = max(1, min(orig_line_count, start + 1))
            else:
                span_start = start
                span_end = start + count - 1
            keep_hunk = check_static._overlaps_any(span_start, span_end, ranges)
            if keep_hunk:
                hunk_lines.append(line)
            continue
        if keep_hunk and line.startswith(("+", "-", " ", "\\")):
            hunk_lines.append(line)

    if not hunk_lines:
        return []
    return [f"--- a/{rel_path}\n", f"+++ b/{rel_path}\n", *hunk_lines]


def run_swift_format(
    repo_root: Path,
    scope: check_static.DiffScope,
    *,
    staged_root: Path | None = None,
) -> int:
    """Run `xcrun swift-format` check on full files and modified line ranges."""
    files = scope.all_files
    if not files:
        return 0
    if shutil.which("xcrun") is None:
        sys.stderr.write(
            "Error: `xcrun` executable not found on PATH (Xcode is required for swift-format).\n"
        )
        return 1

    check_root = staged_root if staged_root is not None else repo_root
    config_args = _swift_format_config_args(check_root)
    full_set = set(scope.full_files)
    failed = False

    for rel_path in files:
        content = (check_root / rel_path).read_text(encoding="utf-8")
        proc = subprocess.run(
            [
                "xcrun",
                "swift-format",
                "format",
                *config_args,
                "--assume-filename",
                rel_path,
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
    """CLI entry point for diff-scoped and targeted SwiftLint and swift-format checks."""
    parser = argparse.ArgumentParser(
        description="Run diff-scoped or targeted SwiftLint and swift-format checks."
    )
    parser.add_argument(
        "--check",
        choices=("all", "lint", "format"),
        default="all",
        help="Swift check to run (default: all).",
    )
    parser.add_argument(
        "--base",
        default=None,
        help="Git base commit/ref for diff-scoped Swift checks.",
    )
    parser.add_argument(
        "--head",
        default=None,
        help="Git head commit/ref for diff-scoped Swift checks (used with --base).",
    )
    parser.add_argument(
        "--staged",
        action="store_true",
        help="Check staged changes in the git index (git diff --cached).",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Fail instead of downloading the SwiftLint CLI when missing from cache.",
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
        scope = collect_swift_target_scope(repo_root, args.paths)
    else:
        scope = collect_swift_diff_scope(
            repo_root,
            args.base,
            args.head,
            staged=args.staged,
        )

    if not scope.all_files:
        print("No changed Swift files to check.")
        return 0

    checks = ("lint", "format") if args.check == "all" else (args.check,)
    swiftlint_binary: Path | None = None
    if "lint" in checks:
        try:
            swiftlint_binary = ensure_swiftlint_binary(
                allow_download=not args.no_download
            )
        except (
            RuntimeError,
            KeyError,
            urllib.error.URLError,
            zipfile.BadZipFile,
        ) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

    exit_code = 0
    staging_ctx = (
        _materialize_staged_swift_files(repo_root, scope.all_files)
        if args.staged
        else nullcontext(None)
    )
    with staging_ctx as staged_root:
        for check in checks:
            if check == "lint":
                assert swiftlint_binary is not None
                rc = run_swiftlint(
                    repo_root, scope, swiftlint_binary, staged_root=staged_root
                )
            else:
                rc = run_swift_format(repo_root, scope, staged_root=staged_root)
            if rc != 0:
                exit_code = rc
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
