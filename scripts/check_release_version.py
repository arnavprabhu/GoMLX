#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify release tag and built artifact parity with omlx/_version.py."""

from __future__ import annotations

import argparse
import ast
import plistlib
import sys
from pathlib import Path


def read_package_version(repo_root: Path) -> str:
    """Read and validate __version__ from omlx/_version.py."""
    version_path = repo_root / "omlx" / "_version.py"
    if not version_path.is_file():
        raise ValueError(f"Version file not found: {version_path}")

    try:
        source = version_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(version_path))
    except (OSError, SyntaxError) as exc:
        raise ValueError(f"Failed to parse {version_path}: {exc}") from exc

    for node in tree.body:
        if isinstance(node, ast.Assign):
            is_version_target = any(
                isinstance(target, ast.Name) and target.id == "__version__"
                for target in node.targets
            )
            value_node = node.value if is_version_target else None
        elif isinstance(node, ast.AnnAssign):
            is_version_target = (
                isinstance(node.target, ast.Name) and node.target.id == "__version__"
            )
            value_node = node.value if is_version_target else None
        else:
            continue

        if not is_version_target:
            continue

        if isinstance(value_node, ast.Constant) and isinstance(value_node.value, str):
            version = value_node.value
            if not version or version != version.strip():
                raise ValueError(
                    f"__version__ in {version_path} must be a non-empty string without surrounding whitespace"
                )
            return version

        raise ValueError(f"__version__ in {version_path} must be a string literal")

    raise ValueError(f"Could not find __version__ assignment in {version_path}")


def normalize_release_tag(tag: str) -> str:
    """Normalize a GitHub release tag by stripping whitespace and a leading 'v'."""
    cleaned = tag.strip()
    if cleaned.startswith("v"):
        return cleaned[1:]
    return cleaned


def check_tag_parity(package_version: str, tag: str) -> list[str]:
    """Verify that a release tag matches omlx/_version.py after stripping a leading 'v'."""
    normalized = normalize_release_tag(tag)
    if not normalized:
        return [
            f"Release tag {tag!r} is empty after normalization; "
            f"omlx/_version.py defines {package_version!r}."
        ]
    if normalized != package_version:
        return [
            f"Release tag {tag!r} (normalized: {normalized!r}) does not match "
            f"omlx/_version.py __version__ ({package_version!r})."
        ]
    return []


def check_wheel_version(package_version: str, wheel_path: Path) -> list[str]:
    """Verify that a built wheel filename carries the expected package version."""
    if not wheel_path.is_file():
        return [f"Wheel file not found: {wheel_path}"]
    if wheel_path.suffix != ".whl":
        return [f"Expected a .whl file, got: {wheel_path.name}"]

    parts = wheel_path.stem.split("-")
    if len(parts) < 5:
        return [
            f"Wheel filename {wheel_path.name!r} does not match PEP 427 naming format."
        ]

    wheel_version = parts[1]
    if wheel_version != package_version:
        return [
            f"Wheel {wheel_path.name!r} has version {wheel_version!r}, "
            f"expected {package_version!r} from omlx/_version.py."
        ]
    return []


def check_info_plist_version(package_version: str, info_plist_path: Path) -> list[str]:
    """Verify CFBundleShortVersionString in an app Info.plist matches omlx/_version.py."""
    if not info_plist_path.is_file():
        return [f"Info.plist not found: {info_plist_path}"]

    try:
        raw = info_plist_path.read_bytes()
        data = plistlib.loads(raw)
    except (OSError, plistlib.InvalidFileException, ValueError) as exc:
        return [f"Failed to parse Info.plist {info_plist_path}: {exc}"]

    if not isinstance(data, dict):
        return [f"Info.plist {info_plist_path} root object must be a dictionary."]

    bundle_version = data.get("CFBundleShortVersionString")
    if not isinstance(bundle_version, str) or not bundle_version:
        return [
            f"Info.plist {info_plist_path} is missing a valid CFBundleShortVersionString."
        ]
    if bundle_version != package_version:
        return [
            f"Info.plist {info_plist_path} has CFBundleShortVersionString "
            f"{bundle_version!r}, expected {package_version!r} from omlx/_version.py."
        ]
    return []


def run_checks(
    repo_root: Path,
    *,
    tag: str | None = None,
    wheels: list[Path] | None = None,
    info_plist: Path | None = None,
) -> tuple[str | None, list[str]]:
    """Run requested release version checks and return (package_version, errors)."""
    try:
        package_version = read_package_version(repo_root)
    except ValueError as exc:
        return None, [str(exc)]

    errors: list[str] = []
    if tag is not None:
        errors.extend(check_tag_parity(package_version, tag))
    for wheel_path in wheels or []:
        errors.extend(check_wheel_version(package_version, wheel_path))
    if info_plist is not None:
        errors.extend(check_info_plist_version(package_version, info_plist))
    return package_version, errors


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for release version parity checks."""
    parser = argparse.ArgumentParser(
        description="Verify release tag and artifact versions against omlx/_version.py."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root directory.",
    )
    parser.add_argument(
        "--tag",
        default=None,
        help="GitHub release tag to verify against omlx/_version.py (e.g. v0.8.6rc1).",
    )
    parser.add_argument(
        "--wheel",
        action="append",
        type=Path,
        default=[],
        help="Built .whl path whose filename version must match omlx/_version.py (repeatable).",
    )
    parser.add_argument(
        "--info-plist",
        type=Path,
        default=None,
        help="Path to staged Info.plist whose CFBundleShortVersionString must match omlx/_version.py.",
    )
    args = parser.parse_args(argv)
    package_version, errors = run_checks(
        args.repo_root.resolve(),
        tag=args.tag,
        wheels=args.wheel,
        info_plist=args.info_plist,
    )
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print(f"Release version checks passed ({package_version}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
