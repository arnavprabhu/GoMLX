#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Update top-level source url and sha256 fields in Formula/omlx.rb."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

SHA256_RE = re.compile(r"[0-9a-f]{64}")
TOP_LEVEL_URL_RE = re.compile(
    r'  url "https://github\.com/[^"\n]+/archive/refs/tags/[^"\n]+\.tar\.gz"'
)
TOP_LEVEL_SHA256_RE = re.compile(r'  sha256 "[^"\n]+"')


def _validate_token(name: str, value: str) -> str:
    if not value:
        raise ValueError(f"{name} must not be empty")
    if any(ch in value for ch in ("\n", "\r", '"')):
        raise ValueError(f"{name} contains forbidden characters")
    return value


def update_formula_text(content: str, repo: str, tag: str, sha256: str) -> str:
    """Return formula content with top-level url and sha256 updated."""
    repo = _validate_token("GITHUB_REPOSITORY", repo)
    tag = _validate_token("RELEASE_TAG", tag)
    if not SHA256_RE.fullmatch(sha256):
        raise ValueError("FORMULA_SHA256 must be a 64-character lowercase hex digest")

    new_url_line = f'  url "https://github.com/{repo}/archive/refs/tags/{tag}.tar.gz"'
    new_sha_line = f'  sha256 "{sha256}"'

    url_count = 0
    sha_count = 0
    updated_lines: list[str] = []

    for line in content.splitlines(keepends=True):
        ending = "\n" if line.endswith("\n") else ""
        stripped = line[:-1] if ending else line
        if TOP_LEVEL_URL_RE.fullmatch(stripped):
            updated_lines.append(new_url_line + ending)
            url_count += 1
        elif TOP_LEVEL_SHA256_RE.fullmatch(stripped):
            updated_lines.append(new_sha_line + ending)
            sha_count += 1
        else:
            updated_lines.append(line)

    if url_count != 1 or sha_count != 1:
        raise ValueError(
            f"expected exactly 1 top-level url and 1 top-level sha256 line, "
            f"replaced url={url_count}, sha256={sha_count}"
        )

    return "".join(updated_lines)


def update_formula_file(
    formula_path: Path,
    repo: str,
    tag: str,
    sha256: str,
) -> None:
    """Validate inputs and update formula_path in place."""
    original = formula_path.read_text(encoding="utf-8")
    updated = update_formula_text(original, repo=repo, tag=tag, sha256=sha256)
    formula_path.write_text(updated, encoding="utf-8")


def main(argv: list[str]) -> int:
    """CLI entry point reading release metadata from environment variables."""
    if len(argv) > 2:
        print("usage: update_formula.py [formula_path]", file=sys.stderr)
        return 1

    formula_path = Path(argv[1]) if len(argv) == 2 else Path("Formula/omlx.rb")
    repo = os.environ.get("GITHUB_REPOSITORY", "")
    tag = os.environ.get("RELEASE_TAG", "")
    sha256 = os.environ.get("FORMULA_SHA256", "")

    try:
        update_formula_file(formula_path, repo=repo, tag=tag, sha256=sha256)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
