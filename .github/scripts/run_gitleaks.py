#!/usr/bin/env python3
"""Run Gitleaks against the exact file paths provided by pre-commit.

Upstream ``gitleaks/gitleaks`` ships a default pre-commit entry that runs
``gitleaks git --pre-commit --redact --staged --verbose`` with
``pass_filenames: false``. That only inspects ``git diff --cached``, which is
empty during CI ``pre-commit run --from-ref ... --to-ref ...`` and during
``pre-commit run gitleaks --all-files``.

This wrapper materializes symlinks to the pre-commit-selected files in a
temporary directory preserving repo-relative paths, then invokes ``gitleaks
dir --follow-symlinks`` from that directory so local staged commits, CI
diff-scoped runs, and ``--all-files`` scans all use the same repo-relative
paths and ``.gitleaks.toml`` allowlist rules.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path


def main(argv: list[str]) -> int:
    repo_root = Path.cwd().resolve()
    files = [Path(arg) for arg in argv]
    existing_files: list[tuple[Path, Path]] = []

    for rel_path in files:
        abs_path = (
            (repo_root / rel_path).resolve()
            if not rel_path.is_absolute()
            else rel_path.resolve()
        )
        if not abs_path.is_file():
            continue
        try:
            rel_to_root = abs_path.relative_to(repo_root)
        except ValueError:
            rel_to_root = Path(rel_path.name)
        existing_files.append((abs_path, rel_to_root))

    if not existing_files:
        return 0

    config_path = repo_root / ".gitleaks.toml"
    cmd = [
        "gitleaks",
        "dir",
        "--follow-symlinks",
        "--redact",
        "--verbose",
        "--no-banner",
    ]
    if config_path.is_file():
        cmd.extend(["--config", str(config_path)])
    cmd.append(".")

    with tempfile.TemporaryDirectory(prefix="gomlx-gitleaks-") as tmpdir:
        tmp_root = Path(tmpdir)
        for abs_path, rel_to_root in existing_files:
            link_path = tmp_root / rel_to_root
            link_path.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(abs_path, link_path)

        proc = subprocess.run(cmd, cwd=tmp_root, check=False)
        return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
