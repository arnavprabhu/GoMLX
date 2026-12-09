"""Unit tests for .github/scripts/minimalism_check.py and pyproject Ruff config."""

from __future__ import annotations

import base64
import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    shutil.which("ruff") is None,
    reason="ruff is not installed",
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / ".github" / "scripts" / "minimalism_check.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("minimalism_check", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


mc = _load_module()


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _init_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test User")
    (repo / "pyproject.toml").write_text(
        "[tool.ruff]\n"
        "line-length = 88\n"
        'extend-exclude = ["omlx/patches/*/vendor"]\n\n'
        "[tool.ruff.lint]\n"
        'select = ["E", "F", "W", "I", "N", "UP", "B", "SIM"]\n'
        'ignore = ["E501", "B905"]\n',
        encoding="utf-8",
    )
    (repo / "omlx").mkdir()
    (repo / "omlx" / "legacy.py").write_text(
        "import os\n"
        "import sys\n\n"
        "def existing():\n"
        "    return 1\n",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial")
    return repo


def test_pyproject_ruff_has_no_deprecation_warnings():
    proc = subprocess.run(
        ["ruff", "check", "--output-format=json", "omlx/_version.py"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode in (0, 1)
    assert "deprecated" not in proc.stderr.lower()


def test_clean_edit_in_file_with_legacy_ruff_errors_passes(tmp_path: Path):
    repo = _init_repo(tmp_path)
    (repo / "omlx" / "legacy.py").write_text(
        "import os\n"
        "import sys\n\n"
        "def existing():\n"
        "    return 2\n",
        encoding="utf-8",
    )
    rc = mc.main(["--repo-root", str(repo), "--base", "main"])
    assert rc == 0


def test_unused_import_in_changed_line_fails(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    repo = _init_repo(tmp_path)
    (repo / "omlx" / "clean.py").write_text(
        "import json\n\n"
        "def compute(x: int) -> int:\n"
        "    return x + 1\n",
        encoding="utf-8",
    )
    rc = mc.main(["--repo-root", str(repo), "--base", "main"])
    assert rc == 1
    captured = capsys.readouterr()
    assert "F401" in captured.err
    assert "omlx/clean.py" in captured.err


def test_noqa_and_type_ignore_comments_fail_but_strings_pass(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    repo = _init_repo(tmp_path)
    noqa_text = "#" + " noqa: F401"
    type_ignore_text = "#" + " type: ignore"

    (repo / "omlx" / "strings_only.py").write_text(
        f'LITERAL_A = "{noqa_text}"\n'
        f'LITERAL_B = "{type_ignore_text}"\n',
        encoding="utf-8",
    )
    assert mc.main(["--repo-root", str(repo), "--base", "main"]) == 0

    (repo / "omlx" / "bypass.py").write_text(
        f"import os  {noqa_text}\n"
        f"x: int = 1  {type_ignore_text}\n",
        encoding="utf-8",
    )
    rc = mc.main(["--repo-root", str(repo), "--base", "main"])
    assert rc == 1
    captured = capsys.readouterr()
    assert captured.err.count("GOMLX-BYPASS") == 2


def test_vendored_files_are_excluded(tmp_path: Path):
    repo = _init_repo(tmp_path)
    vendor_dir = repo / "omlx" / "patches" / "demo" / "vendor"
    vendor_dir.mkdir(parents=True)
    noqa_text = "#" + " noqa"
    (vendor_dir / "upstream.py").write_text(
        f"import os\nx = 1  {noqa_text}\n",
        encoding="utf-8",
    )
    assert mc.main(["--repo-root", str(repo), "--base", "main"]) == 0


def test_loc_report_thresholds_and_shared_module_advisories(tmp_path: Path):
    repo = _init_repo(tmp_path)
    (repo / "omlx" / "patches").mkdir(parents=True)
    (repo / "apps" / "omlx-web" / "omlx_web" / "templates").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)

    # New helper outside shared modules + > 1000 changed lines in a single file.
    big_body = "\n".join(f"VAL_{i} = {i}" for i in range(1005))
    (repo / "omlx" / "patches" / "custom_model.py").write_text(
        "def custom_kernel_helper():\n"
        "    return 1\n\n"
        f"{big_body}\n",
        encoding="utf-8",
    )
    # Adding to a shared module itself should not trigger an advisory.
    (repo / "omlx" / "patches" / "_shared_metal.py").write_text(
        "def build_metal_kernel():\n"
        "    return 1\n",
        encoding="utf-8",
    )
    (repo / "apps" / "omlx-web" / "omlx_web" / "templates" / "page.html").write_text(
        "{% macro local_badge(text) %}<span>{{ text }}</span>{% endmacro %}\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_demo.py").write_text(
        "def test_ok():\n"
        "    assert True\n",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "feature")

    summary_file = tmp_path / "summary.md"
    output_file = tmp_path / "output.txt"
    rc = mc.main(
        [
            "--repo-root",
            str(repo),
            "--base",
            "main~1",
            "--head",
            "HEAD",
            "--github-summary",
            str(summary_file),
            "--github-output",
            str(output_file),
        ]
    )
    assert rc == 0

    summary = summary_file.read_text(encoding="utf-8")
    assert mc.STICKY_MARKER in summary
    assert "| `omlx/` |" in summary
    assert "| `apps/` |" in summary
    assert "| `tests/` |" in summary
    assert "Files exceeding 1,000 changed lines" in summary
    assert "omlx/patches/custom_model.py" in summary
    assert "`custom_kernel_helper`" in summary
    assert "omlx/patches/_shared_metal.py` adds" not in summary
    assert "`local_badge`" in summary
    assert "apps/omlx-web/omlx_web/templates/components/ui.html" in summary

    outputs = dict(
        line.split("=", 1)
        for line in output_file.read_text(encoding="utf-8").splitlines()
        if "=" in line
    )
    assert outputs["should_comment"] == "true"
    decoded = base64.b64decode(outputs["report_b64"]).decode("utf-8")
    assert decoded == summary
