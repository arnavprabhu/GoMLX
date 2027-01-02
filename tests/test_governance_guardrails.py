# SPDX-License-Identifier: Apache-2.0
"""Tests for GoMLX CI governance guardrails and upstream drift detection."""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _tool_available(name: str) -> bool:
    return shutil.which(name) is not None or importlib.util.find_spec(name) is not None


_REQUIRES_RUFF = pytest.mark.skipif(
    not _tool_available("ruff"), reason="requires ruff on PATH or as a module"
)
_REQUIRES_MYPY = pytest.mark.skipif(
    not _tool_available("mypy"), reason="requires mypy on PATH or as a module"
)
_SCRIPTS_DIR = _REPO_ROOT / ".github" / "scripts"
_POLICY_PATH = _REPO_ROOT / ".github" / "governance_policy.json"


def _load_script_module(name: str, path: Path):
    if str(_SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(_SCRIPTS_DIR))
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_GUARDRAILS = _load_script_module(
    "check_guardrails", _SCRIPTS_DIR / "check_guardrails.py"
)
_DRIFT = _load_script_module("upstream_drift", _SCRIPTS_DIR / "upstream_drift.py")


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _init_repo(tmp_path: Path, initial_files: dict[str, str]) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test User")
    pyproject = (
        "[tool.ruff]\n"
        "line-length = 88\n"
        'select = ["E", "F", "W", "I", "N", "UP", "B", "SIM"]\n'
        'ignore = ["E501", "B905"]\n'
        'extend-exclude = ["omlx/patches/*/vendor"]\n'
        "\n"
        "[tool.mypy]\n"
        'python_version = "3.11"\n'
        "warn_return_any = true\n"
        "warn_unused_configs = true\n"
        "ignore_missing_imports = true\n"
    )
    (repo / "pyproject.toml").write_text(pyproject, encoding="utf-8")
    for rel, content in initial_files.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial")
    return repo


def test_governance_policy_matches_expected_baselines() -> None:
    policy = json.loads(_POLICY_PATH.read_text(encoding="utf-8"))
    denylist = policy["deleted_files_denylist"]
    legacy_flags = policy["legacy_omlx_flags"]
    protected = policy["protected_capabilities"]

    assert len(denylist) == 32
    assert len(set(denylist)) == 32
    vendored = [
        p for p in denylist if "/vendor/" in p and p.startswith("omlx/patches/")
    ]
    assert len(vendored) == 30
    assert (
        "omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/config.py"
        in denylist
    )

    assert len(legacy_flags) == 75
    assert len(set(legacy_flags)) == 75
    assert "OMLX_PORT" in legacy_flags

    assert set(protected.keys()) == {
        "Metal 4 NAX kernels",
        "FWHT-128 rotation",
        "SymBlock",
    }

    assert policy["duplicate_window_lines"] == 16


def test_governance_scripts_contain_no_suppressions_or_flags() -> None:
    noqa_token = "#" + " noqa"
    type_ignore_token = "#" + " type: ignore"
    flag_prefix = "OMLX" + "_"
    for script in (
        _SCRIPTS_DIR / "check_guardrails.py",
        _SCRIPTS_DIR / "upstream_drift.py",
    ):
        text = script.read_text(encoding="utf-8")
        assert noqa_token not in text
        assert type_ignore_token not in text
        assert flag_prefix not in text


def test_triage_js_links_point_to_gomlx() -> None:
    triage_text = (_SCRIPTS_DIR / "triage.js").read_text(encoding="utf-8")
    assert (
        "const CONTRIBUTING_URL = 'https://github.com/arnavprabhu/GoMLX/blob/main/docs/CONTRIBUTING.md';"
        in triage_text
    )
    assert (
        "const TEMPLATE_URL = 'https://github.com/arnavprabhu/GoMLX/blob/main/.github/pull_request_template.md';"
        in triage_text
    )
    assert (
        "const IDEAS_URL = 'https://github.com/arnavprabhu/GoMLX/discussions/categories/ideas';"
        in triage_text
    )


def test_triage_workflows_split_pr_trigger_without_pull_request_target() -> None:
    workflows_dir = _REPO_ROOT / ".github" / "workflows"
    triage_yml = (workflows_dir / "triage.yml").read_text(encoding="utf-8")
    trigger_yml = (workflows_dir / "triage-pr-trigger.yml").read_text(encoding="utf-8")
    triage_js = (_SCRIPTS_DIR / "triage.js").read_text(encoding="utf-8")

    # triage.yml must not use pull_request_target and must preserve comment/daily jobs.
    assert "pull_request_target" not in triage_yml
    assert "issue_comment:" in triage_yml
    assert "schedule:" in triage_yml
    assert "workflow_dispatch:" in triage_yml
    assert "triage-comment:" in triage_yml
    assert "triage-daily:" in triage_yml

    # triage-pr-trigger.yml must be read-only, avoid checkout, and pair with triage.yml.
    assert "name: Triage PR Trigger" in trigger_yml
    assert "pull_request:" in trigger_yml
    assert "types: [opened, edited, reopened, ready_for_review]" in trigger_yml
    assert "contents: read" in trigger_yml
    assert "actions/checkout" not in trigger_yml
    assert "name: triage-pr-number" in trigger_yml

    # triage-pr-trigger.yml must cancel superseded runs per pull request.
    trigger_concurrency_match = re.search(
        r"^concurrency:\n((?:[ \t]+.*\n?)+)", trigger_yml, flags=re.MULTILINE
    )
    assert (
        trigger_concurrency_match is not None
    ), "triage-pr-trigger.yml must define a top-level concurrency block"
    trigger_concurrency = trigger_concurrency_match.group(1)
    assert "github.event.pull_request.number" in trigger_concurrency
    assert re.search(
        r"^\s+cancel-in-progress:\s*true\b", trigger_concurrency, flags=re.MULTILINE
    )

    # triage.yml must serialize workflow_run jobs per PR (with a fork-safe fallback)
    # without cancelling in-progress privileged mutations, while preserving
    # schedule/workflow_dispatch and issue_comment concurrency grouping.
    triage_concurrency_match = re.search(
        r"^concurrency:\n((?:[ \t]+.*\n?)+)", triage_yml, flags=re.MULTILINE
    )
    assert (
        triage_concurrency_match is not None
    ), "triage.yml must define a top-level concurrency block"
    triage_concurrency = triage_concurrency_match.group(1)
    assert "github.event_name == 'schedule'" in triage_concurrency
    assert "github.event_name == 'workflow_dispatch'" in triage_concurrency
    assert "'daily'" in triage_concurrency
    assert "github.event.issue.number" in triage_concurrency
    assert "github.event_name == 'workflow_run'" in triage_concurrency
    assert "github.event.workflow_run.pull_requests[0].number" in triage_concurrency
    assert "github.event.workflow_run.head_repository.full_name" in triage_concurrency
    assert "github.event.workflow_run.head_branch" in triage_concurrency
    assert (
        "github.event.pull_request.number || github.event.workflow_run.id"
        not in triage_concurrency
    )
    assert (
        triage_concurrency.index("github.event.workflow_run.pull_requests[0].number")
        < triage_concurrency.index(
            "github.event.workflow_run.head_repository.full_name"
        )
        < triage_concurrency.index("github.event.workflow_run.head_branch")
    )
    if "github.event.workflow_run.id" in triage_concurrency:
        assert triage_concurrency.index(
            "github.event.workflow_run.head_branch"
        ) < triage_concurrency.index("github.event.workflow_run.id")
    assert not re.search(
        r"^\s+cancel-in-progress:\s*true\b", triage_concurrency, flags=re.MULTILINE
    )
    assert re.search(
        r"^\s+cancel-in-progress:\s*false\b", triage_concurrency, flags=re.MULTILINE
    )

    # triage.yml must watch the trigger workflow via workflow_run and validate PR number.
    assert 'workflows: ["Triage PR Trigger"]' in triage_yml
    assert "types: [completed]" in triage_yml
    assert "github.event.workflow_run.id" in triage_yml
    assert (
        "github.event_name == 'workflow_run' && github.event.workflow_run.conclusion == 'success'"
        in triage_yml
    )
    assert "actions: read" in triage_yml
    assert "run-id: ${{ github.event.workflow_run.id }}" in triage_yml
    assert "name: triage-pr-number" in triage_yml
    assert "^[1-9][0-9]*$" in triage_yml
    assert "TRIAGE_PR_NUMBER: ${{ steps.pr.outputs.number }}" in triage_yml
    assert "sparse-checkout: .github/scripts" in triage_yml

    # All action references in both workflows must be pinned to 40-char commit SHAs.
    pinned_action_re = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+@[0-9a-f]{40}$")
    for workflow_name, content in (
        ("triage.yml", triage_yml),
        ("triage-pr-trigger.yml", trigger_yml),
    ):
        uses_refs = re.findall(
            r"^\s*-?\s*uses:\s*([^\s#]+)", content, flags=re.MULTILINE
        )
        assert uses_refs, f"{workflow_name} should declare at least one action"
        for ref in uses_refs:
            assert pinned_action_re.match(
                ref
            ), f"{workflow_name} unpinned action: {ref}"

    # triage.js must dispatch workflow_run to onPullRequest, validate TRIAGE_PR_NUMBER,
    # and bind the artifact PR number to the triggering workflow_run.
    assert "context.eventName === 'workflow_run'" in triage_js
    assert "process.env.TRIAGE_PR_NUMBER" in triage_js
    assert "/^[1-9][0-9]*$/" in triage_js
    assert "headRefOid" in triage_js
    assert "workflow_run.head_sha" in triage_js
    assert "workflow_run.pull_requests" in triage_js
    assert "pr.headRefOid !== workflowRun.head_sha" in triage_js


def test_ratchet_blocks_new_suppressions_and_new_flags(tmp_path: Path) -> None:
    repo = _init_repo(
        tmp_path,
        {
            "omlx/example.py": (
                "import os\n\n" "def existing(x: int) -> int:\n" "    return x + 1\n"
            )
        },
    )
    base_sha = _git(repo, "rev-parse", "HEAD")

    noqa_comment = "#" + " noqa: F401"
    type_ignore_comment = "#" + " type: ignore[assignment]"
    new_flag = "OMLX" + "_NEW_EXPERIMENTAL_SWITCH"
    (repo / "omlx/example.py").write_text(
        "import os\n\n"
        "def existing(x: int) -> int:\n"
        "    return x + 1\n\n"
        f"UNUSED = 1  {noqa_comment}\n"
        f"TYPED: int = 'bad'  {type_ignore_comment}\n"
        f"FLAG = os.environ.get('{new_flag}')\n",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "add violations")

    policy = _GUARDRAILS.load_policy(_POLICY_PATH)
    result = _GUARDRAILS.run_checks(
        repo, policy, base=base_sha, head="HEAD", skip_tools=True
    )

    assert result.failed
    assert len(result.suppression_violations) == 2
    assert any("omlx/example.py:6:" in v for v in result.suppression_violations)
    assert any("omlx/example.py:7:" in v for v in result.suppression_violations)
    assert len(result.flag_violations) == 1
    assert (
        f"omlx/example.py:8: new OMLX_* flag '{new_flag}'" in result.flag_violations[0]
    )


@_REQUIRES_RUFF
@_REQUIRES_MYPY
def test_ratchet_allows_legacy_flags_and_unchanged_file_errors(tmp_path: Path) -> None:
    noqa_comment = "#" + " noqa: F401"
    repo = _init_repo(
        tmp_path,
        {
            "omlx/legacy.py": (
                f"import sys  {noqa_comment}\n"
                "import os\n\n"
                "BAD_EXISTING: int = 'preexisting'\n\n"
                "def helper(x: int) -> int:\n"
                "    return x\n"
            )
        },
    )
    base_sha = _git(repo, "rev-parse", "HEAD")

    (repo / "omlx/legacy.py").write_text(
        f"import sys  {noqa_comment}\n"
        "import os\n\n"
        "BAD_EXISTING: int = 'preexisting'\n\n"
        "def helper(x: int) -> int:\n"
        "    return x\n\n"
        "def clean_addition() -> str:\n"
        "    return os.environ.get('OMLX_PORT', '8000')\n",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "clean addition in legacy file")

    policy = _GUARDRAILS.load_policy(_POLICY_PATH)
    result = _GUARDRAILS.run_checks(
        repo, policy, base=base_sha, head="HEAD", skip_tools=False
    )

    assert not result.failed
    assert result.suppression_violations == []
    assert result.flag_violations == []
    assert result.ruff_violations == []
    assert result.mypy_violations == []


@_REQUIRES_RUFF
@_REQUIRES_MYPY
def test_diff_scoped_ruff_and_mypy_catch_new_errors(tmp_path: Path) -> None:
    repo = _init_repo(
        tmp_path,
        {
            "omlx/typed_mod.py": (
                "def add(a: int, b: int) -> int:\n" "    return a + b\n"
            )
        },
    )
    base_sha = _git(repo, "rev-parse", "HEAD")

    (repo / "omlx/typed_mod.py").write_text(
        "import unused_module\n\n"
        "def add(a: int, b: int) -> int:\n"
        "    return a + b\n\n"
        "def broken(x: int) -> int:\n"
        "    return 'not-an-int'\n",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "introduce ruff and mypy errors")

    policy = _GUARDRAILS.load_policy(_POLICY_PATH)
    result = _GUARDRAILS.run_checks(
        repo, policy, base=base_sha, head="HEAD", skip_tools=False
    )

    assert result.failed
    assert any(
        "omlx/typed_mod.py:1:" in v and "F401" in v for v in result.ruff_violations
    )
    assert any(
        "omlx/typed_mod.py:7:" in v and "return-value" in v
        for v in result.mypy_violations
    )


@_REQUIRES_RUFF
@_REQUIRES_MYPY
def test_diff_scoped_mypy_handles_nested_package_under_namespace_dir(
    tmp_path: Path,
) -> None:
    repo = _init_repo(
        tmp_path,
        {
            "tests/formal/__init__.py": "",
            "tests/formal/test_a.py": "def ok_a() -> int:\n    return 1\n",
            "tests/formal/test_b.py": "def ok_b() -> int:\n    return 2\n",
        },
    )
    base_sha = _git(repo, "rev-parse", "HEAD")

    (repo / "tests/formal/test_a.py").write_text(
        "def ok_a() -> int:\n    return 1\n\ndef extra_a() -> int:\n    return 3\n",
        encoding="utf-8",
    )
    (repo / "tests/formal/test_b.py").write_text(
        "def ok_b() -> int:\n    return 2\n\ndef extra_b() -> int:\n    return 4\n",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "modify nested formal test package files")

    policy = _GUARDRAILS.load_policy(_POLICY_PATH)
    result = _GUARDRAILS.run_checks(
        repo, policy, base=base_sha, head="HEAD", skip_tools=False
    )

    assert not result.failed
    assert result.mypy_violations == []
    assert result.ruff_violations == []


@_REQUIRES_RUFF
@_REQUIRES_MYPY
def test_diff_scoped_mypy_handles_namespace_test_imports(tmp_path: Path) -> None:
    repo = _init_repo(
        tmp_path,
        {
            "tests/helper_mod.py": "def value() -> int:\n    return 1\n",
            "tests/consumer_mod.py": (
                "from tests.helper_mod import value\n\n"
                "def check() -> int:\n"
                "    return value()\n"
            ),
        },
    )
    base_sha = _git(repo, "rev-parse", "HEAD")

    (repo / "tests/helper_mod.py").write_text(
        "def value() -> int:\n    return 2\n",
        encoding="utf-8",
    )
    (repo / "tests/consumer_mod.py").write_text(
        "from tests.helper_mod import value\n\n"
        "def check() -> int:\n"
        "    return value() + 1\n",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "update namespace test modules")

    policy = _GUARDRAILS.load_policy(_POLICY_PATH)
    result = _GUARDRAILS.run_checks(
        repo, policy, base=base_sha, head="HEAD", skip_tools=False
    )

    assert not result.failed
    assert result.mypy_violations == []


@_REQUIRES_MYPY
def test_mypy_handles_tests_formal_and_tests_files_together(tmp_path: Path) -> None:
    repo = _init_repo(
        tmp_path,
        {
            "tests/formal/__init__.py": "",
            "tests/formal/test_sample.py": "def sample() -> int:\n    return 1\n",
            "tests/test_unit.py": "def unit() -> int:\n    return 1\n",
        },
    )
    base_sha = _git(repo, "rev-parse", "HEAD")

    (repo / "tests/formal/test_sample.py").write_text(
        "def sample() -> int:\n    return 2\n",
        encoding="utf-8",
    )
    (repo / "tests/test_unit.py").write_text(
        "def unit() -> int:\n    return 2\n",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "edit tests/formal and tests together")

    policy = _GUARDRAILS.load_policy(_POLICY_PATH)
    result = _GUARDRAILS.run_checks(
        repo, policy, base=base_sha, head="HEAD", skip_tools=False
    )

    assert not result.failed
    assert result.mypy_violations == []


@pytest.mark.parametrize(
    ("stderr", "stdout", "expected"),
    [
        (
            "",
            "tests/formal/test_sample.py: error: Duplicate module named 'formal'\n",
            "mypy failed (exit 2): tests/formal/test_sample.py: error: Duplicate module named 'formal'",
        ),
        (
            "fatal stderr\n",
            "fatal stdout\n",
            "mypy failed (exit 2): fatal stderr\nfatal stdout",
        ),
        (
            "",
            "",
            "mypy failed (exit 2): ",
        ),
    ],
)
def test_mypy_fatal_exit_reports_stderr_and_stdout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stderr: str,
    stdout: str,
    expected: str,
) -> None:
    mod_path = tmp_path / "omlx" / "sample.py"
    mod_path.parent.mkdir(parents=True, exist_ok=True)
    mod_path.write_text("VALUE = 1\n", encoding="utf-8")

    def fake_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=["mypy"],
            returncode=2,
            stdout=stdout,
            stderr=stderr,
        )

    monkeypatch.setattr(_GUARDRAILS, "_tool_argv", lambda name: [name])
    monkeypatch.setattr(_GUARDRAILS.subprocess, "run", fake_run)

    diff_data = _GUARDRAILS.DiffData(
        changed_files={"omlx/sample.py": "modified"},
        added_lines={"omlx/sample.py": {1: "VALUE = 1"}},
    )
    assert _GUARDRAILS._check_mypy(tmp_path, diff_data) == [expected]


def test_ratchet_blocks_expanded_suppressions_and_allows_fmt_on_and_strings(
    tmp_path: Path,
) -> None:
    repo = _init_repo(
        tmp_path,
        {"omlx/directives.py": "VALUE = 1\n"},
    )
    base_sha = _git(repo, "rev-parse", "HEAD")

    ruff_noqa = "#" + " ruff: noqa"
    ruff_noqa_code = "#" + " ruff: noqa: F401"
    fmt_off = "#" + " fmt: off"
    fmt_skip = "#" + " fmt: skip"
    fmt_on = "#" + " fmt: on"
    pyright_ignore = "#" + " pyright: ignore[reportGeneralTypeIssues]"

    (repo / "omlx/directives.py").write_text(
        "VALUE = 1\n"
        f"{ruff_noqa}\n"
        f"A = 1  {ruff_noqa_code}\n"
        f"{fmt_off}\n"
        f"B = [1, 2]  {fmt_skip}\n"
        f"C = 'ok'  {pyright_ignore}\n"
        f"{fmt_on}\n"
        f'LITERAL_A = "{ruff_noqa}"\n'
        f'LITERAL_B = "{fmt_off} {pyright_ignore}"\n',
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "add expanded suppression directives")

    policy = _GUARDRAILS.load_policy(_POLICY_PATH)
    result = _GUARDRAILS.run_checks(
        repo, policy, base=base_sha, head="HEAD", skip_tools=True
    )

    assert result.failed
    assert len(result.suppression_violations) == 5
    for lineno in (2, 3, 4, 5, 6):
        assert any(
            f"omlx/directives.py:{lineno}:" in v for v in result.suppression_violations
        )
    for allowed_lineno in (7, 8, 9):
        assert not any(
            f"omlx/directives.py:{allowed_lineno}:" in v
            for v in result.suppression_violations
        )


@_REQUIRES_RUFF
def test_diff_scoped_ruff_catches_multiline_span_overlapping_added_line(
    tmp_path: Path,
) -> None:
    repo = _init_repo(
        tmp_path,
        {
            "omlx/imports_mod.py": (
                "import sys\n"
                "import os\n\n"
                "def use() -> tuple[str, str]:\n"
                "    return sys.version, os.name\n"
            )
        },
    )
    base_sha = _git(repo, "rev-parse", "HEAD")

    (repo / "omlx/imports_mod.py").write_text(
        "import sys\n"
        "import os\n"
        "import json\n\n"
        "def use() -> tuple[str, str, str]:\n"
        "    return sys.version, os.name, json.dumps(1)\n",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "add import inside unsorted block")

    policy = _GUARDRAILS.load_policy(_POLICY_PATH)
    result = _GUARDRAILS.run_checks(
        repo, policy, base=base_sha, head="HEAD", skip_tools=False
    )

    assert result.failed
    assert any(
        "omlx/imports_mod.py:1:" in v and "I001" in v for v in result.ruff_violations
    )


@_REQUIRES_RUFF
@_REQUIRES_MYPY
def test_vendor_paths_are_excluded_from_ruff_and_mypy(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path, {"README.md": "hello\n"})
    base_sha = _git(repo, "rev-parse", "HEAD")

    vendored = repo / "omlx/patches/demo_compat/vendor/demo/mod.py"
    vendored.parent.mkdir(parents=True, exist_ok=True)
    vendored.write_text(
        "import unused_vendor_dep\n\n"
        "def broken(x: int) -> int:\n"
        "    return 'not-an-int'\n",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "add vendored module with lint and type errors")

    policy = _GUARDRAILS.load_policy(_POLICY_PATH)
    result = _GUARDRAILS.run_checks(
        repo, policy, base=base_sha, head="HEAD", skip_tools=False
    )

    assert not result.failed
    assert result.ruff_violations == []
    assert result.mypy_violations == []


@_REQUIRES_MYPY
def test_mypy_uses_explicit_package_bases_for_non_package_dirs(tmp_path: Path) -> None:
    repo = _init_repo(
        tmp_path,
        {
            "scripts/helper.py": "def one() -> int:\n    return 1\n",
            "tools/helper.py": "def two() -> int:\n    return 2\n",
        },
    )
    base_sha = _git(repo, "rev-parse", "HEAD")

    (repo / "scripts/helper.py").write_text(
        "def one() -> int:\n    return 1\n\ndef three() -> int:\n    return 3\n",
        encoding="utf-8",
    )
    (repo / "tools/helper.py").write_text(
        "def two() -> int:\n    return 2\n\ndef four() -> int:\n    return 4\n",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "touch duplicate-named scripts in non-package dirs")

    policy = _GUARDRAILS.load_policy(_POLICY_PATH)
    result = _GUARDRAILS.run_checks(
        repo, policy, base=base_sha, head="HEAD", skip_tools=False
    )

    assert not result.failed
    assert result.mypy_violations == []


def test_markdown_summary_marks_skipped_tools(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path, {"README.md": "hello\n"})
    base_sha = _git(repo, "rev-parse", "HEAD")

    (repo / "README.md").write_text("hello world\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "update readme")

    policy = _GUARDRAILS.load_policy(_POLICY_PATH)
    skipped_result = _GUARDRAILS.run_checks(
        repo, policy, base=base_sha, head="HEAD", skip_tools=True
    )
    skipped_summary = _GUARDRAILS.format_markdown_summary(skipped_result)
    assert "| Diff-scoped `ruff` | SKIPPED | - |" in skipped_summary
    assert "| Diff-scoped `mypy` | SKIPPED | - |" in skipped_summary

    ran_result = _GUARDRAILS.CheckResult(tools_skipped=False)
    ran_summary = _GUARDRAILS.format_markdown_summary(ran_result)
    assert "| Diff-scoped `ruff` | PASS | 0 |" in ran_summary
    assert "| Diff-scoped `mypy` | PASS | 0 |" in ran_summary


def test_denylist_blocks_reintroduced_cf7d927d_file(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path, {"README.md": "hello\n"})
    base_sha = _git(repo, "rev-parse", "HEAD")

    readded = (
        repo
        / "omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/config.py"
    )
    readded.parent.mkdir(parents=True, exist_ok=True)
    readded.write_text("VALUE = 1\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "reintroduce vendored config")

    policy = _GUARDRAILS.load_policy(_POLICY_PATH)
    result = _GUARDRAILS.run_checks(
        repo, policy, base=base_sha, head="HEAD", skip_tools=True
    )

    assert result.failed
    assert result.denylist_violations == [
        "omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/config.py: "
        "reintroduced file deleted in commit cf7d927d"
    ]


def test_protected_capability_summary_table(tmp_path: Path) -> None:
    repo = _init_repo(
        tmp_path,
        {
            "omlx/custom_kernels/nax_tiles.py": "TILE = 1\n",
            "omlx/oq.py": "OQ = 1\n",
            "omlx/sym_block_int.py": "SYM = 1\n",
        },
    )
    base_sha = _git(repo, "rev-parse", "HEAD")

    (repo / "omlx/custom_kernels/nax_tiles.py").write_text(
        "TILE = 2\n", encoding="utf-8"
    )
    (repo / "omlx/oq.py").write_text("OQ = 2\n", encoding="utf-8")
    (repo / "omlx/sym_block_int.py").unlink()
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "touch protected capabilities")

    policy = _GUARDRAILS.load_policy(_POLICY_PATH)
    result = _GUARDRAILS.run_checks(
        repo, policy, base=base_sha, head="HEAD", skip_tools=True
    )

    assert not result.failed
    assert result.protected_impacts == [
        ("Metal 4 NAX kernels", "modified", "omlx/custom_kernels/nax_tiles.py"),
        ("FWHT-128 rotation", "modified", "omlx/oq.py"),
        ("SymBlock", "deleted", "omlx/sym_block_int.py"),
    ]
    summary = _GUARDRAILS.format_markdown_summary(result)
    assert "### Protected Capability Impact (Review Notice)" in summary
    assert (
        "| Metal 4 NAX kernels | `modified` | `omlx/custom_kernels/nax_tiles.py` |"
        in summary
    )
    assert "| FWHT-128 rotation | `modified` | `omlx/oq.py` |" in summary
    assert "| SymBlock | `deleted` | `omlx/sym_block_int.py` |" in summary


def test_upstream_drift_classifies_denylist_and_protected_overlaps(
    tmp_path: Path,
) -> None:
    repo = _init_repo(
        tmp_path,
        {
            "README.md": "base\n",
            "omlx/oq.py": "OQ = 1\n",
        },
    )
    _git(repo, "checkout", "-b", "upstream-main")

    vendored_rel = "omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/config.py"
    vendored_path = repo / vendored_rel
    vendored_path.parent.mkdir(parents=True, exist_ok=True)
    vendored_path.write_text("CONFIG = True\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "upstream touches deleted vendored config")

    (repo / "omlx/oq.py").write_text("OQ = 2\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "upstream touches FWHT oq.py")

    (repo / "README.md").write_text("base\nupstream note\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "upstream readme update")

    _git(repo, "checkout", "main")

    policy = _GUARDRAILS.load_policy(_POLICY_PATH)
    commits = _DRIFT.collect_upstream_drift(
        repo,
        policy,
        local_ref="HEAD",
        upstream_ref="upstream-main",
    )

    assert len(commits) == 3
    by_subject = {c.subject: c for c in commits}
    assert by_subject["upstream touches deleted vendored config"].denylist_hits == [
        vendored_rel
    ]
    assert by_subject["upstream touches FWHT oq.py"].protected_hits == [
        ("FWHT-128 rotation", "omlx/oq.py")
    ]
    assert by_subject["upstream readme update"].denylist_hits == []
    assert by_subject["upstream readme update"].protected_hits == []

    report = _DRIFT.format_drift_report(commits)
    assert "Deleted-File Denylist Collisions" in report
    assert vendored_rel in report
    assert "Protected Capability Overlaps" in report
    assert "FWHT-128 rotation: `omlx/oq.py`" in report


def test_upstream_drift_accepts_slash_delimited_branch_ref(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path, {"README.md": "base\n"})
    _git(repo, "checkout", "-b", "release/v1.0")
    (repo / "README.md").write_text("base\nrelease note\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "release branch commit")
    _git(repo, "checkout", "main")

    policy = _GUARDRAILS.load_policy(_POLICY_PATH)
    commits = _DRIFT.collect_upstream_drift(
        repo,
        policy,
        local_ref="HEAD",
        upstream_ref="release/v1.0",
    )

    assert len(commits) == 1
    assert commits[0].subject == "release branch commit"


@pytest.mark.parametrize(
    "bad_ref",
    [
        "",
        "--all",
        "-n1",
        "--format=evil",
        "main..upstream",
        "main other",
        "main\n--all",
        "upstream/",
        "upstream//main",
        "upstream/main.lock",
        "main;touch",
    ],
)
def test_upstream_drift_rejects_malformed_or_option_like_refs(
    tmp_path: Path, bad_ref: str
) -> None:
    repo = _init_repo(tmp_path, {"README.md": "base\n"})
    policy = _GUARDRAILS.load_policy(_POLICY_PATH)

    with pytest.raises(ValueError, match="local_ref"):
        _DRIFT.collect_upstream_drift(
            repo,
            policy,
            local_ref=bad_ref,
            upstream_ref="main",
        )

    with pytest.raises(ValueError, match="upstream_ref"):
        _DRIFT.collect_upstream_drift(
            repo,
            policy,
            local_ref="HEAD",
            upstream_ref=bad_ref,
        )


def _repo_with_main_merged_into_feature(
    tmp_path: Path,
) -> tuple[Path, str, str, str]:
    repo = _init_repo(
        tmp_path,
        {
            "omlx/branch_side.py": "def branch_helper() -> int:\n    return 1\n",
            "omlx/main_side.py": "def main_helper() -> int:\n    return 1\n",
        },
    )
    initial_sha = _git(repo, "rev-parse", "HEAD")
    branch_flag = "OMLX" + "_BRANCH_SIDE_SWITCH"
    main_flag = "OMLX" + "_MAIN_SIDE_SWITCH"

    _git(repo, "checkout", "-b", "feature")
    (repo / "omlx/branch_side.py").write_text(
        "import os\n\n"
        "def branch_helper() -> int:\n"
        f"    return int(os.environ.get('{branch_flag}', '1'))\n",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "feature change")

    _git(repo, "checkout", "main")
    (repo / "omlx/main_side.py").write_text(
        "import os\n\n"
        "def main_helper() -> int:\n"
        f"    return int(os.environ.get('{main_flag}', '1'))\n",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "main change")

    _git(repo, "checkout", "feature")
    _git(repo, "merge", "--no-edit", "main")
    return repo, initial_sha, branch_flag, main_flag


def test_merge_commit_scope_excludes_merged_main_changes(tmp_path: Path) -> None:
    repo, initial_sha, branch_flag, main_flag = _repo_with_main_merged_into_feature(
        tmp_path
    )

    policy = _GUARDRAILS.load_policy(_POLICY_PATH)
    result = _GUARDRAILS.run_checks(
        repo, policy, base=initial_sha, head="HEAD", skip_tools=True
    )

    assert len(result.flag_violations) == 1
    assert "omlx/branch_side.py" in result.flag_violations[0]
    assert branch_flag in result.flag_violations[0]
    assert not any(main_flag in v for v in result.flag_violations)
    assert not any("main_side" in v for v in result.flag_violations)


def test_merge_commit_auto_and_zero_base_exclude_merged_main_changes(
    tmp_path: Path,
) -> None:
    repo, _, branch_flag, main_flag = _repo_with_main_merged_into_feature(tmp_path)

    policy = _GUARDRAILS.load_policy(_POLICY_PATH)
    for base in ("auto", "0" * 40):
        result = _GUARDRAILS.run_checks(
            repo, policy, base=base, head="HEAD", skip_tools=True
        )
        assert len(result.flag_violations) == 1, base
        assert "omlx/branch_side.py" in result.flag_violations[0], base
        assert branch_flag in result.flag_violations[0], base
        assert not any(main_flag in v for v in result.flag_violations), base


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("omlx/custom_kernels/nax.py", ["Metal 4 NAX kernels"]),
        ("omlx/custom_kernels/nax_skinny_qmm.py", ["Metal 4 NAX kernels"]),
        ("omlx/custom_kernels/quant_matmul/csrc/oq_a8.cpp", ["Metal 4 NAX kernels"]),
        ("omlx/custom_kernels/lowbit/csrc/lowbit_qmv.cpp", ["Metal 4 NAX kernels"]),
        ("omlx/oq.py", ["FWHT-128 rotation"]),
        ("omlx/custom_kernels/oqh/csrc/oqh.cpp", ["FWHT-128 rotation"]),
        ("omlx/turboquant_kv.py", ["FWHT-128 rotation"]),
        ("omlx/sym_block_int.py", ["SymBlock"]),
        ("omlx/admin/routes.py", ["SymBlock"]),
        ("omlx/server.py", []),
    ],
)
def test_protected_capability_classification(path: str, expected: list[str]) -> None:
    policy = _GUARDRAILS.load_policy(_POLICY_PATH)
    assert (
        _GUARDRAILS.classify_protected_capabilities(path, policy.protected_capabilities)
        == expected
    )


def _sample_block(prefix: str = "step", count: int = 16) -> str:
    """Return a deterministic block of `count` normalized Python statements."""
    lines = [f"def run_{prefix}(value: int) -> int:"]
    for idx in range(1, count - 1):
        lines.append(f"    value = value + {idx}")
    lines.append("    return value")
    return "\n".join(lines) + "\n"


def test_duplicate_ratchet_blocks_new_16_line_clone_with_line_numbers(
    tmp_path: Path,
) -> None:
    shared_body = (
        "def compute_score(items: list[int]) -> int:\n"
        "    total = 0\n"
        "    for idx, val in enumerate(items):\n"
        "        adjusted = val * 2\n"
        "        if adjusted > 10:\n"
        "            adjusted -= 3\n"
        "        else:\n"
        "            adjusted += 1\n"
        "        bucket = adjusted + idx\n"
        "        total += bucket\n"
        "    normalized = total // max(len(items), 1)\n"
        "    capped = min(normalized, 100)\n"
        "    scaled = capped * 3\n"
        "    shifted = scaled + 7\n"
        "    floor = max(shifted, 0)\n"
        "    return floor\n"
    )
    repo = _init_repo(tmp_path, {"omlx/original.py": shared_body})
    base_sha = _git(repo, "rev-parse", "HEAD")

    (repo / "omlx/copied.py").write_text(
        "# Leading comment ignored by normalization\n\n" + shared_body,
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "add duplicated function")

    policy = _GUARDRAILS.load_policy(_POLICY_PATH)
    result = _GUARDRAILS.run_checks(
        repo, policy, base=base_sha, head="HEAD", skip_tools=True
    )

    assert result.failed
    assert len(result.duplicate_violations) == 1
    violation = result.duplicate_violations[0]
    assert "omlx/copied.py:3-18:" in violation
    assert "omlx/original.py:1-16" in violation
    assert "16 normalized lines" in violation


def test_duplicate_ratchet_grandfathers_untouched_legacy_clones(tmp_path: Path) -> None:
    legacy_clone = _sample_block("legacy", 16)
    repo = _init_repo(
        tmp_path,
        {
            "omlx/legacy_a.py": legacy_clone,
            "omlx/legacy_b.py": (
                legacy_clone + "\ndef unrelated(x: int) -> int:\n    return x\n"
            ),
        },
    )
    base_sha = _git(repo, "rev-parse", "HEAD")

    (repo / "omlx/legacy_b.py").write_text(
        legacy_clone + "\ndef unrelated(x: int) -> int:\n    return x + 42\n",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "edit unrelated function in file with legacy clone")

    policy = _GUARDRAILS.load_policy(_POLICY_PATH)
    result = _GUARDRAILS.run_checks(
        repo, policy, base=base_sha, head="HEAD", skip_tools=True
    )

    assert not result.failed
    assert result.duplicate_violations == []


def test_merge_commit_scope_excludes_merged_main_clones(tmp_path: Path) -> None:
    shared_body = _sample_block("merged", 16)
    repo = _init_repo(
        tmp_path,
        {
            "omlx/base_mod.py": shared_body,
            "omlx/feature_mod.py": "VALUE = 1\n",
        },
    )
    initial_sha = _git(repo, "rev-parse", "HEAD")

    _git(repo, "checkout", "-b", "feature")
    (repo / "omlx/feature_mod.py").write_text(
        "VALUE = 1\nEXTRA = 2\n", encoding="utf-8"
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "small feature edit")

    _git(repo, "checkout", "main")
    (repo / "omlx/main_clone.py").write_text(shared_body, encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "main adds duplicate block")

    _git(repo, "checkout", "feature")
    _git(repo, "merge", "--no-edit", "main")

    policy = _GUARDRAILS.load_policy(_POLICY_PATH)
    result = _GUARDRAILS.run_checks(
        repo, policy, base=initial_sha, head="HEAD", skip_tools=True
    )

    assert not result.failed
    assert result.duplicate_violations == []


def test_staged_mode_catches_suppressions_flags_and_denylist(tmp_path: Path) -> None:
    repo = _init_repo(
        tmp_path,
        {
            "omlx/example.py": (
                "import os\n\n" "def existing(x: int) -> int:\n" "    return x + 1\n"
            )
        },
    )

    noqa_comment = "#" + " noqa: F401"
    new_flag = "OMLX" + "_STAGED_EXPERIMENTAL_FLAG"
    (repo / "omlx/example.py").write_text(
        "import os\n\n"
        "def existing(x: int) -> int:\n"
        "    return x + 1\n\n"
        f"UNUSED = 1  {noqa_comment}\n"
        f"FLAG = os.environ.get('{new_flag}')\n",
        encoding="utf-8",
    )
    readded = (
        repo
        / "omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/config.py"
    )
    readded.parent.mkdir(parents=True, exist_ok=True)
    readded.write_text("VALUE = 1\n", encoding="utf-8")
    _git(repo, "add", "omlx/example.py", str(readded.relative_to(repo)))

    policy = _GUARDRAILS.load_policy(_POLICY_PATH)
    result = _GUARDRAILS.run_checks(repo, policy, staged=True, skip_tools=True)

    assert result.failed
    assert len(result.suppression_violations) == 1
    assert "omlx/example.py:6:" in result.suppression_violations[0]
    assert len(result.flag_violations) == 1
    assert new_flag in result.flag_violations[0]
    assert len(result.denylist_violations) == 1
    assert (
        _GUARDRAILS.main(
            [
                "--repo-root",
                str(repo),
                "--policy",
                str(_POLICY_PATH),
                "--staged",
                "--skip-tools",
            ]
        )
        == 1
    )


def test_staged_mode_legacy_file_and_partial_staging(tmp_path: Path) -> None:
    noqa_comment = "#" + " noqa: F401"
    new_flag = "OMLX" + "_UNSTAGED_NEW_FLAG"
    repo = _init_repo(
        tmp_path,
        {
            "omlx/legacy.py": (
                f"import sys  {noqa_comment}\n"
                "import os\n\n"
                "def helper(x: int) -> int:\n"
                "    return x\n"
            )
        },
    )

    # Stage a compliant edit using a legacy flag.
    staged_content = (
        f"import sys  {noqa_comment}\n"
        "import os\n\n"
        "def helper(x: int) -> int:\n"
        "    return x\n\n"
        "def clean_addition() -> str:\n"
        "    return os.environ.get('OMLX_PORT', '8000')\n"
    )
    (repo / "omlx/legacy.py").write_text(staged_content, encoding="utf-8")
    _git(repo, "add", "omlx/legacy.py")

    # Add unstaged violations (including shifted line numbers before the staged hunk),
    # an untracked violating file, and an untracked denylist file.
    unstaged_content = (
        f"UNSTAGED = 1  {noqa_comment}\n"
        f"UNSTAGED_FLAG = '{new_flag}'\n" + staged_content
    )
    (repo / "omlx/legacy.py").write_text(unstaged_content, encoding="utf-8")
    (repo / "omlx/untracked_bad.py").write_text(
        f"BAD = 1  {noqa_comment}\nFLAG = '{new_flag}'\n",
        encoding="utf-8",
    )
    untracked_denied = (
        repo
        / "omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/config.py"
    )
    untracked_denied.parent.mkdir(parents=True, exist_ok=True)
    untracked_denied.write_text("VALUE = 1\n", encoding="utf-8")

    policy = _GUARDRAILS.load_policy(_POLICY_PATH)
    result = _GUARDRAILS.run_checks(repo, policy, staged=True, skip_tools=True)
    assert not result.failed
    assert result.denylist_violations == []
    assert result.suppression_violations == []
    assert result.flag_violations == []

    # Staging the violating edits must fail.
    _git(repo, "add", "omlx/legacy.py")
    result_after = _GUARDRAILS.run_checks(repo, policy, staged=True, skip_tools=True)
    assert result_after.failed
    assert len(result_after.suppression_violations) == 1
    assert len(result_after.flag_violations) == 1


def test_staged_mode_duplicate_code_reads_index_not_working_tree(
    tmp_path: Path,
) -> None:
    shared_body = _sample_block("staged_dup", 16)
    repo = _init_repo(
        tmp_path,
        {
            "omlx/original.py": shared_body,
            "omlx/other.py": "def ok(x: int) -> int:\n    return x\n",
        },
    )
    policy = _GUARDRAILS.load_policy(_POLICY_PATH)

    # Stage a duplicated block, then modify the working-tree copy so disk is clean.
    (repo / "omlx/copied.py").write_text(shared_body, encoding="utf-8")
    _git(repo, "add", "omlx/copied.py")
    (repo / "omlx/copied.py").write_text(
        "def unique_on_disk(x: int) -> int:\n    return x + 1\n",
        encoding="utf-8",
    )

    result_staged_dup = _GUARDRAILS.run_checks(
        repo, policy, staged=True, skip_tools=True
    )
    assert result_staged_dup.failed
    assert len(result_staged_dup.duplicate_violations) == 1
    assert "omlx/copied.py:1-16:" in result_staged_dup.duplicate_violations[0]
    assert "omlx/original.py:1-16" in result_staged_dup.duplicate_violations[0]


def test_staged_mode_duplicate_code_ignores_unstaged_and_untracked_clones(
    tmp_path: Path,
) -> None:
    shared_body = _sample_block("unstaged_dup", 16)
    repo = _init_repo(
        tmp_path,
        {
            "omlx/original.py": shared_body,
            "omlx/clean.py": "def clean(x: int) -> int:\n    return x\n",
        },
    )
    policy = _GUARDRAILS.load_policy(_POLICY_PATH)

    # Stage a clean edit in omlx/clean.py.
    staged_clean = "def clean(x: int) -> int:\n    return x + 1\n"
    (repo / "omlx/clean.py").write_text(staged_clean, encoding="utf-8")
    _git(repo, "add", "omlx/clean.py")

    # Add an unstaged clone in the same file and an untracked clone file on disk.
    (repo / "omlx/clean.py").write_text(
        shared_body + "\n" + staged_clean, encoding="utf-8"
    )
    (repo / "omlx/untracked_clone.py").write_text(shared_body, encoding="utf-8")

    result = _GUARDRAILS.run_checks(repo, policy, staged=True, skip_tools=True)
    assert not result.failed
    assert result.duplicate_violations == []


def test_staged_mode_tools_inspect_index_blobs_and_deleted_files(
    tmp_path: Path,
) -> None:
    if shutil.which("ruff") is None or shutil.which("mypy") is None:
        pytest.skip("requires ruff and mypy on PATH")

    repo = _init_repo(
        tmp_path,
        {
            "omlx/__init__.py": "",
            "omlx/base.py": "def helper(v: int) -> int:\n    return v + 1\n",
        },
    )
    policy = _GUARDRAILS.load_policy(_POLICY_PATH)

    # Stage both Ruff and Mypy violations in omlx/base.py, then fix only on disk.
    (repo / "omlx/base.py").write_text(
        "def helper(v: int) -> int:\n    unused = 1\n    return 'bad'\n",
        encoding="utf-8",
    )
    _git(repo, "add", "omlx/base.py")
    (repo / "omlx/base.py").write_text(
        "def helper(v: int) -> int:\n    return v + 2\n",
        encoding="utf-8",
    )

    # Stage a new file with Ruff and Mypy violations, then delete it from disk.
    deleted_target = repo / "omlx/deleted_staged.py"
    deleted_target.write_text(
        "import os\n\n\ndef bad(x: int) -> int:\n    return 'nope'\n",
        encoding="utf-8",
    )
    _git(repo, "add", "omlx/deleted_staged.py")
    deleted_target.unlink()

    result = _GUARDRAILS.run_checks(repo, policy, staged=True, skip_tools=False)
    assert result.failed
    assert any("omlx/base.py:2:" in v for v in result.ruff_violations)
    assert any("omlx/deleted_staged.py:1:" in v for v in result.ruff_violations)
    assert any("omlx/base.py:3:" in v for v in result.mypy_violations)
    assert any("omlx/deleted_staged.py:5:" in v for v in result.mypy_violations)
    for v in result.ruff_violations + result.mypy_violations:
        assert "gomlx-guardrails-staged-" not in v


def test_staged_mode_new_file_checks_all_lines(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path, {"README.md": "hello\n"})
    policy = _GUARDRAILS.load_policy(_POLICY_PATH)

    clean_file = repo / "omlx/new_clean.py"
    clean_file.parent.mkdir(parents=True, exist_ok=True)
    clean_file.write_text("def ok() -> int:\n    return 1\n", encoding="utf-8")
    _git(repo, "add", "omlx/new_clean.py")
    assert not _GUARDRAILS.run_checks(repo, policy, staged=True, skip_tools=True).failed

    noqa_comment = "#" + " noqa: F401"
    new_flag = "OMLX" + "_BRAND_NEW_FLAG"
    bad_file = repo / "omlx/new_bad.py"
    bad_file.write_text(
        f"import os  {noqa_comment}\nVAL = os.environ.get('{new_flag}')\n",
        encoding="utf-8",
    )
    _git(repo, "add", "omlx/new_bad.py")
    result = _GUARDRAILS.run_checks(repo, policy, staged=True, skip_tools=True)
    assert result.failed
    assert len(result.suppression_violations) == 1
    assert len(result.flag_violations) == 1


def test_sha_pinning_passes_valid_pins_and_exemptions(tmp_path: Path) -> None:
    repo = _init_repo(
        tmp_path,
        {
            ".pre-commit-config.yaml": (
                "repos:\n"
                "  - repo: https://github.com/pre-commit/pre-commit-hooks\n"
                "    rev: cef0300fd0fc4d2a87a85fa2093c6b283ea36f4b  # frozen: v5.0.0\n"
                "    hooks:\n"
                "      - id: check-yaml\n"
                "  - repo: local\n"
                "    hooks:\n"
                "      - id: local-check\n"
                "  - repo: meta\n"
                "    hooks:\n"
                "      - id: check-hooks-apply\n"
            ),
            ".github/workflows/ci.yml": (
                "name: CI\n"
                "jobs:\n"
                "  build:\n"
                "    runs-on: ubuntu-latest\n"
                "    steps:\n"
                "      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1\n"
                "      - uses: ./.github/actions/local-helper\n"
                "      - uses: docker://alpine:3.19\n"
                "      - name: Script containing uses text\n"
                "        run: |\n"
                "          echo 'uses: actions/checkout@v4'\n"
            ),
        },
    )
    base_sha = _git(repo, "rev-parse", "HEAD")

    policy = _GUARDRAILS.load_policy(_POLICY_PATH)
    result = _GUARDRAILS.run_checks(
        repo, policy, base=base_sha, head="HEAD", skip_tools=True
    )

    assert not result.failed
    assert result.sha_pinning_violations == []
    summary = _GUARDRAILS.format_markdown_summary(result)
    assert "| SHA pinning (workflows & pre-commit) | PASS | 0 |" in summary


def test_sha_pinning_rejects_mutable_tags_in_pre_commit_config(tmp_path: Path) -> None:
    repo = _init_repo(
        tmp_path,
        {
            ".pre-commit-config.yaml": (
                "repos:\n"
                "  - repo: https://github.com/pre-commit/pre-commit-hooks\n"
                "    rev: v5.0.0\n"
                "    hooks:\n"
                "      - id: check-yaml\n"
                "  - repo: https://github.com/python-jsonschema/check-jsonschema\n"
                "    rev: B6230F5861248507C2F7D7FC002CE66BD8DFA742\n"
                "    hooks:\n"
                "      - id: check-github-workflows\n"
                "  - repo: https://github.com/example/missing-rev\n"
                "    hooks:\n"
                "      - id: noop\n"
            ),
        },
    )
    base_sha = _git(repo, "rev-parse", "HEAD")

    policy = _GUARDRAILS.load_policy(_POLICY_PATH)
    result = _GUARDRAILS.run_checks(
        repo, policy, base=base_sha, head="HEAD", skip_tools=True
    )

    assert result.failed
    assert len(result.sha_pinning_violations) == 3
    assert any(
        ".pre-commit-config.yaml:3:" in v and "v5.0.0" in v
        for v in result.sha_pinning_violations
    )
    assert any(
        ".pre-commit-config.yaml:7:" in v
        and "B6230F5861248507C2F7D7FC002CE66BD8DFA742" in v
        for v in result.sha_pinning_violations
    )
    assert any(
        ".pre-commit-config.yaml:10:" in v and "missing-rev" in v
        for v in result.sha_pinning_violations
    )


def test_sha_pinning_rejects_mutable_tags_in_workflows(tmp_path: Path) -> None:
    repo = _init_repo(
        tmp_path,
        {
            ".github/workflows/ci.yml": (
                "name: CI\n"
                "jobs:\n"
                "  test:\n"
                "    runs-on: ubuntu-latest\n"
                "    steps:\n"
                "      - uses: actions/checkout@v4\n"
                "      - name: Setup\n"
                "        uses: 'actions/setup-python@main' # mutable branch\n"
            ),
            ".github/workflows/extra.yaml": (
                "name: Extra\n"
                "jobs:\n"
                "  reusable:\n"
                "    uses: org/repo/.github/workflows/shared.yml@v2\n"
            ),
        },
    )
    base_sha = _git(repo, "rev-parse", "HEAD")

    policy = _GUARDRAILS.load_policy(_POLICY_PATH)
    result = _GUARDRAILS.run_checks(
        repo, policy, base=base_sha, head="HEAD", skip_tools=True
    )

    assert result.failed
    assert len(result.sha_pinning_violations) == 3
    assert any(
        ".github/workflows/ci.yml:6:" in v and "actions/checkout@v4" in v
        for v in result.sha_pinning_violations
    )
    assert any(
        ".github/workflows/ci.yml:8:" in v and "actions/setup-python@main" in v
        for v in result.sha_pinning_violations
    )
    assert any(
        ".github/workflows/extra.yaml:4:" in v
        and "org/repo/.github/workflows/shared.yml@v2" in v
        for v in result.sha_pinning_violations
    )
    summary = _GUARDRAILS.format_markdown_summary(result)
    assert "| SHA pinning (workflows & pre-commit) | FAIL | 3 |" in summary


def test_sha_pinning_staged_mode_reads_git_index(tmp_path: Path) -> None:
    pinned_pre_commit = (
        "repos:\n"
        "  - repo: https://github.com/pre-commit/pre-commit-hooks\n"
        "    rev: cef0300fd0fc4d2a87a85fa2093c6b283ea36f4b  # frozen: v5.0.0\n"
        "    hooks:\n"
        "      - id: check-yaml\n"
    )
    repo = _init_repo(tmp_path, {".pre-commit-config.yaml": pinned_pre_commit})
    policy = _GUARDRAILS.load_policy(_POLICY_PATH)

    # Unstaged mutable tag on disk must not fail --staged.
    (repo / ".pre-commit-config.yaml").write_text(
        "repos:\n"
        "  - repo: https://github.com/pre-commit/pre-commit-hooks\n"
        "    rev: v5.0.0\n",
        encoding="utf-8",
    )
    result_unstaged = _GUARDRAILS.run_checks(repo, policy, staged=True, skip_tools=True)
    assert not result_unstaged.failed
    assert result_unstaged.sha_pinning_violations == []

    # Staging the mutable tag must fail --staged even if disk is fixed afterwards.
    _git(repo, "add", ".pre-commit-config.yaml")
    (repo / ".pre-commit-config.yaml").write_text(pinned_pre_commit, encoding="utf-8")
    result_staged = _GUARDRAILS.run_checks(repo, policy, staged=True, skip_tools=True)
    assert result_staged.failed
    assert len(result_staged.sha_pinning_violations) == 1
    assert ".pre-commit-config.yaml:3:" in result_staged.sha_pinning_violations[0]


def _parse_top_level_concurrency(workflow_text: str) -> dict[str, str]:
    """Extract key/value pairs from the top-level ``concurrency:`` mapping."""
    lines = workflow_text.splitlines()
    in_concurrency = False
    result: dict[str, str] = {}
    for line in lines:
        stripped = line.strip()
        if not in_concurrency:
            if line.startswith("concurrency:"):
                in_concurrency = True
            continue
        if not stripped or stripped.startswith("#"):
            continue
        if not line[0].isspace():
            break
        key, sep, raw_value = stripped.partition(":")
        if sep:
            value = raw_value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
                value = value[1:-1]
            result[key.strip()] = value
    return result


def _eval_ci_group(group_expr: str, ctx: dict[str, str]) -> str:
    """Evaluate simple ``${{ github.<field> }}`` substitutions in a group string."""

    def _replace(match: re.Match[str]) -> str:
        expr = match.group(1).strip()
        assert expr in ctx, f"Unsupported expression in concurrency.group: {expr}"
        return ctx[expr]

    return re.sub(r"\$\{\{\s*([^}]+?)\s*\}\}", _replace, group_expr)


def _eval_cancel_in_progress(cancel_expr: str, event_name: str) -> bool:
    """Evaluate ``cancel-in-progress`` for a given ``github.event_name``."""
    lowered = cancel_expr.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    match = re.fullmatch(r"\$\{\{\s*(.+?)\s*\}\}", cancel_expr)
    assert match is not None, f"Unexpected cancel-in-progress value: {cancel_expr}"
    clauses = [clause.strip() for clause in match.group(1).split("||")]
    for clause in clauses:
        eq_match = re.fullmatch(
            r"github\.event_name\s*==\s*['\"]([^'\"]+)['\"]", clause
        )
        assert eq_match is not None, f"Unsupported cancel-in-progress clause: {clause}"
        if event_name == eq_match.group(1):
            return True
    return False


def test_ci_workflow_concurrency_cancels_superseded_main_pushes_and_isolates_scheduled() -> (
    None
):
    ci_yml = (_REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(
        encoding="utf-8"
    )
    concurrency = _parse_top_level_concurrency(ci_yml)
    assert "group" in concurrency, "ci.yml must define concurrency.group"
    assert (
        "cancel-in-progress" in concurrency
    ), "ci.yml must define concurrency.cancel-in-progress"

    group_expr = concurrency["group"]
    cancel_expr = concurrency["cancel-in-progress"]

    # Main push runs must share one concurrency group and never fall back to run_id.
    assert "github.run_id" not in group_expr

    push_run_1 = _eval_ci_group(
        group_expr,
        {
            "github.workflow": "CI",
            "github.event_name": "push",
            "github.ref": "refs/heads/main",
        },
    )
    push_run_2 = _eval_ci_group(
        group_expr,
        {
            "github.workflow": "CI",
            "github.event_name": "push",
            "github.ref": "refs/heads/main",
        },
    )
    pr_run = _eval_ci_group(
        group_expr,
        {
            "github.workflow": "CI",
            "github.event_name": "pull_request",
            "github.ref": "refs/pull/42/merge",
        },
    )
    schedule_run = _eval_ci_group(
        group_expr,
        {
            "github.workflow": "CI",
            "github.event_name": "schedule",
            "github.ref": "refs/heads/main",
        },
    )
    dispatch_run = _eval_ci_group(
        group_expr,
        {
            "github.workflow": "CI",
            "github.event_name": "workflow_dispatch",
            "github.ref": "refs/heads/main",
        },
    )

    assert push_run_1 == push_run_2
    assert push_run_1 != pr_run
    assert push_run_1 != schedule_run
    assert push_run_1 != dispatch_run
    assert schedule_run != dispatch_run

    # Cancel superseded push and pull_request runs, but preserve schedule and manual runs.
    assert _eval_cancel_in_progress(cancel_expr, "push") is True
    assert _eval_cancel_in_progress(cancel_expr, "pull_request") is True
    assert _eval_cancel_in_progress(cancel_expr, "schedule") is False
    assert _eval_cancel_in_progress(cancel_expr, "workflow_dispatch") is False
