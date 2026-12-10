# SPDX-License-Identifier: Apache-2.0
"""Tests for GoMLX CI governance guardrails and upstream drift detection."""

from __future__ import annotations

import importlib.util
import json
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

    assert policy["duplicate_window_lines"] == 12
    excluded = policy["excluded_path_patterns"]
    assert "**/tests/**" in excluded
    assert "**/Tests/**" in excluded
    assert "**/vendor/**" in excluded
    assert "**/*.min.js" in excluded
    assert "**/*.min.css" in excluded
    assert "apps/omlx-web" in policy["web_ui_roots"]
    loc_budgets = policy["loc_budgets"]
    assert loc_budgets["production_python"]["warn_net_loc"] > 0
    assert (
        loc_budgets["production_python"]["max_net_loc"]
        >= loc_budgets["production_python"]["warn_net_loc"]
    )
    assert loc_budgets["web_ui"]["warn_net_loc"] > 0
    assert loc_budgets["web_ui"]["max_net_loc"] >= loc_budgets["web_ui"]["warn_net_loc"]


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


def _sample_block(prefix: str = "step", count: int = 12) -> str:
    """Return a deterministic block of `count` normalized Python statements."""
    lines = [f"def run_{prefix}(value: int) -> int:"]
    for idx in range(1, count - 1):
        lines.append(f"    value = value + {idx}")
    lines.append("    return value")
    return "\n".join(lines) + "\n"


def test_duplicate_ratchet_blocks_new_12_line_clone_with_line_numbers(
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
        "    return normalized\n"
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
    assert "omlx/copied.py:3-14:" in violation
    assert "omlx/original.py:1-12" in violation
    assert "12 normalized lines" in violation


def test_duplicate_ratchet_grandfathers_untouched_legacy_clones(tmp_path: Path) -> None:
    legacy_clone = (
        "def legacy_logic(items: list[int]) -> int:\n"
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
        "    return normalized\n"
    )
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


def test_duplicate_and_loc_exclude_tests_vendor_and_minified_assets(
    tmp_path: Path,
) -> None:
    shared_body = _sample_block("shared", 12)
    repo = _init_repo(tmp_path, {"omlx/core.py": shared_body})
    base_sha = _git(repo, "rev-parse", "HEAD")

    # Duplicate code in tests/ and vendor/ must be excluded from both clone and LOC checks
    for rel in (
        "apps/omlx-web/tests/test_dup.py",
        "apps/omlx-mac/Tests/test_dup.py",
        "omlx/patches/demo/vendor/dup.py",
    ):
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(shared_body, encoding="utf-8")

    # Minified and vendored web UI assets must be excluded from web UI LOC
    for rel in (
        "apps/omlx-web/omlx_web/static/js/lib.min.js",
        "apps/omlx-web/omlx_web/static/css/lib.min.css",
        "apps/omlx-web/omlx_web/static/css/tailwind.css",
    ):
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("line\n" * 50, encoding="utf-8")

    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "touch excluded test, vendor, and minified paths")

    policy = _GUARDRAILS.load_policy(_POLICY_PATH)
    result = _GUARDRAILS.run_checks(
        repo, policy, base=base_sha, head="HEAD", skip_tools=True
    )

    assert not result.failed
    assert result.duplicate_violations == []
    assert result.loc_summary.production_python.added == 0
    assert result.loc_summary.production_python.deleted == 0
    assert result.loc_summary.web_ui.added == 0
    assert result.loc_summary.web_ui.deleted == 0


def test_merge_commit_scope_excludes_merged_main_clones_and_loc(tmp_path: Path) -> None:
    shared_body = _sample_block("merged", 12)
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
    assert result.loc_summary.production_python.added == 1
    assert result.loc_summary.production_python.deleted == 0
    assert result.loc_summary.production_python.net == 1


def test_net_loc_summary_and_budget_thresholds(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _init_repo(
        tmp_path,
        {
            "omlx/mod.py": "a = 1\nb = 2\n",
            "apps/omlx-web/omlx_web/static/js/app.js": "const x = 1;\nconst y = 2;\n",
        },
    )
    base_sha = _git(repo, "rev-parse", "HEAD")

    # Production Python: +12 / -1 -> net +11
    (repo / "omlx/mod.py").write_text(
        "a = 1\n" + "".join(f"v{i} = {i}\n" for i in range(12)),
        encoding="utf-8",
    )
    # Non-vendored Web UI: +4 / -1 -> net +3
    (repo / "apps/omlx-web/omlx_web/static/js/app.js").write_text(
        "const x = 1;\nconst a = 2;\nconst b = 3;\nconst c = 4;\nconst d = 5;\n",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "grow python and web ui")

    base_policy = _GUARDRAILS.load_policy(_POLICY_PATH)

    # 1. Warning threshold exceeded (warn=10, max=20): passes with review notice
    warn_policy = _GUARDRAILS.Policy(
        production_roots=base_policy.production_roots,
        deleted_files_denylist=base_policy.deleted_files_denylist,
        legacy_flags=base_policy.legacy_flags,
        protected_capabilities=base_policy.protected_capabilities,
        duplicate_window_lines=base_policy.duplicate_window_lines,
        excluded_path_patterns=base_policy.excluded_path_patterns,
        web_ui_roots=base_policy.web_ui_roots,
        web_ui_extensions=base_policy.web_ui_extensions,
        python_loc_budget=_GUARDRAILS.LocBudget(warn_net_loc=10, max_net_loc=20),
        web_ui_loc_budget=_GUARDRAILS.LocBudget(warn_net_loc=10, max_net_loc=20),
        loc_budget_exemption_markers=base_policy.loc_budget_exemption_markers,
    )
    warn_result = _GUARDRAILS.run_checks(
        repo, warn_policy, base=base_sha, head="HEAD", skip_tools=True
    )
    assert not warn_result.failed
    assert warn_result.loc_summary.production_python.added == 12
    assert warn_result.loc_summary.production_python.deleted == 1
    assert warn_result.loc_summary.production_python.net == 11
    assert warn_result.loc_summary.web_ui.added == 4
    assert warn_result.loc_summary.web_ui.deleted == 1
    assert warn_result.loc_summary.web_ui.net == 3
    assert warn_result.loc_summary.production_python_status == "WARN"
    assert warn_result.loc_summary.web_ui_status == "PASS"
    assert len(warn_result.loc_budget_notices) == 1

    md = _GUARDRAILS.format_markdown_summary(warn_result)
    assert "### Net LOC Summary" in md
    assert "| Production Python | +12 | -1 | +11 | WARN |" in md
    assert "| Web UI (non-vendored) | +4 | -1 | +3 | PASS |" in md
    assert "### Net LOC Budget Notice" in md

    _GUARDRAILS._print_console_report(warn_result)
    console = capsys.readouterr().out
    assert "Net LOC summary:" in console
    assert "Production Python: +12 / -1 (net +11) [WARN]" in console
    assert "Web UI (non-vendored): +4 / -1 (net +3) [PASS]" in console

    # 2. Hard cap exceeded (warn=5, max=10): fails without exemption
    cap_policy = _GUARDRAILS.Policy(
        production_roots=base_policy.production_roots,
        deleted_files_denylist=base_policy.deleted_files_denylist,
        legacy_flags=base_policy.legacy_flags,
        protected_capabilities=base_policy.protected_capabilities,
        duplicate_window_lines=base_policy.duplicate_window_lines,
        excluded_path_patterns=base_policy.excluded_path_patterns,
        web_ui_roots=base_policy.web_ui_roots,
        web_ui_extensions=base_policy.web_ui_extensions,
        python_loc_budget=_GUARDRAILS.LocBudget(warn_net_loc=5, max_net_loc=10),
        web_ui_loc_budget=_GUARDRAILS.LocBudget(warn_net_loc=5, max_net_loc=10),
        loc_budget_exemption_markers=base_policy.loc_budget_exemption_markers,
    )
    cap_result = _GUARDRAILS.run_checks(
        repo, cap_policy, base=base_sha, head="HEAD", skip_tools=True
    )
    assert cap_result.failed
    assert cap_result.loc_summary.production_python_status == "FAIL"
    assert len(cap_result.loc_budget_violations) == 1
    assert "exceeds hard cap (+10)" in cap_result.loc_budget_violations[0]

    # 3. Hard cap exempted via explicit flag: passes with notice
    exempt_flag_result = _GUARDRAILS.run_checks(
        repo,
        cap_policy,
        base=base_sha,
        head="HEAD",
        skip_tools=True,
        loc_budget_exempt=True,
    )
    assert not exempt_flag_result.failed
    assert exempt_flag_result.loc_summary.production_python_status == "EXEMPT"
    assert len(exempt_flag_result.loc_budget_notices) == 1

    # 4. Hard cap exempted via commit message marker: passes with notice
    (repo / "omlx/mod.py").write_text(
        "a = 1\n" + "".join(f"v{i} = {i}\n" for i in range(13)),
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(
        repo,
        "commit",
        "-m",
        "extend module\n\nLOC-Budget-Exempt: cohesive feature implementation",
    )
    exempt_marker_result = _GUARDRAILS.run_checks(
        repo, cap_policy, base=base_sha, head="HEAD", skip_tools=True
    )
    assert not exempt_marker_result.failed
    assert exempt_marker_result.loc_summary.production_python_status == "EXEMPT"


def test_upstream_drift_reports_per_commit_and_total_net_loc(tmp_path: Path) -> None:
    repo = _init_repo(
        tmp_path,
        {
            "omlx/mod.py": "a = 1\nb = 2\nc = 3\n",
        },
    )
    _git(repo, "checkout", "-b", "upstream-main")

    # Commit 1: +3 / -0 (net +3)
    (repo / "omlx/mod.py").write_text(
        "a = 1\nb = 2\nc = 3\nd = 4\ne = 5\nf = 6\n",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "upstream adds 3 lines")

    # Commit 2: +0 / -2 (net -2)
    (repo / "omlx/mod.py").write_text(
        "a = 1\nb = 2\nc = 3\nd = 4\n",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "upstream removes 2 lines")

    _git(repo, "checkout", "main")

    policy = _GUARDRAILS.load_policy(_POLICY_PATH)
    commits = _DRIFT.collect_upstream_drift(
        repo,
        policy,
        local_ref="HEAD",
        upstream_ref="upstream-main",
    )

    assert len(commits) == 2
    by_subject = {c.subject: c for c in commits}
    assert by_subject["upstream adds 3 lines"].added_lines == 3
    assert by_subject["upstream adds 3 lines"].deleted_lines == 0
    assert by_subject["upstream adds 3 lines"].net_loc == 3
    assert by_subject["upstream removes 2 lines"].added_lines == 0
    assert by_subject["upstream removes 2 lines"].deleted_lines == 2
    assert by_subject["upstream removes 2 lines"].net_loc == -2

    report = _DRIFT.format_drift_report(commits)
    assert "| Total LOC delta (added / deleted / net) | +3 / -2 (+1) |" in report
    assert "| +3 (+3/-0) |" in report
    assert "| -2 (+0/-2) |" in report
