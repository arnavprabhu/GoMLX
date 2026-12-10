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
from hypothesis import given, settings
from hypothesis import strategies as st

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


def test_governance_policy_exclusion_and_adaptation_rules(tmp_path: Path) -> None:
    policy = _GUARDRAILS.load_policy(_POLICY_PATH)

    assert policy.excluded_upstream_paths == (
        "omlx/custom_kernels/trellis/**",
        "omlx/oqh/trellis.py",
        "apps/omlx-cuda-helper/omlx_cuda_helper/trellis*.py",
    )

    expected_excluded_shas = {
        "58f6304d",
        "1179a5a5",
        "19338430",
        "d9ee525c",
        "337b3d96",
        "2797855e",
        "9e339e05",
        "11abaca8",
    }
    assert set(policy.excluded_upstream_commits.keys()) == expected_excluded_shas
    assert all(reason.strip() for reason in policy.excluded_upstream_commits.values())

    expected_adapted = {
        "d2bd8298": ("d8fa4aa5", 9),
        "c9450a3d": ("ba63b9a5", 65),
        "d045cbd5": ("512ecb51", 83),
        "6d1dfbbd": ("1a901b67", 108),
        "3d6b3621": ("1a901b67", 108),
        "87ac7e8d": ("742b8f96", 109),
        "f7d853bf": ("742b8f96", 109),
        "0ee97dfd": ("524d3d01", 110),
        "8d24377b": ("524d3d01", 110),
        "7b47c975": ("524d3d01", 110),
        "856eca72": ("14c54110", 111),
        "c8268827": ("14c54110", 111),
        "2ba5ead8": ("14c54110", 111),
        "2684c252": ("14c54110", 111),
    }
    assert {
        sha: (record.local_commit, record.pr)
        for sha, record in policy.adapted_upstream_commits.items()
    } == expected_adapted

    legacy_policy_path = tmp_path / "legacy_policy.json"
    legacy_policy_path.write_text(
        json.dumps(
            {
                "production_roots": ["omlx"],
                "deleted_files_denylist": [],
                "legacy_omlx_flags": [],
                "protected_capabilities": {},
            }
        ),
        encoding="utf-8",
    )
    legacy_policy = _GUARDRAILS.load_policy(legacy_policy_path)
    assert legacy_policy.excluded_upstream_paths == ()
    assert legacy_policy.excluded_upstream_commits == {}
    assert legacy_policy.adapted_upstream_commits == {}


def test_upstream_drift_excludes_unlisted_trellis_paths(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path, {"README.md": "base\n", "omlx/oq.py": "OQ = 1\n"})
    _git(repo, "checkout", "-b", "upstream-main")

    trellis_kernel = repo / "omlx/custom_kernels/trellis/new_kernel.py"
    trellis_kernel.parent.mkdir(parents=True, exist_ok=True)
    trellis_kernel.write_text("KERNEL = 1\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "upstream adds trellis kernel")

    trellis_oqh = repo / "omlx/oqh/trellis.py"
    trellis_oqh.parent.mkdir(parents=True, exist_ok=True)
    trellis_oqh.write_text("TRELLIS = 1\n", encoding="utf-8")
    (repo / "omlx/oq.py").write_text("OQ = 2\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "upstream touches oqh trellis and oq.py")

    cuda_trellis = repo / "apps/omlx-cuda-helper/omlx_cuda_helper/trellis_helper.py"
    cuda_trellis.parent.mkdir(parents=True, exist_ok=True)
    cuda_trellis.write_text("HELPER = 1\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "upstream touches cuda helper trellis")

    _git(repo, "checkout", "main")

    policy = _GUARDRAILS.load_policy(_POLICY_PATH)
    commits = _DRIFT.collect_upstream_drift(
        repo,
        policy,
        local_ref="HEAD",
        upstream_ref="upstream-main",
    )

    assert len(commits) == 3
    for commit in commits:
        assert commit.category == "excluded"
        assert commit.denylist_hits == []
        assert commit.protected_hits == []
        assert commit.excluded_paths

    report = _DRIFT.format_drift_report(commits)
    assert "| Actionable commits | 0 |" in report
    assert "| Excluded commits | 3 |" in report
    assert "| Adapted commits | 0 |" in report
    assert "### Protected Capability Overlaps" not in report
    assert "No actionable upstream commits found." in report
    assert "### Excluded Upstream Commits" in report
    assert "`omlx/custom_kernels/trellis/new_kernel.py`" in report
    assert "`omlx/oqh/trellis.py`" in report


def test_upstream_drift_precedence_and_sha_prefix_matching(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path, {"README.md": "base\n", "omlx/oq.py": "OQ = 1\n"})
    _git(repo, "checkout", "-b", "upstream-main")

    vendored_rel = (
        "omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/"
        "mlx_vlm/models/qwen4_exp/config.py"
    )
    vendored_path = repo / vendored_rel
    vendored_path.parent.mkdir(parents=True, exist_ok=True)
    vendored_path.write_text("CONFIG = True\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "upstream touches denylisted vendored file")
    adapted_sha = _git(repo, "rev-parse", "HEAD")

    (repo / "omlx/oq.py").write_text("OQ = 2\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "upstream touches protected oq.py")
    excluded_sha = _git(repo, "rev-parse", "HEAD")

    (repo / "README.md").write_text("base\nactionable\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "upstream actionable readme change")

    _git(repo, "checkout", "main")

    base_policy = _GUARDRAILS.load_policy(_POLICY_PATH)
    policy = _GUARDRAILS.Policy(
        production_roots=base_policy.production_roots,
        deleted_files_denylist=base_policy.deleted_files_denylist,
        legacy_flags=base_policy.legacy_flags,
        protected_capabilities=base_policy.protected_capabilities,
        excluded_upstream_paths=base_policy.excluded_upstream_paths,
        excluded_upstream_commits={
            excluded_sha[:8].upper(): "excluded by SHA prefix",
            adapted_sha[:8]: "adapted must take precedence over excluded",
        },
        adapted_upstream_commits={
            adapted_sha[:8].upper(): _GUARDRAILS.AdaptedCommit(
                local_commit="512ecb51",
                pr=83,
            )
        },
    )

    commits = _DRIFT.collect_upstream_drift(
        repo,
        policy,
        local_ref="HEAD",
        upstream_ref="upstream-main",
    )
    by_subject = {c.subject: c for c in commits}

    adapted_commit = by_subject["upstream touches denylisted vendored file"]
    assert adapted_commit.category == "adapted"
    assert adapted_commit.denylist_hits == []
    assert adapted_commit.protected_hits == []
    assert adapted_commit.adapted == _GUARDRAILS.AdaptedCommit(
        local_commit="512ecb51", pr=83
    )

    excluded_commit = by_subject["upstream touches protected oq.py"]
    assert excluded_commit.category == "excluded"
    assert excluded_commit.denylist_hits == []
    assert excluded_commit.protected_hits == []
    assert excluded_commit.exclusion_reason == "excluded by SHA prefix"

    actionable_commit = by_subject["upstream actionable readme change"]
    assert actionable_commit.category == "actionable"

    report = _DRIFT.format_drift_report(commits)
    assert "| Unmerged commits | 3 |" in report
    assert "| Actionable commits | 1 |" in report
    assert "| Excluded commits | 1 |" in report
    assert "| Adapted commits | 1 |" in report
    assert (
        "| Commits colliding with deleted vendored/denylisted paths (`cf7d927d`) | 0 |"
        in report
    )
    assert "### Deleted-File Denylist Collisions" not in report
    assert "### Protected Capability Overlaps" not in report
    assert "### Excluded Upstream Commits" in report
    assert "excluded by SHA prefix" in report
    assert "### Adapted Upstream Commits" in report
    assert "`512ecb51`" in report
    assert "| #83 |" in report


_SAMPLE_PATHS = (
    "README.md",
    "omlx/server.py",
    "omlx/oq.py",
    "omlx/admin/routes.py",
    "omlx/custom_kernels/trellis/new_kernel.py",
    "omlx/oqh/trellis.py",
    "apps/omlx-cuda-helper/omlx_cuda_helper/trellis_search.py",
    "omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/config.py",
)

_HEX_SHA_STRATEGY = st.text(alphabet="0123456789abcdef", min_size=40, max_size=40)


@settings(max_examples=50, deadline=None)
@given(
    commits_spec=st.lists(
        st.tuples(
            _HEX_SHA_STRATEGY,
            st.lists(st.sampled_from(_SAMPLE_PATHS), min_size=1, max_size=4),
            st.booleans(),
            st.booleans(),
        ),
        min_size=0,
        max_size=15,
        unique_by=lambda item: item[0][:8],
    )
)
def test_upstream_drift_partitioning_property(
    commits_spec: list[tuple[str, list[str], bool, bool]],
) -> None:
    base_policy = _GUARDRAILS.load_policy(_POLICY_PATH)
    adapted_map: dict[str, object] = {}
    excluded_map: dict[str, str] = {}
    for idx, (sha, _files, mark_adapted, mark_excluded) in enumerate(commits_spec):
        if mark_adapted:
            adapted_map[sha[:8]] = _GUARDRAILS.AdaptedCommit(
                local_commit=f"{idx:08x}",
                pr=100 + idx,
            )
        if mark_excluded:
            excluded_map[sha[:8]] = "synthetic exclusion"

    policy = _GUARDRAILS.Policy(
        production_roots=base_policy.production_roots,
        deleted_files_denylist=base_policy.deleted_files_denylist,
        legacy_flags=base_policy.legacy_flags,
        protected_capabilities=base_policy.protected_capabilities,
        excluded_upstream_paths=base_policy.excluded_upstream_paths,
        excluded_upstream_commits=excluded_map,
        adapted_upstream_commits=adapted_map,
    )

    classified = [
        _DRIFT.classify_upstream_commit(
            sha=sha,
            short_sha=sha[:8],
            date="2026-12-10",
            subject=f"commit {idx}",
            files=files,
            policy=policy,
        )
        for idx, (sha, files, _mark_adapted, _mark_excluded) in enumerate(commits_spec)
    ]

    valid_buckets = {"actionable", "excluded", "adapted"}
    bucket_counts = {"actionable": 0, "excluded": 0, "adapted": 0}
    for (_sha, files, mark_adapted, mark_excluded), commit in zip(
        commits_spec, classified, strict=True
    ):
        assert commit.category in valid_buckets
        bucket_counts[commit.category] += 1

        path_excluded = any(
            _GUARDRAILS.match_capability_pattern(rel, pat)
            for rel in files
            for pat in policy.excluded_upstream_paths
        )
        if mark_adapted:
            assert commit.category == "adapted"
            assert commit.denylist_hits == []
            assert commit.protected_hits == []
        elif mark_excluded or path_excluded:
            assert commit.category == "excluded"
            assert commit.denylist_hits == []
            assert commit.protected_hits == []
        else:
            assert commit.category == "actionable"

    assert sum(bucket_counts.values()) == len(commits_spec)

    report = _DRIFT.format_drift_report(classified)
    assert f"| Unmerged commits | {len(commits_spec)} |" in report
    assert f"| Actionable commits | {bucket_counts['actionable']} |" in report
    assert f"| Excluded commits | {bucket_counts['excluded']} |" in report
    assert f"| Adapted commits | {bucket_counts['adapted']} |" in report
