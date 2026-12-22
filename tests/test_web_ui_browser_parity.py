# SPDX-License-Identifier: Apache-2.0
"""Verify that all web UI integration tests are covered by CI and Makefile."""

from __future__ import annotations

import ast
import re
import shlex
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
WEB_TESTS_REL = Path("apps/omlx-web/tests")


def _is_integration_marker(node: ast.AST) -> bool:
    if isinstance(node, ast.Call):
        node = node.func
    if isinstance(node, ast.Attribute) and node.attr == "integration":
        value = node.value
        if isinstance(value, ast.Attribute) and value.attr == "mark":
            return True
        if isinstance(value, ast.Name) and value.id == "mark":
            return True
    return False


def _expr_contains_integration_marker(node: ast.AST) -> bool:
    if _is_integration_marker(node):
        return True
    if isinstance(node, (ast.List, ast.Tuple)):
        return any(_expr_contains_integration_marker(elt) for elt in node.elts)
    return False


def _file_has_integration_marker(path: Path) -> bool:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if any(_is_integration_marker(dec) for dec in node.decorator_list):
                return True
        elif (
            isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "pytestmark"
                for target in node.targets
            )
            and _expr_contains_integration_marker(node.value)
        ):
            return True
    return False


def _discover_web_integration_test_files(repo_root: Path) -> list[Path]:
    tests_dir = repo_root / WEB_TESTS_REL
    found: list[Path] = []
    for path in sorted(tests_dir.rglob("test_*.py")):
        if _file_has_integration_marker(path):
            found.append(path.relative_to(repo_root))
    return found


def _extract_pytest_targets_from_command(cmd_text: str) -> list[Path]:
    joined = re.sub(r"\\\n[ \t]*", " ", cmd_text)
    targets: list[Path] = []
    for line in joined.splitlines():
        if "pytest" not in line:
            continue
        for token in shlex.split(line):
            if token.startswith(f"{WEB_TESTS_REL.as_posix()}/") or (
                token == WEB_TESTS_REL.as_posix()
            ):
                targets.append(Path(token))
    return targets


def _extract_ci_web_browser_targets(ci_yml_path: Path) -> list[Path]:
    lines = ci_yml_path.read_text(encoding="utf-8").splitlines()
    step_idx: int | None = None
    for idx, line in enumerate(lines):
        if "Run web UI Playwright browser tests" in line:
            step_idx = idx
            break
    if step_idx is None:
        raise AssertionError(
            "Could not find 'Run web UI Playwright browser tests' step in ci.yml"
        )

    run_idx: int | None = None
    run_indent = 0
    for idx in range(step_idx + 1, len(lines)):
        stripped = lines[idx].lstrip(" ")
        if stripped.startswith("run:"):
            run_idx = idx
            run_indent = len(lines[idx]) - len(stripped)
            break
    if run_idx is None:
        raise AssertionError(
            "Could not find run block for 'Run web UI Playwright browser tests' in ci.yml"
        )

    block_lines: list[str] = []
    for line in lines[run_idx + 1 :]:
        if not line.strip():
            block_lines.append("")
            continue
        indent = len(line) - len(line.lstrip(" "))
        if indent <= run_indent:
            break
        block_lines.append(line)

    targets = _extract_pytest_targets_from_command("\n".join(block_lines))
    if not targets:
        raise AssertionError("No web UI pytest targets found in ci.yml")
    return targets


def _extract_makefile_web_browser_targets(makefile_path: Path) -> list[Path]:
    lines = makefile_path.read_text(encoding="utf-8").splitlines()
    target_idx: int | None = None
    for idx, line in enumerate(lines):
        if re.match(r"^test-web-browser\s*:", line):
            target_idx = idx
            break
    if target_idx is None:
        raise AssertionError("Could not find 'test-web-browser' target in Makefile")

    recipe_lines: list[str] = []
    for line in lines[target_idx + 1 :]:
        if line.startswith("\t"):
            recipe_lines.append(line[1:])
        elif not line.strip():
            continue
        else:
            break

    targets = _extract_pytest_targets_from_command("\n".join(recipe_lines))
    if not targets:
        raise AssertionError("No web UI pytest targets found in Makefile")
    return targets


def _is_covered(test_file: Path, targets: list[Path]) -> bool:
    for target in targets:
        if test_file == target or test_file.is_relative_to(target):
            return True
    return False


def check_web_ui_browser_parity(repo_root: Path) -> list[str]:
    """Return parity error messages for web UI integration test wiring."""
    errors: list[str] = []
    ci_yml = repo_root / ".github" / "workflows" / "ci.yml"
    makefile = repo_root / "Makefile"

    integration_files = _discover_web_integration_test_files(repo_root)
    if not integration_files:
        return ["No @pytest.mark.integration tests found under apps/omlx-web/tests/"]

    ci_targets = _extract_ci_web_browser_targets(ci_yml)
    makefile_targets = _extract_makefile_web_browser_targets(makefile)

    if ci_targets != makefile_targets:
        errors.append(
            "web-ui-browser targets differ between ci.yml "
            f"({[p.as_posix() for p in ci_targets]}) and Makefile "
            f"({[p.as_posix() for p in makefile_targets]})"
        )

    for source, targets in (("ci.yml", ci_targets), ("Makefile", makefile_targets)):
        for target in targets:
            if not (repo_root / target).exists():
                errors.append(f"{source} references missing path: {target.as_posix()}")
        for test_file in integration_files:
            if not _is_covered(test_file, targets):
                errors.append(
                    f"{test_file.as_posix()} has @pytest.mark.integration "
                    f"but is not covered by {source}"
                )

    return errors


def _copy_minimal_repo(tmp_path: Path) -> Path:
    (tmp_path / ".github" / "workflows").mkdir(parents=True)
    shutil.copy2(
        REPO_ROOT / ".github" / "workflows" / "ci.yml",
        tmp_path / ".github" / "workflows" / "ci.yml",
    )
    shutil.copy2(REPO_ROOT / "Makefile", tmp_path / "Makefile")

    for rel in _discover_web_integration_test_files(REPO_ROOT):
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(
            "import pytest\n\n@pytest.mark.integration\ndef test_stub():\n    pass\n",
            encoding="utf-8",
        )
    return tmp_path


def test_repo_web_ui_browser_parity() -> None:
    errors = check_web_ui_browser_parity(REPO_ROOT)
    assert errors == [], "\n".join(errors)


def test_fails_when_integration_test_missing_from_ci_and_makefile(
    tmp_path: Path,
) -> None:
    repo = _copy_minimal_repo(tmp_path)
    extra = repo / WEB_TESTS_REL / "test_unwired_browser.py"
    extra.write_text(
        "import pytest\n\n@pytest.mark.integration\ndef test_new():\n    pass\n",
        encoding="utf-8",
    )

    errors = check_web_ui_browser_parity(repo)
    assert any("test_unwired_browser.py" in e and "ci.yml" in e for e in errors)
    assert any("test_unwired_browser.py" in e and "Makefile" in e for e in errors)


def test_fails_when_ci_omits_ui_directory(tmp_path: Path) -> None:
    repo = _copy_minimal_repo(tmp_path)
    ci_yml = repo / ".github" / "workflows" / "ci.yml"
    text = ci_yml.read_text(encoding="utf-8")
    updated = text.replace(
        "apps/omlx-web/tests/ui\n",
        "apps/omlx-web/tests/ui/test_target_size_and_reflow.py\n",
        1,
    )
    assert updated != text
    ci_yml.write_text(updated, encoding="utf-8")

    errors = check_web_ui_browser_parity(repo)
    assert any("test_contrast_axe.py" in e and "ci.yml" in e for e in errors)
    assert any("differ between ci.yml" in e for e in errors)


def test_fails_when_makefile_omits_ui_directory(tmp_path: Path) -> None:
    repo = _copy_minimal_repo(tmp_path)
    makefile = repo / "Makefile"
    text = makefile.read_text(encoding="utf-8")
    updated = text.replace(
        "apps/omlx-web/tests/ui\n",
        "apps/omlx-web/tests/ui/test_target_size_and_reflow.py\n",
        1,
    )
    assert updated != text
    makefile.write_text(updated, encoding="utf-8")

    errors = check_web_ui_browser_parity(repo)
    assert any("test_contrast_axe.py" in e and "Makefile" in e for e in errors)
    assert any("differ between ci.yml" in e for e in errors)


def test_auto_discovers_new_integration_test_under_ui_dir(tmp_path: Path) -> None:
    repo = _copy_minimal_repo(tmp_path)
    new_ui_test = repo / WEB_TESTS_REL / "ui" / "test_new_wcag_suite.py"
    new_ui_test.write_text(
        "import pytest\n\n@pytest.mark.integration\ndef test_wcag():\n    pass\n",
        encoding="utf-8",
    )

    assert check_web_ui_browser_parity(repo) == []
