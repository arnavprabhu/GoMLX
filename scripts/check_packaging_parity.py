#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify packaging pin parity and venvstacks template rendering."""

from __future__ import annotations

import argparse
import ast
import importlib.util
import io
import re
import sys
import tempfile
import tomllib
from contextlib import redirect_stdout
from pathlib import Path
from types import ModuleType

_HARDCODED_WHEEL_PIN_RE = re.compile(
    r"""(?:^|[\s"'=])(?:nanobind|mlx)\s*(?:==|>=|<=|~=|!=|>|<)"""
)
_MLX_AUDIO_GIT_ASSIGN_RE = re.compile(r"^\s*_MLX_AUDIO_GIT\s*=", re.MULTILINE)
_GIT_URL_RE = re.compile(r"@\s*(git\+https://\S+)")
_GRAMMAR_PIN_NAMES = frozenset({"_XGRAMMAR_VERSION", "_TVM_FFI_VERSION"})


def _extract_mlx_audio_urls(reqs: list[str]) -> list[str]:
    urls: list[str] = []
    for req in reqs:
        pkg = req.split("@", 1)[0].split(";", 1)[0]
        pkg = re.split(r"[<>=!~]", pkg, maxsplit=1)[0].strip()
        pkg = pkg.split("[", 1)[0].lower()
        if pkg != "mlx-audio":
            continue
        match = _GIT_URL_RE.search(req)
        if match:
            urls.append(match.group(1).strip())
    return urls


def check_mlx_audio_parity(repo_root: Path) -> list[str]:
    """Verify pyproject.toml sections share one mlx-audio commit and build.py has no hardcoded pin."""
    errors: list[str] = []
    pyproject_path = repo_root / "pyproject.toml"
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))

    project = data.get("project", {})
    project_deps = list(project.get("dependencies", []))
    audio_deps = list(project.get("optional-dependencies", {}).get("audio", []))

    project_urls = _extract_mlx_audio_urls(project_deps)
    audio_urls = _extract_mlx_audio_urls(audio_deps)

    if len(project_urls) != 1:
        errors.append(
            f"pyproject.toml [project].dependencies must declare exactly one mlx-audio git URL, found {project_urls!r}"
        )
    if len(audio_urls) != 1:
        errors.append(
            "pyproject.toml [project.optional-dependencies].audio must declare exactly one "
            f"mlx-audio git URL, found {audio_urls!r}"
        )
    if (
        len(project_urls) == 1
        and len(audio_urls) == 1
        and project_urls[0] != audio_urls[0]
    ):
        errors.append(
            "pyproject.toml mlx-audio git URLs diverge between [project].dependencies "
            f"({project_urls[0]}) and [project.optional-dependencies].audio ({audio_urls[0]})"
        )

    build_py = repo_root / "packaging" / "build.py"
    if _MLX_AUDIO_GIT_ASSIGN_RE.search(build_py.read_text(encoding="utf-8")):
        errors.append(
            "packaging/build.py must not hardcode _MLX_AUDIO_GIT; derive it from pyproject.toml"
        )

    return errors


def check_build_wheels_no_hardcoded_pins(repo_root: Path) -> list[str]:
    """Verify build-wheels.yml and build-dmg.yml read [build-system].requires without hardcoded pins."""
    errors: list[str] = []
    for workflow_name in ("build-wheels.yml", "build-dmg.yml"):
        workflow_rel = f".github/workflows/{workflow_name}"
        workflow_path = repo_root / workflow_rel
        lines = workflow_path.read_text(encoding="utf-8").splitlines()

        for lineno, line in enumerate(lines, start=1):
            code = line.split("#", 1)[0]
            if _HARDCODED_WHEEL_PIN_RE.search(code):
                errors.append(
                    f"{workflow_rel}:{lineno}: hardcoded nanobind/mlx pin is not allowed: {line.strip()}"
                )

        content = "\n".join(lines)
        if "build-system" not in content or "pyproject.toml" not in content:
            errors.append(
                f"{workflow_rel} must read [build-system].requires from pyproject.toml"
            )

    return errors


def _load_packaging_build(repo_root: Path) -> ModuleType:
    build_py = repo_root / "packaging" / "build.py"
    spec = importlib.util.spec_from_file_location("_omlx_packaging_build", build_py)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module spec from {build_py}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_venvstacks_rendering(repo_root: Path) -> list[str]:
    """Verify packaging/build.py renders _venvstacks_resolved.toml cleanly."""
    errors: list[str] = []
    try:
        build_mod = _load_packaging_build(repo_root)
    except Exception as exc:
        return [f"failed to load packaging/build.py: {exc}"]

    try:
        resolved_url = build_mod._mlx_audio_git_url()
        if not isinstance(resolved_url, str) or not resolved_url.startswith(
            "git+https://"
        ):
            errors.append(
                f"packaging/build.py:_mlx_audio_git_url() returned invalid URL: {resolved_url!r}"
            )
    except Exception as exc:
        errors.append(f"packaging/build.py:_mlx_audio_git_url() failed: {exc}")

    with tempfile.TemporaryDirectory() as tmp_dir:
        out_path = Path(tmp_dir) / "_venvstacks_resolved.toml"
        try:
            with redirect_stdout(io.StringIO()):
                rendered_path = build_mod._generate_venvstacks_toml(out_path=out_path)
        except SystemExit as exc:
            return [
                *errors,
                f"packaging/build.py:_generate_venvstacks_toml() exited with code {exc.code}",
            ]
        except Exception as exc:
            return [
                *errors,
                f"packaging/build.py:_generate_venvstacks_toml() failed: {exc}",
            ]

        try:
            rendered = tomllib.loads(rendered_path.read_text(encoding="utf-8"))
        except Exception as exc:
            return [
                *errors,
                f"rendered _venvstacks_resolved.toml is not valid TOML: {exc}",
            ]

        frameworks = rendered.get("frameworks", [])
        mlx_base = next(
            (fw for fw in frameworks if fw.get("name") == "mlx-base"),
            None,
        )
        if mlx_base is None:
            errors.append(
                "rendered _venvstacks_resolved.toml is missing framework 'mlx-base'"
            )
        elif not mlx_base.get("requirements"):
            errors.append(
                "rendered _venvstacks_resolved.toml has empty mlx-base requirements"
            )

    return errors


def _target_names(node: ast.AST) -> set[str]:
    if isinstance(node, ast.Name):
        return {node.id}
    if isinstance(node, (ast.Tuple, ast.List)):
        names: set[str] = set()
        for elt in node.elts:
            names.update(_target_names(elt))
        return names
    return set()


def _is_hardcoded_string_expr(node: ast.AST | None) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return True
    if isinstance(node, (ast.Tuple, ast.List)):
        return any(
            isinstance(elt, ast.Constant) and isinstance(elt.value, str)
            for elt in node.elts
        )
    return False


def _read_torch_stub_targets(repo_root: Path) -> tuple[str, str]:
    stub_path = repo_root / "omlx" / "_torch_stub.py"
    tree = ast.parse(stub_path.read_text(encoding="utf-8"), filename=str(stub_path))
    found: dict[str, tuple[str, ...]] = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Name):
            continue
        if target.id in ("_TARGET_XGRAMMAR_VERSIONS", "_TARGET_TVM_FFI_VERSIONS"):
            value = ast.literal_eval(node.value)
            if (
                not isinstance(value, tuple)
                or not value
                or not all(isinstance(v, str) for v in value)
            ):
                raise RuntimeError(
                    f"omlx/_torch_stub.py:{node.lineno}: {target.id} must be a non-empty tuple of strings"
                )
            found[target.id] = value
    missing = [
        name
        for name in ("_TARGET_XGRAMMAR_VERSIONS", "_TARGET_TVM_FFI_VERSIONS")
        if name not in found
    ]
    if missing:
        raise RuntimeError(
            f"omlx/_torch_stub.py is missing target version constants: {missing}"
        )
    return found["_TARGET_XGRAMMAR_VERSIONS"][0], found["_TARGET_TVM_FFI_VERSIONS"][0]


def check_grammar_pin_parity(repo_root: Path) -> list[str]:
    """Verify packaging/build.py derives grammar pins from pyproject.toml and matches _torch_stub.py."""
    errors: list[str] = []
    build_py = repo_root / "packaging" / "build.py"
    tree = ast.parse(build_py.read_text(encoding="utf-8"), filename=str(build_py))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            assigned = set()
            for target in node.targets:
                assigned.update(_target_names(target))
            matched = sorted(assigned & _GRAMMAR_PIN_NAMES)
            if matched and _is_hardcoded_string_expr(node.value):
                errors.append(
                    f"packaging/build.py:{node.lineno}: must not hardcode "
                    f"{', '.join(matched)}; derive grammar pins from pyproject.toml"
                )
        elif isinstance(node, ast.AnnAssign):
            matched = sorted(_target_names(node.target) & _GRAMMAR_PIN_NAMES)
            if matched and _is_hardcoded_string_expr(node.value):
                errors.append(
                    f"packaging/build.py:{node.lineno}: must not hardcode "
                    f"{', '.join(matched)}; derive grammar pins from pyproject.toml"
                )

    try:
        stub_xgrammar, stub_tvm_ffi = _read_torch_stub_targets(repo_root)
    except Exception as exc:
        return [*errors, str(exc)]

    try:
        build_mod = _load_packaging_build(repo_root)
    except Exception as exc:
        return [*errors, f"failed to load packaging/build.py: {exc}"]

    build_xgrammar = getattr(build_mod, "_XGRAMMAR_VERSION", None)
    build_tvm_ffi = getattr(build_mod, "_TVM_FFI_VERSION", None)
    if build_xgrammar != stub_xgrammar:
        errors.append(
            f"xgrammar pin mismatch: packaging/build.py resolved {build_xgrammar!r} "
            f"from pyproject.toml, but omlx/_torch_stub.py targets {stub_xgrammar!r}"
        )
    if build_tvm_ffi != stub_tvm_ffi:
        errors.append(
            f"apache-tvm-ffi pin mismatch: packaging/build.py resolved {build_tvm_ffi!r} "
            f"from pyproject.toml, but omlx/_torch_stub.py targets {stub_tvm_ffi!r}"
        )

    return errors


def run_checks(repo_root: Path) -> list[str]:
    """Run all packaging parity checks and return a list of error messages."""
    errors: list[str] = []
    errors.extend(check_mlx_audio_parity(repo_root))
    errors.extend(check_build_wheels_no_hardcoded_pins(repo_root))
    errors.extend(check_grammar_pin_parity(repo_root))
    errors.extend(check_venvstacks_rendering(repo_root))
    return errors


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for packaging parity checks."""
    parser = argparse.ArgumentParser(
        description="Verify packaging pin parity and venvstacks template rendering."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root directory.",
    )
    args = parser.parse_args(argv)
    errors = run_checks(args.repo_root.resolve())
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print("Packaging parity checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
