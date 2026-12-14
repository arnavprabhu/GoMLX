#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify packaging pin parity and venvstacks template rendering."""

from __future__ import annotations

import argparse
import importlib.util
import io
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import Callable
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path
from types import ModuleType

_HARDCODED_WHEEL_PIN_RE = re.compile(
    r"""(?:^|[\s"'=])(?:nanobind|mlx)\s*(?:==|>=|<=|~=|!=|>|<)"""
)
_MLX_AUDIO_GIT_ASSIGN_RE = re.compile(r"^\s*_MLX_AUDIO_GIT\s*=", re.MULTILINE)
_GIT_URL_RE = re.compile(r"@\s*(git\+https://\S+)")
_PYTHON_VERSION_RE = re.compile(r"(\d+\.\d+)")
_MACOS_ARM64_UV_PLATFORM = "aarch64-apple-darwin"
_MACOS_DEPLOYMENT_TARGET = "15.0"

UvRunner = Callable[[list[str], dict[str, str]], subprocess.CompletedProcess[str]]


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
    """Verify build-wheels.yml reads [build-system].requires instead of hardcoding nanobind or mlx."""
    errors: list[str] = []
    workflow_path = repo_root / ".github" / "workflows" / "build-wheels.yml"
    lines = workflow_path.read_text(encoding="utf-8").splitlines()

    for lineno, line in enumerate(lines, start=1):
        code = line.split("#", 1)[0]
        if _HARDCODED_WHEEL_PIN_RE.search(code):
            errors.append(
                f".github/workflows/build-wheels.yml:{lineno}: hardcoded nanobind/mlx pin is not allowed: {line.strip()}"
            )

    content = "\n".join(lines)
    if "build-system" not in content or "pyproject.toml" not in content:
        errors.append(
            ".github/workflows/build-wheels.yml must read [build-system].requires from pyproject.toml"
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


def _render_venvstacks_toml(
    repo_root: Path,
) -> tuple[dict[str, object] | None, list[str], ModuleType | None]:
    try:
        build_mod = _load_packaging_build(repo_root)
    except Exception as exc:
        return None, [f"failed to load packaging/build.py: {exc}"], None

    with tempfile.TemporaryDirectory() as tmp_dir:
        out_path = Path(tmp_dir) / "_venvstacks_resolved.toml"
        try:
            with redirect_stdout(io.StringIO()):
                rendered_path = build_mod._generate_venvstacks_toml(out_path=out_path)
        except SystemExit as exc:
            return (
                None,
                [
                    f"packaging/build.py:_generate_venvstacks_toml() exited with code {exc.code}"
                ],
                build_mod,
            )
        except Exception as exc:
            return (
                None,
                [f"packaging/build.py:_generate_venvstacks_toml() failed: {exc}"],
                build_mod,
            )

        try:
            rendered = tomllib.loads(rendered_path.read_text(encoding="utf-8"))
        except Exception as exc:
            return (
                None,
                [f"rendered _venvstacks_resolved.toml is not valid TOML: {exc}"],
                build_mod,
            )

    return rendered, [], build_mod


def _find_mlx_base_framework(rendered: dict[str, object]) -> dict[str, object] | None:
    frameworks = rendered.get("frameworks")
    if not isinstance(frameworks, list):
        return None
    for fw in frameworks:
        if isinstance(fw, dict) and fw.get("name") == "mlx-base":
            return fw
    return None


def _extract_python_version(rendered: dict[str, object], runtime_name: str) -> str:
    runtimes = rendered.get("runtimes")
    if isinstance(runtimes, list):
        for rt in runtimes:
            if not isinstance(rt, dict) or rt.get("name") != runtime_name:
                continue
            impl = rt.get("python_implementation")
            if isinstance(impl, str):
                match = _PYTHON_VERSION_RE.search(impl)
                if match:
                    return match.group(1)
    match = _PYTHON_VERSION_RE.search(runtime_name)
    if match:
        return match.group(1)
    return "3.11"


def _is_valid_iso_timestamp(value: str) -> bool:
    try:
        datetime.fromisoformat(value)
    except ValueError:
        return False
    return True


def _run_uv_compile(
    cmd: list[str], env: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )


def check_venvstacks_rendering(repo_root: Path) -> list[str]:
    """Verify packaging/build.py renders _venvstacks_resolved.toml cleanly."""
    rendered, render_errors, build_mod = _render_venvstacks_toml(repo_root)
    errors: list[str] = []

    if build_mod is not None:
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

    if render_errors or rendered is None:
        return [*errors, *render_errors]

    mlx_base = _find_mlx_base_framework(rendered)
    if mlx_base is None:
        errors.append(
            "rendered _venvstacks_resolved.toml is missing framework 'mlx-base'"
        )
    elif not mlx_base.get("requirements"):
        errors.append(
            "rendered _venvstacks_resolved.toml has empty mlx-base requirements"
        )

    return errors


def check_exclude_newer_resolution(
    repo_root: Path,
    *,
    offline: bool = False,
    runner: UvRunner | None = None,
) -> list[str]:
    """Verify mlx-base PyPI requirements resolve under [tool.uv].exclude-newer."""
    rendered, render_errors, _ = _render_venvstacks_toml(repo_root)
    if render_errors or rendered is None:
        return render_errors

    tool_section = rendered.get("tool")
    uv_section = tool_section.get("uv") if isinstance(tool_section, dict) else None
    exclude_newer = (
        uv_section.get("exclude-newer") if isinstance(uv_section, dict) else None
    )
    if (
        not isinstance(exclude_newer, str)
        or not exclude_newer.strip()
        or not _is_valid_iso_timestamp(exclude_newer.strip())
    ):
        return [
            "packaging/venvstacks.toml must set a valid ISO-8601 [tool.uv].exclude-newer "
            f"timestamp, found {exclude_newer!r}"
        ]
    cutoff = exclude_newer.strip()

    mlx_base = _find_mlx_base_framework(rendered)
    if mlx_base is None:
        return ["rendered _venvstacks_resolved.toml is missing framework 'mlx-base'"]

    raw_reqs = mlx_base.get("requirements")
    if not isinstance(raw_reqs, list) or not all(isinstance(r, str) for r in raw_reqs):
        return ["rendered _venvstacks_resolved.toml has invalid mlx-base requirements"]

    pypi_reqs = [req for req in raw_reqs if not _GIT_URL_RE.search(req)]
    if not pypi_reqs:
        return [
            "rendered _venvstacks_resolved.toml has no PyPI requirements in mlx-base"
        ]

    if offline:
        return []

    uv_bin = shutil.which("uv")
    if uv_bin is None:
        if runner is None:
            return [
                "uv executable not found on PATH; install uv to run exclude-newer "
                "resolution checks (or pass --offline to skip live resolution)"
            ]
        uv_bin = "uv"

    runtime_val = mlx_base.get("runtime")
    runtime_name = runtime_val if isinstance(runtime_val, str) else "cpython-3.11"
    python_version = _extract_python_version(rendered, runtime_name)

    with tempfile.TemporaryDirectory() as tmp_dir:
        req_file = Path(tmp_dir) / "mlx-base-requirements.in"
        req_file.write_text("\n".join(pypi_reqs) + "\n", encoding="utf-8")
        cmd = [
            uv_bin,
            "pip",
            "compile",
            "--no-config",
            "--quiet",
            "--python-platform",
            _MACOS_ARM64_UV_PLATFORM,
            "--python-version",
            python_version,
            "--exclude-newer",
            cutoff,
            str(req_file),
        ]
        env = {**os.environ, "MACOSX_DEPLOYMENT_TARGET": _MACOS_DEPLOYMENT_TARGET}
        exec_runner = runner if runner is not None else _run_uv_compile
        result = exec_runner(cmd, env)

    if result.returncode != 0:
        detail = (
            result.stderr.strip()
            or result.stdout.strip()
            or f"uv pip compile exited with code {result.returncode}"
        )
        return [
            f"mlx-base PyPI requirements failed to resolve for macosx_arm64 Python "
            f"{python_version} under [tool.uv].exclude-newer = {cutoff!r}. "
            "Advance [tool.uv].exclude-newer in packaging/venvstacks.toml or adjust "
            f"the conflicting pin in pyproject.toml.\n{detail}"
        ]

    return []


def run_checks(repo_root: Path, *, offline: bool = False) -> list[str]:
    """Run all packaging parity checks and return a list of error messages."""
    errors: list[str] = []
    errors.extend(check_mlx_audio_parity(repo_root))
    errors.extend(check_build_wheels_no_hardcoded_pins(repo_root))
    render_errors = check_venvstacks_rendering(repo_root)
    errors.extend(render_errors)
    if not render_errors:
        errors.extend(check_exclude_newer_resolution(repo_root, offline=offline))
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
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Skip live uv pip compile resolution checks; validate parity, rendering, and cutoff syntax only.",
    )
    args = parser.parse_args(argv)
    errors = run_checks(args.repo_root.resolve(), offline=args.offline)
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print("Packaging parity checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
