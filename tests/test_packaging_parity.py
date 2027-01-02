# SPDX-License-Identifier: Apache-2.0
"""Tests for scripts/check_packaging_parity.py."""

from __future__ import annotations

import hashlib
import importlib.util
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_checker() -> ModuleType:
    script_path = REPO_ROOT / "scripts" / "check_packaging_parity.py"
    spec = importlib.util.spec_from_file_location("check_packaging_parity", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _copy_packaging_fixture(tmp_path: Path) -> Path:
    (tmp_path / ".github" / "workflows").mkdir(parents=True)
    (tmp_path / "packaging").mkdir(parents=True)
    (tmp_path / "omlx").mkdir(parents=True)
    shutil.copy2(REPO_ROOT / "pyproject.toml", tmp_path / "pyproject.toml")
    shutil.copy2(
        REPO_ROOT / ".github" / "workflows" / "build-wheels.yml",
        tmp_path / ".github" / "workflows" / "build-wheels.yml",
    )
    shutil.copy2(
        REPO_ROOT / ".github" / "workflows" / "build-dmg.yml",
        tmp_path / ".github" / "workflows" / "build-dmg.yml",
    )
    shutil.copy2(
        REPO_ROOT / ".github" / "workflows" / "ci.yml",
        tmp_path / ".github" / "workflows" / "ci.yml",
    )
    shutil.copy2(
        REPO_ROOT / "packaging" / "venvstacks.toml",
        tmp_path / "packaging" / "venvstacks.toml",
    )
    shutil.copy2(
        REPO_ROOT / "packaging" / "build.py",
        tmp_path / "packaging" / "build.py",
    )
    shutil.copy2(
        REPO_ROOT / "omlx" / "_version.py",
        tmp_path / "omlx" / "_version.py",
    )
    shutil.copy2(
        REPO_ROOT / "omlx" / "_torch_stub.py",
        tmp_path / "omlx" / "_torch_stub.py",
    )
    return tmp_path


def test_repo_passes_packaging_parity() -> None:
    checker = _load_checker()
    assert checker.run_checks(REPO_ROOT, offline=True) == []
    assert checker.main(["--repo-root", str(REPO_ROOT), "--offline"]) == 0


def test_fails_when_build_wheels_hardcodes_nanobind_or_mlx(tmp_path: Path) -> None:
    checker = _load_checker()
    repo = _copy_packaging_fixture(tmp_path)
    wf = repo / ".github" / "workflows" / "build-wheels.yml"
    wf.write_text(
        wf.read_text(encoding="utf-8")
        + '\n          pip install "nanobind==3.1.0" "mlx==0.32.5"\n',
        encoding="utf-8",
    )
    errors = checker.check_build_wheels_no_hardcoded_pins(repo)
    assert len(errors) == 1
    assert "hardcoded nanobind/mlx pin" in errors[0]


def test_fails_when_build_dmg_omits_build_system_requires(tmp_path: Path) -> None:
    checker = _load_checker()
    repo = _copy_packaging_fixture(tmp_path)
    wf = repo / ".github" / "workflows" / "build-dmg.yml"
    text = wf.read_text(encoding="utf-8")
    updated = text.replace("*data['build-system']['requires'], ", "")
    assert updated != text
    wf.write_text(updated, encoding="utf-8")

    errors = checker.check_build_wheels_no_hardcoded_pins(repo)
    assert errors == [
        ".github/workflows/build-dmg.yml must read [build-system].requires from pyproject.toml"
    ]


def test_fails_when_build_dmg_hardcodes_nanobind_or_mlx(tmp_path: Path) -> None:
    checker = _load_checker()
    repo = _copy_packaging_fixture(tmp_path)
    wf = repo / ".github" / "workflows" / "build-dmg.yml"
    wf.write_text(
        wf.read_text(encoding="utf-8")
        + '\n          pip install "nanobind==3.1.0" "mlx==0.32.5"\n',
        encoding="utf-8",
    )
    errors = checker.check_build_wheels_no_hardcoded_pins(repo)
    assert len(errors) == 1
    assert ".github/workflows/build-dmg.yml:" in errors[0]
    assert "hardcoded nanobind/mlx pin" in errors[0]


def test_fails_when_ci_hardcodes_uv_pin(tmp_path: Path) -> None:
    checker = _load_checker()
    repo = _copy_packaging_fixture(tmp_path)
    wf = repo / ".github" / "workflows" / "ci.yml"
    wf.write_text(
        wf.read_text(encoding="utf-8") + '\n          pip install "uv==0.13.5"\n',
        encoding="utf-8",
    )
    errors = checker.check_ci_lint_no_hardcoded_pins(repo)
    assert len(errors) == 1
    assert ".github/workflows/ci.yml:" in errors[0]
    assert "hardcoded uv pin" in errors[0]


@pytest.mark.parametrize("token", ["pyproject.toml", "dependency-groups"])
def test_fails_when_ci_omits_pyproject_or_dependency_groups(
    tmp_path: Path, token: str
) -> None:
    checker = _load_checker()
    repo = _copy_packaging_fixture(tmp_path)
    wf = repo / ".github" / "workflows" / "ci.yml"
    text = wf.read_text(encoding="utf-8")
    updated = text.replace(token, "removed-reference")
    assert updated != text
    wf.write_text(updated, encoding="utf-8")

    errors = checker.check_ci_lint_no_hardcoded_pins(repo)
    assert errors == [
        ".github/workflows/ci.yml must read [dependency-groups] from pyproject.toml"
    ]


def test_fails_when_pyproject_dev_group_omits_uv(tmp_path: Path) -> None:
    checker = _load_checker()
    repo = _copy_packaging_fixture(tmp_path)
    pyproject = repo / "pyproject.toml"
    text = pyproject.read_text(encoding="utf-8")
    updated = text.replace('    "uv==0.14.0",\n', "", 1)
    assert updated != text
    pyproject.write_text(updated, encoding="utf-8")

    errors = checker.check_ci_lint_no_hardcoded_pins(repo)
    assert errors == [
        "pyproject.toml [dependency-groups].dev must declare a uv requirement"
    ]


def test_ci_uv_pin_check_ignores_uvicorn_and_comments(tmp_path: Path) -> None:
    checker = _load_checker()
    repo = _copy_packaging_fixture(tmp_path)
    wf = repo / ".github" / "workflows" / "ci.yml"
    wf.write_text(
        wf.read_text(encoding="utf-8")
        + '\n          # "uv==0.13.5"\n          echo "uvicorn==0.23.0"\n',
        encoding="utf-8",
    )
    assert checker.check_ci_lint_no_hardcoded_pins(repo) == []


def test_fails_when_mlx_audio_commits_diverge(tmp_path: Path) -> None:
    checker = _load_checker()
    repo = _copy_packaging_fixture(tmp_path)
    pyproject = repo / "pyproject.toml"
    text = pyproject.read_text(encoding="utf-8")
    updated = text.replace(
        "mlx-audio[tts,stt,sts] @ git+https://github.com/Neywa-Labs/mlx-audio@1157775c1999654b1ebde41ed03d88108e23f88b",
        "mlx-audio[tts,stt,sts] @ git+https://github.com/Neywa-Labs/mlx-audio@0000000000000000000000000000000000000000",
        1,
    )
    assert updated != text
    pyproject.write_text(updated, encoding="utf-8")

    errors = checker.check_mlx_audio_parity(repo)
    assert any("diverge" in err for err in errors)


def test_fails_when_build_py_hardcodes_mlx_audio_git(tmp_path: Path) -> None:
    checker = _load_checker()
    repo = _copy_packaging_fixture(tmp_path)
    build_py = repo / "packaging" / "build.py"
    build_py.write_text(
        build_py.read_text(encoding="utf-8")
        + '\n_MLX_AUDIO_GIT = "git+https://github.com/Neywa-Labs/mlx-audio@deadbeef"\n',
        encoding="utf-8",
    )
    errors = checker.check_mlx_audio_parity(repo)
    assert any("_MLX_AUDIO_GIT" in err for err in errors)


def test_fails_when_venvstacks_template_cannot_render(tmp_path: Path) -> None:
    checker = _load_checker()
    repo = _copy_packaging_fixture(tmp_path)
    template = repo / "packaging" / "venvstacks.toml"
    template.write_text(
        template.read_text(encoding="utf-8").replace(
            'name = "mlx-base"\nruntime = "cpython-3.11"\n# Populated by _generate_venvstacks_toml() — do not hand-edit.\nrequirements = []',
            'name = "mlx-base"\nruntime = "cpython-3.11"\nrequirements = ["hardcoded==1.0"]',
        ),
        encoding="utf-8",
    )
    errors = checker.check_venvstacks_rendering(repo)
    assert any("_generate_venvstacks_toml()" in err for err in errors)


def test_exclude_newer_resolution_invokes_uv_without_git_urls(tmp_path: Path) -> None:
    checker = _load_checker()
    repo = _copy_packaging_fixture(tmp_path)
    captured: dict[str, object] = {}

    def fake_runner(
        cmd: list[str], env: dict[str, str]
    ) -> subprocess.CompletedProcess[str]:
        captured["cmd"] = list(cmd)
        captured["env"] = dict(env)
        captured["reqs"] = Path(cmd[-1]).read_text(encoding="utf-8").splitlines()
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    errors = checker.check_exclude_newer_resolution(
        repo, offline=False, runner=fake_runner
    )
    assert errors == []

    cmd = captured["cmd"]
    assert isinstance(cmd, list)
    assert cmd[1:6] == ["pip", "compile", "--no-config", "--quiet", "--python-platform"]
    assert cmd[6] == "aarch64-apple-darwin"
    assert cmd[7:9] == ["--python-version", "3.11"]
    assert cmd[9] == "--exclude-newer"
    assert cmd[10] == "2026-12-19T00:00:00Z"

    env = captured["env"]
    assert isinstance(env, dict)
    assert env["MACOSX_DEPLOYMENT_TARGET"] == "15.0"

    reqs = captured["reqs"]
    assert isinstance(reqs, list)
    assert "mlx==0.33.0" in reqs
    assert "ddgs==9.16.1" in reqs
    assert "wsproto==1.3.2" in reqs
    assert "zeroconf==0.154.1" in reqs
    assert not any("git+https://" in req for req in reqs)


def test_fails_when_exclude_newer_cutoff_is_stale(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    checker = _load_checker()
    repo = _copy_packaging_fixture(tmp_path)
    template = repo / "packaging" / "venvstacks.toml"
    stale_cutoff = "2026-04-23T00:00:00Z"
    template.write_text(
        template.read_text(encoding="utf-8").replace(
            'exclude-newer = "2026-12-19T00:00:00Z"',
            f'exclude-newer = "{stale_cutoff}"',
        ),
        encoding="utf-8",
    )

    uv_stderr = (
        "error: No solution found when resolving dependencies\n"
        "  cause: Because there is no version of ddgs==9.16.1 and you require ddgs==9.16.1, "
        "we can conclude that your requirements are unsatisfiable.\n"
        f"hint: `ddgs` was filtered by `exclude-newer` to only include packages uploaded before {stale_cutoff}."
    )

    def failing_runner(
        cmd: list[str], env: dict[str, str]
    ) -> subprocess.CompletedProcess[str]:
        assert stale_cutoff in cmd
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr=uv_stderr)

    monkeypatch.setattr(checker, "_run_uv_compile", failing_runner)
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/uv")

    exit_code = checker.main(["--repo-root", str(repo)])
    assert exit_code == 1
    captured_err = capsys.readouterr().err
    assert stale_cutoff in captured_err
    assert "packaging/venvstacks.toml" in captured_err
    assert "pyproject.toml" in captured_err
    assert "ddgs==9.16.1" in captured_err


def test_fails_when_exclude_newer_is_invalid_even_offline(tmp_path: Path) -> None:
    checker = _load_checker()
    repo = _copy_packaging_fixture(tmp_path)
    template = repo / "packaging" / "venvstacks.toml"
    template.write_text(
        template.read_text(encoding="utf-8").replace(
            'exclude-newer = "2026-12-19T00:00:00Z"',
            'exclude-newer = "not-a-date"',
        ),
        encoding="utf-8",
    )
    errors = checker.run_checks(repo, offline=True)
    assert len(errors) == 1
    assert "[tool.uv].exclude-newer" in errors[0]


def test_fails_when_uv_is_missing_in_online_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checker = _load_checker()
    repo = _copy_packaging_fixture(tmp_path)
    monkeypatch.setattr(shutil, "which", lambda name: None)
    errors = checker.check_exclude_newer_resolution(repo, offline=False)
    assert len(errors) == 1
    assert "uv executable not found" in errors[0]
    assert "--offline" in errors[0]


def _load_build_module(repo_root: Path) -> ModuleType:
    build_py = repo_root / "packaging" / "build.py"
    spec = importlib.util.spec_from_file_location("_test_packaging_build", build_py)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_wheel(wheel_path: Path, files: dict[str, bytes]) -> None:
    with zipfile.ZipFile(wheel_path, "w") as zf:
        for rel_path, content in files.items():
            zf.writestr(rel_path, content)


def _populate_valid_site_packages(
    site_packages: Path,
    xgrammar_version: str,
    tvm_ffi_version: str,
) -> None:
    site_packages.mkdir(parents=True, exist_ok=True)
    for pkg in ("mlx_audio", "paroquant", "xgrammar", "tvm_ffi", "en_core_web_sm"):
        pkg_dir = site_packages / pkg
        pkg_dir.mkdir(parents=True, exist_ok=True)
        (pkg_dir / "__init__.py").write_text(f'__pkg__ = "{pkg}"\n', encoding="utf-8")
    sentinel = (
        site_packages
        / f"_omlx_xgrammar_{xgrammar_version}_tvmffi_{tvm_ffi_version}.installed"
    )
    sentinel.write_text(
        f"xgrammar=={xgrammar_version}\napache-tvm-ffi=={tvm_ffi_version}\n",
        encoding="utf-8",
    )


def test_fails_when_build_py_hardcodes_grammar_pins(tmp_path: Path) -> None:
    checker = _load_checker()
    repo = _copy_packaging_fixture(tmp_path)
    build_py = repo / "packaging" / "build.py"
    build_py.write_text(
        build_py.read_text(encoding="utf-8") + '\n_XGRAMMAR_VERSION = "0.2.9"\n',
        encoding="utf-8",
    )
    errors = checker.check_grammar_pin_parity(repo)
    assert any("_XGRAMMAR_VERSION" in err for err in errors)


def test_fails_when_grammar_pins_diverge_from_torch_stub(tmp_path: Path) -> None:
    checker = _load_checker()
    repo = _copy_packaging_fixture(tmp_path)
    pyproject = repo / "pyproject.toml"
    text = pyproject.read_text(encoding="utf-8")
    updated = text.replace('"xgrammar==0.2.9"', '"xgrammar==0.2.10"', 1)
    assert updated != text
    pyproject.write_text(updated, encoding="utf-8")

    errors = checker.check_grammar_pin_parity(repo)
    assert any("xgrammar pin mismatch" in err for err in errors)


def test_build_py_imports_without_omlx_on_sys_path(tmp_path: Path) -> None:
    build_mod = _load_build_module(REPO_ROOT)
    expected_xgrammar = build_mod._XGRAMMAR_VERSION
    expected_tvm_ffi = build_mod._TVM_FFI_VERSION

    code = (
        "import importlib.util, sys; "
        "assert 'omlx' not in sys.modules; "
        f"spec = importlib.util.spec_from_file_location('b', {str(REPO_ROOT / 'packaging' / 'build.py')!r}); "
        "mod = importlib.util.module_from_spec(spec); "
        "spec.loader.exec_module(mod); "
        "print(mod._XGRAMMAR_VERSION, mod._TVM_FFI_VERSION)"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-c", code],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == f"{expected_xgrammar} {expected_tvm_ffi}"


@pytest.mark.parametrize(
    ("old_pin", "new_pin"),
    [
        ('"xgrammar==0.2.9"', '"xgrammar>=0.2.9"'),
        ('"apache-tvm-ffi==0.1.11"', '"apache-tvm-ffi==0.1.*"'),
        ('"apache-tvm-ffi==0.1.11",', ""),
    ],
)
def test_read_grammar_pins_rejects_missing_or_non_exact_pin(
    tmp_path: Path,
    old_pin: str,
    new_pin: str,
) -> None:
    repo = _copy_packaging_fixture(tmp_path)
    pyproject = repo / "pyproject.toml"
    text = pyproject.read_text(encoding="utf-8")
    updated = text.replace(old_pin, new_pin, 1)
    assert updated != text
    pyproject.write_text(updated, encoding="utf-8")

    with pytest.raises(RuntimeError):
        _load_build_module(repo)


@pytest.mark.parametrize(
    "installer_name",
    [
        "_install_mlx_audio",
        "_install_paroquant",
        "_install_xgrammar",
        "_install_spacy_model",
    ],
)
def test_installers_raise_when_site_packages_missing(
    tmp_path: Path,
    installer_name: str,
) -> None:
    repo = _copy_packaging_fixture(tmp_path / "repo")
    build_mod = _load_build_module(repo)
    installer = getattr(build_mod, installer_name)

    with pytest.raises(RuntimeError, match="site-packages not found"):
        installer(tmp_path / "empty_export")


def test_install_xgrammar_raises_on_zero_byte_init_and_writes_no_sentinel(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = _copy_packaging_fixture(tmp_path / "repo")
    build_mod = _load_build_module(repo)
    export_dir = tmp_path / "export"
    fw_site = export_dir / "framework-mlx-base" / "lib" / "python3.11" / "site-packages"
    fw_site.mkdir(parents=True)

    def fake_run_cmd(
        cmd: list[str], cwd: Path | None = None, check: bool = True
    ) -> None:
        dest = Path(cmd[cmd.index("--dest") + 1])
        _write_wheel(
            dest / "xgrammar-0.2.9-py3-none-any.whl", {"xgrammar/__init__.py": b""}
        )
        _write_wheel(
            dest / "apache_tvm_ffi-0.1.11-py3-none-any.whl",
            {"tvm_ffi/__init__.py": b"__version__ = '0.1.11'\n"},
        )

    monkeypatch.setattr(build_mod, "run_cmd", fake_run_cmd)

    with pytest.raises(RuntimeError, match="xgrammar install incomplete"):
        build_mod._install_xgrammar(export_dir)

    assert list(fw_site.glob("_omlx_xgrammar_*.installed*")) == []


@pytest.mark.parametrize(
    ("installer_name", "dir_flag"),
    [
        ("_install_mlx_audio", "--wheel-dir"),
        ("_install_paroquant", "--wheel-dir"),
        ("_install_xgrammar", "--dest"),
    ],
)
def test_installers_raise_on_zero_wheels(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    installer_name: str,
    dir_flag: str,
) -> None:
    repo = _copy_packaging_fixture(tmp_path / "repo")
    build_mod = _load_build_module(repo)
    export_dir = tmp_path / "export"
    (export_dir / "framework-mlx-base" / "lib" / "python3.11" / "site-packages").mkdir(
        parents=True
    )

    def fake_run_cmd(
        cmd: list[str], cwd: Path | None = None, check: bool = True
    ) -> None:
        assert dir_flag in cmd

    monkeypatch.setattr(build_mod, "run_cmd", fake_run_cmd)

    with pytest.raises(RuntimeError, match="zero wheels"):
        getattr(build_mod, installer_name)(export_dir)


@pytest.mark.parametrize(
    ("installer_name", "pkg_name"),
    [
        ("_install_mlx_audio", "mlx_audio"),
        ("_install_paroquant", "paroquant"),
    ],
)
def test_wheel_installers_raise_on_empty_extracted_package(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    installer_name: str,
    pkg_name: str,
) -> None:
    repo = _copy_packaging_fixture(tmp_path / "repo")
    build_mod = _load_build_module(repo)
    export_dir = tmp_path / "export"
    (export_dir / "framework-mlx-base" / "lib" / "python3.11" / "site-packages").mkdir(
        parents=True
    )

    def fake_run_cmd(
        cmd: list[str], cwd: Path | None = None, check: bool = True
    ) -> None:
        wheel_dir = Path(cmd[cmd.index("--wheel-dir") + 1])
        _write_wheel(
            wheel_dir / f"{pkg_name}-0.1.0-py3-none-any.whl",
            {f"{pkg_name}/__init__.py": b""},
        )

    monkeypatch.setattr(build_mod, "run_cmd", fake_run_cmd)

    with pytest.raises(RuntimeError, match=f"{pkg_name} install incomplete"):
        getattr(build_mod, installer_name)(export_dir)


def test_install_spacy_model_raises_on_empty_extracted_package(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import urllib.request

    repo = _copy_packaging_fixture(tmp_path / "repo")
    build_mod = _load_build_module(repo)
    export_dir = tmp_path / "export"
    (export_dir / "framework-mlx-base" / "lib" / "python3.11" / "site-packages").mkdir(
        parents=True
    )

    corrupt_whl = tmp_path / "en_core_web_sm-3.8.0-py3-none-any.whl"
    _write_wheel(corrupt_whl, {"en_core_web_sm/__init__.py": b""})
    digest = hashlib.sha256(corrupt_whl.read_bytes()).hexdigest()
    monkeypatch.setattr(build_mod, "_SPACY_MODEL_SHA256", digest)

    def fake_urlretrieve(url: str, filename: Path) -> tuple[Path, None]:
        shutil.copy2(corrupt_whl, filename)
        return filename, None

    monkeypatch.setattr(urllib.request, "urlretrieve", fake_urlretrieve)

    with pytest.raises(RuntimeError, match="en_core_web_sm install incomplete"):
        build_mod._install_spacy_model(export_dir)


def test_verify_bundle_passes_for_app_and_site_packages(tmp_path: Path) -> None:
    build_mod = _load_build_module(REPO_ROOT)

    app_dir = tmp_path / "oMLX.app"
    app_site = (
        app_dir
        / "Contents"
        / "Resources"
        / "Python"
        / "framework-mlx-base"
        / "lib"
        / "python3.11"
        / "site-packages"
    )
    _populate_valid_site_packages(
        app_site,
        build_mod._XGRAMMAR_VERSION,
        build_mod._TVM_FFI_VERSION,
    )

    assert build_mod.verify_bundle(app_dir) == []
    assert build_mod.verify_bundle(app_site) == []

    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "packaging" / "build.py"),
            "--verify-bundle",
            str(app_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0


@pytest.mark.parametrize(
    "break_kind",
    [
        "missing_mlx_audio",
        "missing_paroquant",
        "missing_xgrammar",
        "missing_tvm_ffi",
        "missing_en_core_web_sm",
        "empty_xgrammar_init",
        "missing_sentinel",
        "wrong_sentinel_content",
        "surviving_torch",
    ],
)
def test_verify_bundle_fails_on_incomplete_or_contaminated_bundle(
    tmp_path: Path,
    break_kind: str,
) -> None:
    build_mod = _load_build_module(REPO_ROOT)
    site_packages = tmp_path / "site-packages"
    _populate_valid_site_packages(
        site_packages,
        build_mod._XGRAMMAR_VERSION,
        build_mod._TVM_FFI_VERSION,
    )

    sentinel = (
        site_packages
        / f"_omlx_xgrammar_{build_mod._XGRAMMAR_VERSION}_tvmffi_{build_mod._TVM_FFI_VERSION}.installed"
    )
    if break_kind.startswith("missing_") and break_kind != "missing_sentinel":
        shutil.rmtree(site_packages / break_kind.removeprefix("missing_"))
    elif break_kind == "empty_xgrammar_init":
        (site_packages / "xgrammar" / "__init__.py").write_bytes(b"")
    elif break_kind == "missing_sentinel":
        sentinel.unlink()
    elif break_kind == "wrong_sentinel_content":
        sentinel.write_text("xgrammar==0.0.0\n", encoding="utf-8")
    elif break_kind == "surviving_torch":
        (site_packages / "torch").mkdir()

    errors = build_mod.verify_bundle(site_packages)
    assert errors

    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "packaging" / "build.py"),
            "--verify-bundle",
            str(site_packages),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
