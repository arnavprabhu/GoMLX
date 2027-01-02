# SPDX-License-Identifier: Apache-2.0
"""Tests for scripts/check_release_version.py and release workflow version guards."""

from __future__ import annotations

import importlib.util
import plistlib
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_checker() -> ModuleType:
    script_path = REPO_ROOT / "scripts" / "check_release_version.py"
    spec = importlib.util.spec_from_file_location("check_release_version", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_repo(tmp_path: Path, version_content: str) -> Path:
    omlx_dir = tmp_path / "omlx"
    omlx_dir.mkdir(parents=True, exist_ok=True)
    (omlx_dir / "_version.py").write_text(version_content, encoding="utf-8")
    return tmp_path


def test_repo_passes_version_file_and_matching_tag() -> None:
    checker = _load_checker()
    version = checker.read_package_version(REPO_ROOT)
    assert checker.main(["--repo-root", str(REPO_ROOT)]) == 0
    assert checker.main(["--repo-root", str(REPO_ROOT), "--tag", f"v{version}"]) == 0
    assert checker.main(["--repo-root", str(REPO_ROOT), "--tag", version]) == 0


def test_mismatched_release_tag_fails_with_diagnostic(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    checker = _load_checker()
    repo = _make_repo(tmp_path, '__version__ = "0.8.6rc1"\n')

    rc = checker.main(["--repo-root", str(repo), "--tag", "v0.8.7"])

    assert rc == 1
    stderr = capsys.readouterr().err
    assert "v0.8.7" in stderr
    assert "0.8.6rc1" in stderr


def test_empty_release_tag_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    checker = _load_checker()
    repo = _make_repo(tmp_path, '__version__ = "0.8.6rc1"\n')

    assert checker.main(["--repo-root", str(repo), "--tag", ""]) == 1
    assert "empty" in capsys.readouterr().err

    assert checker.main(["--repo-root", str(repo), "--tag", "v"]) == 1
    assert "empty" in capsys.readouterr().err


@pytest.mark.parametrize(
    "content",
    [
        "",
        "__version__ = 123\n",
        '__version__ = ""\n',
        '__version__ = " 0.8.6 "\n',
        "__version__ = (\n",
    ],
)
def test_invalid_version_file_fails(tmp_path: Path, content: str) -> None:
    checker = _load_checker()
    repo = _make_repo(tmp_path, content)
    assert checker.main(["--repo-root", str(repo)]) == 1


def test_missing_version_file_fails(tmp_path: Path) -> None:
    checker = _load_checker()
    assert checker.main(["--repo-root", str(tmp_path)]) == 1


def test_wheel_filename_verification(tmp_path: Path) -> None:
    checker = _load_checker()
    repo = _make_repo(tmp_path, '__version__ = "0.8.6rc1"\n')
    good_wheel = tmp_path / "omlx-0.8.6rc1-cp311-cp311-macosx_15_0_arm64.whl"
    bad_wheel = tmp_path / "omlx-0.8.7-cp311-cp311-macosx_15_0_arm64.whl"
    malformed_wheel = tmp_path / "omlx-0.8.6rc1.whl"
    good_wheel.write_bytes(b"")
    bad_wheel.write_bytes(b"")
    malformed_wheel.write_bytes(b"")

    assert checker.main(["--repo-root", str(repo), "--wheel", str(good_wheel)]) == 0
    assert checker.main(["--repo-root", str(repo), "--wheel", str(bad_wheel)]) == 1
    assert (
        checker.main(["--repo-root", str(repo), "--wheel", str(malformed_wheel)]) == 1
    )
    assert (
        checker.main(
            ["--repo-root", str(repo), "--wheel", str(tmp_path / "missing.whl")]
        )
        == 1
    )


def test_info_plist_version_verification(tmp_path: Path) -> None:
    checker = _load_checker()
    repo = _make_repo(tmp_path, '__version__ = "0.8.6rc1"\n')

    good_plist = tmp_path / "good.plist"
    good_plist.write_bytes(plistlib.dumps({"CFBundleShortVersionString": "0.8.6rc1"}))

    bad_plist = tmp_path / "bad.plist"
    bad_plist.write_bytes(plistlib.dumps({"CFBundleShortVersionString": "0.8.5"}))

    missing_key_plist = tmp_path / "missing_key.plist"
    missing_key_plist.write_bytes(plistlib.dumps({"CFBundleVersion": "42"}))

    assert (
        checker.main(["--repo-root", str(repo), "--info-plist", str(good_plist)]) == 0
    )
    assert checker.main(["--repo-root", str(repo), "--info-plist", str(bad_plist)]) == 1
    assert (
        checker.main(["--repo-root", str(repo), "--info-plist", str(missing_key_plist)])
        == 1
    )
    assert (
        checker.main(
            [
                "--repo-root",
                str(repo),
                "--info-plist",
                str(tmp_path / "nonexistent.plist"),
            ]
        )
        == 1
    )


def test_release_workflows_enforce_version_parity_and_ghcr_guards() -> None:
    workflows_dir = REPO_ROOT / ".github" / "workflows"
    for name in ("build-wheels.yml", "build-dmg.yml", "release-cuda-helper.yml"):
        text = (workflows_dir / name).read_text(encoding="utf-8")
        assert "verify-version:" in text, f"{name} missing verify-version job"
        assert (
            "scripts/check_release_version.py" in text
        ), f"{name} does not invoke scripts/check_release_version.py"
        assert (
            "needs: verify-version" in text
        ), f"{name} does not gate build job on verify-version"

    for name, job_name in (
        ("build-dmg.yml", "attach-dmg-to-release"),
        ("build-wheels.yml", "attach-to-release"),
        ("release-cuda-helper.yml", "attach-digests-to-release"),
    ):
        lines = (workflows_dir / name).read_text(encoding="utf-8").splitlines()
        job_header = f"  {job_name}:"
        assert job_header in lines, f"{name} missing {job_name} job"
        start = lines.index(job_header) + 1
        job_props: list[str] = []
        for line in lines[start:]:
            if line == "    steps:" or (
                line.startswith("  ") and not line.startswith("   ")
            ):
                break
            job_props.append(line)
        assert "    if: github.event_name == 'release'" in job_props, (
            f"{name} {job_name} job must declare job-level "
            "if: github.event_name == 'release'"
        )

    cuda_text = (workflows_dir / "release-cuda-helper.yml").read_text(encoding="utf-8")
    assert "arnavprabhu" not in cuda_text
    assert "${OWNER,,}" in cuda_text
    assert (
        'docker buildx imagetools inspect "${IMAGE_NAME}:${helper_version}"'
        in cuda_text
    )
