# SPDX-License-Identifier: Apache-2.0
"""Regression tests for the Homebrew formula and its release automation.

The release workflow must update only the formula's top-level source URL and
checksum. Resource blocks have independent checksums that must survive version
bumps (issues #2151 and #2173).

macOS 27 betas broke `brew install omlx` in several ways (issue #2110):

- dyld now requires the LC_SYMTAB string pool in Mach-O libraries to be
  8-byte aligned, so prebuilt Rust wheels (e.g. tokenizers) fail dlopen.
- The beta `strip` binary corrupts dynamic offsets in Mach-O libraries
  (llvm/llvm-project#203678), so Cargo/maturin release stripping and
  Homebrew's post-install clean pass must be kept away from the dylibs.
- CMake's default Python discovery can pick a newer unlinked system
  Python instead of the formula's venv when building custom kernels.
- The custom-kernel verification ran from the build directory, where the
  raw omlx/ source tree shadows the installed package.
- Later pip steps (mlx-audio, python-multipart) ran without --no-binary,
  so a prebuilt wheel could clobber a source-built package, and pip's
  wheel cache could resurrect a dylib built before the strip guards.

The formula and workflow use Ruby and shell syntax, so these are text-level
assertions that the guards stay present.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
FORMULA_PATH = REPO_ROOT / "Formula" / "omlx.rb"
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "update-formula.yml"
BUILD_WHEELS_WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "build-wheels.yml"
CI_WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "ci.yml"
UPDATER_SCRIPT_PATH = REPO_ROOT / ".github" / "scripts" / "update_formula.py"

MACOS_27_GUARD = 'MacOS.version >= "27"'
SPACY_MODEL_SHA256 = "1932429db727d4bff3deed6b34cfc05df17794f4a52eeb26cf8928f7c1a0fb85"
VALID_SHA256 = "a" * 64


@pytest.fixture(scope="module")
def formula() -> str:
    return FORMULA_PATH.read_text()


@pytest.fixture(scope="module")
def formula_update_workflow() -> str:
    return WORKFLOW_PATH.read_text()


def _run_updater(
    formula_copy: Path,
    *,
    repo: str = "arnavprabhu/GoMLX",
    tag: str = "v1.2.3",
    sha256: str = VALID_SHA256,
) -> subprocess.CompletedProcess[str]:
    env = {
        **os.environ,
        "GITHUB_REPOSITORY": repo,
        "RELEASE_TAG": tag,
        "FORMULA_SHA256": sha256,
    }
    return subprocess.run(
        [sys.executable, str(UPDATER_SCRIPT_PATH), str(formula_copy)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


class TestFormulaReleaseUpdate:
    def test_source_sha_update_is_scoped_to_top_level(self, formula, tmp_path):
        """Release bumps must update only top-level url/sha256 and preserve resource blocks."""
        formula_copy = tmp_path / "omlx.rb"
        formula_copy.write_text(formula, encoding="utf-8")

        result = _run_updater(formula_copy, repo="arnavprabhu/GoMLX", tag="v1.2.3", sha256=VALID_SHA256)
        assert result.returncode == 0, result.stderr

        updated_lines = formula_copy.read_text(encoding="utf-8").splitlines()
        original_lines = formula.splitlines()
        assert len(updated_lines) == len(original_lines)
        assert updated_lines[3] == '  url "https://github.com/arnavprabhu/GoMLX/archive/refs/tags/v1.2.3.tar.gz"'
        assert updated_lines[4] == f'  sha256 "{VALID_SHA256}"'
        assert updated_lines[:3] == original_lines[:3]
        assert updated_lines[5:] == original_lines[5:]

    def test_updater_handles_sed_special_chars_in_tag_safely(self, formula, tmp_path):
        """Tags with sed delimiters/backreferences must not corrupt the formula."""
        formula_copy = tmp_path / "omlx.rb"
        formula_copy.write_text(formula, encoding="utf-8")

        result = _run_updater(formula_copy, tag="v1.2.3|rc1&test", sha256=VALID_SHA256)
        assert result.returncode == 0, result.stderr

        updated_lines = formula_copy.read_text(encoding="utf-8").splitlines()
        assert (
            updated_lines[3]
            == '  url "https://github.com/arnavprabhu/GoMLX/archive/refs/tags/v1.2.3|rc1&test.tar.gz"'
        )
        assert updated_lines[4] == f'  sha256 "{VALID_SHA256}"'

    @pytest.mark.parametrize(
        ("repo", "tag", "sha256"),
        [
            ("arnavprabhu/GoMLX", "v1.2.3", "not-a-sha"),
            ("arnavprabhu/GoMLX", "v1.2.3", "A" * 64),
            ("arnavprabhu/GoMLX", 'v1.2.3"', VALID_SHA256),
            ("arnavprabhu/GoMLX", "v1.2.3\ninjected", VALID_SHA256),
            ('arnavprabhu/GoMLX"', "v1.2.3", VALID_SHA256),
            ("arnavprabhu/GoMLX\nbad", "v1.2.3", VALID_SHA256),
        ],
    )
    def test_updater_rejects_invalid_inputs_without_modifying_formula(
        self, formula, tmp_path, repo, tag, sha256
    ):
        formula_copy = tmp_path / "omlx.rb"
        formula_copy.write_text(formula, encoding="utf-8")

        result = _run_updater(formula_copy, repo=repo, tag=tag, sha256=sha256)
        assert result.returncode != 0
        assert formula_copy.read_text(encoding="utf-8") == formula

    def test_updater_fails_if_top_level_fields_missing(self, tmp_path):
        formula_copy = tmp_path / "omlx.rb"
        broken = 'class Omlx < Formula\n  license "Apache-2.0"\nend\n'
        formula_copy.write_text(broken, encoding="utf-8")

        result = _run_updater(formula_copy)
        assert result.returncode != 0
        assert formula_copy.read_text(encoding="utf-8") == broken

    def test_release_workflows_scope_permissions_and_avoid_run_interpolation(
        self, formula_update_workflow
    ):
        assert "\npermissions:\n  contents: read\n" in formula_update_workflow
        assert (
            "    permissions:\n      contents: write\n      pull-requests: write\n"
            in formula_update_workflow
        )
        assert (
            "\nconcurrency:\n  group: update-formula\n  cancel-in-progress: false\n"
            in formula_update_workflow
        )

        update_idx = formula_update_workflow.index(
            "python3 .github/scripts/update_formula.py Formula/omlx.rb"
        )
        syntax_idx = formula_update_workflow.index("ruby -c Formula/omlx.rb")
        push_idx = formula_update_workflow.index("git push ")
        pr_create_idx = formula_update_workflow.index("gh pr create ")
        assert update_idx < syntax_idx < push_idx < pr_create_idx

        assert (
            'branch="chore/formula-bump-${FORMULA_VERSION}"' in formula_update_workflow
        )
        assert "git push\n" not in formula_update_workflow
        assert "--base main" in formula_update_workflow

        for path in (WORKFLOW_PATH, BUILD_WHEELS_WORKFLOW_PATH):
            lines = path.read_text(encoding="utf-8").splitlines()
            in_run = False
            run_indent = 0
            for line in lines:
                stripped = line.lstrip()
                indent = len(line) - len(stripped)
                if in_run and stripped and indent <= run_indent:
                    in_run = False
                if stripped.startswith("run:"):
                    value = stripped[len("run:") :].strip()
                    assert "${{" not in value, f"expression in run: in {path.name}: {line}"
                    if value.startswith(("|", ">")):
                        in_run = True
                        run_indent = indent
                elif in_run:
                    assert "${{" not in line, f"expression in run: block in {path.name}: {line}"

    def test_ci_workflow_validates_formula_syntax(self):
        ci_workflow = CI_WORKFLOW_PATH.read_text(encoding="utf-8")
        assert "run: ruby -c Formula/omlx.rb" in ci_workflow

    def test_formula_passes_ruby_syntax_check(self):
        ruby = shutil.which("ruby")
        if ruby is None:
            pytest.skip("ruby is not installed")
        result = subprocess.run(
            [ruby, "-c", str(FORMULA_PATH)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr or result.stdout

    def test_spacy_model_checksum_is_independent(self, formula):
        """The bundled spaCy wheel checksum must survive source version bumps."""
        resource_start = formula.index('resource "en-core-web-sm" do')
        resource_end = formula.index("\n  end", resource_start)
        resource_block = formula[resource_start:resource_end]

        assert f'sha256 "{SPACY_MODEL_SHA256}"' in resource_block


class TestFormulaSourceUrl:
    def test_source_tarball_is_a_published_release_with_matching_checksum(
        self, formula
    ):
        """The packaged url/sha256 pair must name a tarball that exists.

        GoMLX has no release tag yet, so a GoMLX tarball URL (e.g. for
        upstream tag v0.8.6rc1) returns 404 and must not be paired with
        upstream's sha256. Until the update-formula workflow publishes a
        real GoMLX tag, keep origin/main's working upstream tarball while
        homepage/head still point at GoMLX.
        """
        assert '  homepage "https://github.com/arnavprabhu/GoMLX"' in formula
        assert (
            '  head "https://github.com/arnavprabhu/GoMLX.git", branch: "main"'
            in formula
        )
        assert (
            '  url "https://github.com/jundot/omlx/archive/refs/tags/v0.8.6rc1.tar.gz"'
            in formula
        )
        assert (
            '  sha256 "29cdb943e36971bf6db9680c9b4ce5fe6d83325dcf5bc946644c641e131f30a6"'
            in formula
        )
        assert "arnavprabhu/GoMLX/archive/refs/tags/v0.8.6rc1.tar.gz" not in formula


class TestFormulaService:
    def test_service_runs_as_interactive_process(self, formula):
        service_start = formula.index("  service do")
        service_block = formula[service_start : formula.index("\n  end", service_start)]

        assert "process_type :interactive" in service_block


class TestMacOS27Workarounds:
    def test_tokenizers_built_from_source_on_macos_27(self, formula):
        """Rust wheels with 4-byte-aligned LINKEDIT must be rebuilt natively."""
        assert MACOS_27_GUARD in formula
        assert 'no_binary += ",tokenizers"' in formula

    def test_base_no_binary_list_unconditional(self, formula):
        """Older macOS keeps the existing source-build list unchanged."""
        assert 'no_binary = "cohere_melody,pydantic-core,rpds-py,tiktoken"' in formula
        assert '"--no-binary", no_binary' in formula

    def test_release_stripping_disabled_on_macos_27(self, formula):
        """The beta strip binary corrupts dylibs; Cargo/maturin must not strip."""
        assert 'ENV["CARGO_PROFILE_RELEASE_STRIP"] = "false"' in formula
        assert 'ENV["MATURIN_STRIP"] = "false"' in formula

    def test_homebrew_clean_pass_skipped_on_macos_27(self, formula):
        """Homebrew's clean pass also runs strip over the venv's dylibs."""
        assert "on_macos do" in formula
        assert f'skip_clean "libexec" if {MACOS_27_GUARD}' in formula

    def test_pip_cache_bypassed_on_macos_27(self, formula):
        """Pip reuses locally built wheels even under --no-binary, so a
        wheel cached before the strip guards existed stays corrupted."""
        assert 'pip_flags << "--no-cache-dir"' in formula


class TestSharedPipFlags:
    def test_shared_pip_install_array(self, formula):
        """All pip steps must share the --no-binary/--no-cache-dir flags."""
        assert (
            'pip_install = [libexec/"bin/pip", "install", *pip_flags,'
            ' "--no-binary", no_binary]' in formula
        )
        assert "system(*pip_install, install_spec)" in formula

    def test_audio_extra_is_the_only_mlx_audio_source(self, formula):
        """spaCy for the model check comes only from omlx's [audio] extra, and a
        separate mlx-audio resource pins a second revision that drifts (#4942).
        [cluster] comes along for zeroconf, which finds NVIDIA prefill helpers."""
        assert '"audio,cluster,grammar" : "audio,cluster"' in formula
        assert 'install_spec = "#{buildpath}[#{extras}]"' in formula
        assert 'resource "mlx-audio"' not in formula

    def test_no_bare_pip_install_besides_spacy_wheel(self, formula):
        """The only direct pip invocation is the --no-deps local spaCy model
        wheel; any new bare `pip install` would bypass the shared flags."""
        assert formula.count('bin/pip", "install"') == 2
        assert 'system libexec/"bin/pip", "install", "--no-deps"' in formula


class TestCustomKernelBuild:
    def test_formula_covers_every_native_kernel_package(self, formula):
        """The formula on main also builds the current release tarball, so it
        reads the package list from the installed oMLX instead of a copy."""
        assert "CUSTOM_KERNELS" not in formula
        assert 'glob("*/csrc")' in formula
        assert "from omlx.custom_kernels import native_kernel_status" in formula

    def test_cmake_pinned_to_venv_python(self, formula):
        """CMake must not discover a stray system Python for kernel builds."""
        assert "-DPython_EXECUTABLE=#{libexec}/bin/python" in formula

    def test_kernel_verification_not_shadowed_by_buildpath(self, formula):
        """Import check must run outside buildpath's raw omlx/ source tree."""
        assert "Dir.chdir(libexec)" in formula

    def test_metal_toolchain_checked_before_kernel_build(self, formula):
        block = formula.index('if build.with?("custom-kernel")')
        guard = formula.index('quiet_system("/usr/bin/xcrun", "metal", "--version")', block)
        assert guard < formula.index('ENV["OMLX_WITH_CUSTOM_KERNEL"]', block)

    def test_metal_guard_executes_the_compiler(self, formula):
        """`xcrun -f metal` succeeds whenever the shim exists, which it does even
        when the Metal toolchain behind it cannot run, so it cannot be the guard."""
        assert 'quiet_system("/usr/bin/xcrun", "-f", "metal")' not in formula
