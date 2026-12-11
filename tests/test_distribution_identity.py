# SPDX-License-Identifier: Apache-2.0
"""Regression guardrails for GoMLX distribution identity and fork-safe updates.

Verifies that user-facing install guides, Homebrew formula, CLI banner, web UI,
community routing, and macOS updater/About files point to arnavprabhu/GoMLX and
never reintroduce upstream jundot/omlx install/update targets or upstream signing
Team ID PSK5Q5T46L outside explicit attribution sections.
"""

from __future__ import annotations

import plistlib
import re
from pathlib import Path

from omlx._distribution import (
    DEFAULT_REPO_SLUG,
    HOMEBREW_HEAD_INSTALL_COMMAND,
    HOMEBREW_INSTALL_COMMAND,
    HOMEBREW_KERNEL_INSTALL_COMMAND,
    HOMEBREW_KERNEL_REINSTALL_COMMAND,
    PRODUCT_NAME,
    RELEASE_REPO_ENV_VAR,
    REPO_URL,
    github_releases_api_url,
    github_repo_slug,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

# Match upstream repo slug jundot/omlx without matching the Docker Hub image
# jundot/omlx-cuda-helper.
UPSTREAM_REPO_RE = re.compile(r"jundot/omlx(?![-\w])", re.IGNORECASE)
UPSTREAM_TEAM_ID_RE = re.compile(r"PSK5Q5T46L")

USER_FACING_FILES = [
    "README.md",
    "README.zh.md",
    "README.ja.md",
    "README.ko.md",
    "README.it.md",
    "README.fr.md",
    "SECURITY.md",
    "packaging/README.md",
    "Formula/omlx.rb",
    "omlx/cli.py",
    "omlx/custom_kernels/__init__.py",
    "omlx/admin/routes.py",
    "omlx/admin/hf_uploader.py",
    ".github/ISSUE_TEMPLATE/config.yml",
    ".github/ISSUE_TEMPLATE/bug_report.yml",
    ".github/scripts/triage.js",
]

USER_FACING_GLOBS = [
    "apps/omlx-web/omlx_web/templates/**/*.html",
    "apps/omlx-web/omlx_web/static/js/**/*.js",
    "apps/omlx-mac/Sources/**/*.swift",
    "apps/omlx-mac/Resources/Info.plist",
]


def _strip_allowed_attribution(rel_path: str, text: str) -> str:
    """Remove explicit upstream attribution sections that must keep jundot/omlx."""
    if rel_path == "README.md":
        lines = text.splitlines()
        kept: list[str] = []
        in_acknowledgments = False
        for idx, line in enumerate(lines, start=1):
            if line.strip() in {"## Acknowledgments", "## License & Acknowledgments"}:
                in_acknowledgments = True
            if in_acknowledgments:
                continue
            # Top hero description, forked-from badge, and explicit credit callout.
            if idx <= 35:
                continue
            kept.append(line)
        return "\n".join(kept)

    if rel_path in {
        "README.zh.md",
        "README.ja.md",
        "README.ko.md",
        "README.it.md",
        "README.fr.md",
    }:
        # Localized READMEs carry the upstream fork attribution in the top banner.
        lines = text.splitlines()
        return "\n".join(lines[10:])

    if rel_path == "apps/omlx-mac/Sources/AppView/Screens/AboutScreen.swift":
        marker = "// MARK: - Credits"
        idx = text.find(marker)
        return text[:idx] if idx != -1 else text

    if rel_path == "Formula/omlx.rb":
        # Preserve historical upstream issue reference comments (e.g. `# jundot/omlx#1005.`).
        # Only exception: the published upstream v0.8.6rc1 tarball url, kept
        # until a GoMLX release tag exists (a GoMLX tarball url would 404).
        return "\n".join(
            line
            for line in text.splitlines()
            if not line.lstrip().startswith("#")
            and line
            != '  url "https://github.com/jundot/omlx/archive/refs/tags/v0.8.6rc1.tar.gz"'
        )

    return text


def find_forbidden_upstream_references(rel_path: str, text: str) -> list[str]:
    """Return forbidden upstream repo or Team ID matches for a given file."""
    violations: list[str] = []
    if UPSTREAM_TEAM_ID_RE.search(text):
        violations.append(f"{rel_path}: forbidden upstream Team ID PSK5Q5T46L")

    scannable = _strip_allowed_attribution(rel_path, text)
    for line_no, line in enumerate(scannable.splitlines(), start=1):
        if UPSTREAM_REPO_RE.search(line):
            violations.append(
                f"{rel_path}:{line_no}: forbidden jundot/omlx -> {line.strip()}"
            )
    return violations


def _collect_target_files() -> list[Path]:
    paths: list[Path] = []
    for rel in USER_FACING_FILES:
        path = REPO_ROOT / rel
        assert path.is_file(), f"Expected tracked file missing: {rel}"
        paths.append(path)
    for pattern in USER_FACING_GLOBS:
        paths.extend(sorted(REPO_ROOT.glob(pattern)))
    return paths


class TestDistributionMetadata:
    def test_default_constants(self):
        assert PRODUCT_NAME == "GoMLX"
        assert DEFAULT_REPO_SLUG == "arnavprabhu/GoMLX"
        assert REPO_URL == "https://github.com/arnavprabhu/GoMLX"
        assert HOMEBREW_INSTALL_COMMAND == "brew install arnavprabhu/GoMLX/omlx"
        assert (
            HOMEBREW_HEAD_INSTALL_COMMAND
            == "brew install --HEAD arnavprabhu/GoMLX/omlx"
        )
        assert (
            HOMEBREW_KERNEL_INSTALL_COMMAND
            == "brew install --HEAD arnavprabhu/GoMLX/omlx --with-custom-kernel"
        )
        assert (
            HOMEBREW_KERNEL_REINSTALL_COMMAND
            == "brew reinstall --HEAD arnavprabhu/GoMLX/omlx --with-custom-kernel"
        )

    def test_releases_api_url_default_and_env_override(self, monkeypatch):
        monkeypatch.delenv(RELEASE_REPO_ENV_VAR, raising=False)
        assert github_repo_slug() == "arnavprabhu/GoMLX"
        assert (
            github_releases_api_url()
            == "https://api.github.com/repos/arnavprabhu/GoMLX/releases"
        )

        monkeypatch.setenv(RELEASE_REPO_ENV_VAR, "  myorg/my-gomlx-fork/ ")
        assert github_repo_slug() == "myorg/my-gomlx-fork"
        assert (
            github_releases_api_url()
            == "https://api.github.com/repos/myorg/my-gomlx-fork/releases"
        )


class TestUpstreamReferenceGuardrails:
    def test_no_forbidden_upstream_references_in_user_facing_files(self):
        violations: list[str] = []
        for path in _collect_target_files():
            rel = path.relative_to(REPO_ROOT).as_posix()
            text = path.read_text(encoding="utf-8")
            violations.extend(find_forbidden_upstream_references(rel, text))

        assert not violations, "Forbidden upstream references found:\n" + "\n".join(
            violations
        )

    def test_guardrail_rejects_reintroduced_upstream_repo_or_team_id(self):
        assert find_forbidden_upstream_references(
            "omlx/cli.py", 'print("https://github.com/jundot/omlx")'
        )
        assert find_forbidden_upstream_references(
            "apps/omlx-mac/Sources/Updater/AppUpdater.swift",
            'certificate leaf[subject.OU] = "PSK5Q5T46L"',
        )
        # Docker image name for the CUDA helper is intentionally allowed.
        assert not find_forbidden_upstream_references(
            "apps/omlx-web/omlx_web/static/js/cluster.js",
            "const image = 'jundot/omlx-cuda-helper';",
        )


class TestReadmeAndPackagingIdentity:
    def test_readme_puts_gomlx_source_and_homebrew_first_and_keeps_attribution(self):
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        install_pos = readme.index("## Install")
        source_pos = readme.index("### From Source", install_pos)
        homebrew_pos = readme.index("### Homebrew", install_pos)
        macos_pos = readme.index("### macOS App", install_pos)

        assert install_pos < source_pos < homebrew_pos < macos_pos
        assert (
            "brew tap arnavprabhu/GoMLX https://github.com/arnavprabhu/GoMLX" in readme
        )
        assert "git clone https://github.com/arnavprabhu/GoMLX.git" in readme

        # Explicit upstream attribution must remain intact.
        assert "Built on **[jundot/omlx](https://github.com/jundot/omlx)**" in readme
        assert "https://github.com/jundot/omlx" in readme
        assert "## License & Acknowledgments" in readme

    def test_formula_points_to_gomlx(self):
        formula = (REPO_ROOT / "Formula" / "omlx.rb").read_text(encoding="utf-8")
        assert 'homepage "https://github.com/arnavprabhu/GoMLX"' in formula
        # No GoMLX release tag exists yet, so the packaged tarball is
        # upstream's published v0.8.6rc1, matching the formula's sha256;
        # a GoMLX tarball url for that tag would 404. The release
        # workflow rewrites url/sha256 on the first GoMLX release.
        assert (
            'url "https://github.com/jundot/omlx/archive/refs/tags/v0.8.6rc1.tar.gz"'
            in formula
        )
        assert (
            'head "https://github.com/arnavprabhu/GoMLX.git", branch: "main"' in formula
        )

    def test_pyproject_preserves_upstream_url(self):
        pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        assert 'Repository = "https://github.com/arnavprabhu/GoMLX"' in pyproject
        assert 'Upstream = "https://github.com/jundot/omlx"' in pyproject

    def test_macos_info_plist_and_about_screen_configuration(self):
        plist_path = REPO_ROOT / "apps" / "omlx-mac" / "Resources" / "Info.plist"
        with plist_path.open("rb") as fh:
            info = plistlib.load(fh)
        assert info["OMLXProductName"] == "$(OMLX_PRODUCT_NAME)"
        assert info["OMLXGitHubRepo"] == "$(OMLX_GITHUB_REPO)"
        assert info["OMLXReleaseSigningTeamID"] == "$(OMLX_RELEASE_SIGNING_TEAM_ID)"

        about = (
            REPO_ROOT
            / "apps"
            / "omlx-mac"
            / "Sources"
            / "AppView"
            / "Screens"
            / "AboutScreen.swift"
        ).read_text(encoding="utf-8")
        assert "DistributionConfig.productName()" in about
        assert "DistributionConfig.repositoryURL()" in about
        assert "DistributionConfig.releasesPageURL()" in about
        assert "DistributionConfig.documentationURL()" in about
        assert "DistributionConfig.newIssueURL()" in about
        # Explicit upstream attribution preserved in Credits section.
        credits_part = about[about.index("// MARK: - Credits") :]
        assert "https://github.com/jundot/omlx" in credits_part
