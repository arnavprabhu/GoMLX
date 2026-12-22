# SPDX-License-Identifier: Apache-2.0
"""Regression guardrails for GoMLX distribution identity and fork-safe updates.

Verifies that user-facing install guides, Homebrew formula, CLI banner, web UI,
community routing, and macOS updater/About files point to arnavprabhu/GoMLX and
never reintroduce upstream jundot/omlx install/update targets or upstream signing
Team ID PSK5Q5T46L outside explicit attribution sections.
"""

from __future__ import annotations

import json
import plistlib
import re
import sys
from pathlib import Path

import pytest

from omlx._distribution import (
    CUDA_HELPER_IMAGE,
    DEFAULT_REPO_SLUG,
    HOMEBREW_INSTALL_COMMAND,
    HOMEBREW_KERNEL_REINSTALL_COMMAND,
    HOMEBREW_UPGRADE_COMMAND,
    PRODUCT_NAME,
    RELEASE_REPO_ENV_VAR,
    REPO_URL,
    github_releases_api_url,
    github_repo_slug,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

UPSTREAM_REPO_RE = re.compile(r"jundot/omlx", re.IGNORECASE)
LEGACY_FORMULA_SOURCE_URL = (
    "https://github.com/jundot/omlx/archive/refs/tags/v0.8.6rc1.tar.gz"
)
FORBIDDEN_GOMLX_FORMULA_URL = (
    "https://github.com/arnavprabhu/GoMLX/archive/refs/tags/v0.8.6rc1.tar.gz"
)
TOP_LEVEL_FORMULA_URL_RE = re.compile(r'^  url "([^"\n]+)"$')
GOMLX_RELEASE_TARBALL_URL_RE = re.compile(
    r"^https://github\.com/arnavprabhu/GoMLX/archive/refs/tags/"
    r"v[0-9]+\.[0-9]+(?:[0-9A-Za-z._-]*[0-9A-Za-z])?\.tar\.gz$"
)
UPSTREAM_TEAM_ID_RE = re.compile(r"PSK5Q5T46L")
HARDCODED_OMLX_RE = re.compile(r"(?<![A-Za-z])oMLX")
HARDCODED_BREW_UPGRADE_RE = re.compile(r"\bbrew\s+upgrade\s+omlx\b")
HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
JINJA_COMMENT_RE = re.compile(r"\{#.*?#\}", re.DOTALL)
JS_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
JS_LINE_COMMENT_RE = re.compile(r"(?<!:)//.*$")

INFO_PLIST_PRODUCT_KEYS = (
    "CFBundleDisplayName",
    "NSLocalNetworkUsageDescription",
    "NSHumanReadableCopyright",
)

SWIFT_ALLOWED_LINE_PATTERNS = (
    re.compile(r'NSLog\("oMLX'),
    re.compile(r'"oMLX(?:\s+updater)?:'),
    re.compile(r'^\s*comment:\s*"'),
    re.compile(r"Application Support/oMLX"),
    re.compile(r'appendingPathComponent\("oMLX"'),
    re.compile(r"# oMLX: CLI shim path"),
    re.compile(r"oMLX\.app\b"),
    re.compile(r"oMLX-\\\(version\)\.dmg"),
    re.compile(r"\.oMLX-update\.app"),
)

PYTHON_ALLOWED_LINE_PATTERNS = (
    re.compile(r'Application Support"\s*/\s*"oMLX"'),
    re.compile(r'Path\("/Applications/oMLX\.app"\)'),
    re.compile(r'\["pgrep",\s*"-af",\s*"oMLX"\]'),
    re.compile(r"oMLX\.app\b"),
)

USER_FACING_FILES = [
    "README.md",
    "README.zh.md",
    "README.ja.md",
    "README.ko.md",
    "README.it.md",
    "README.fr.md",
    "SECURITY.md",
    "packaging/README.md",
    "apps/omlx-cuda-helper/README.md",
    "Formula/omlx.rb",
    "omlx/cli.py",
    "omlx/prefill_helper/agent.py",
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


def find_hardcoded_omlx_in_template(rel_path: str, text: str) -> list[str]:
    """Return hardcoded oMLX or brew upgrade omlx matches in a web template."""
    scannable = JINJA_COMMENT_RE.sub("", HTML_COMMENT_RE.sub("", text))
    violations: list[str] = []
    for line_no, line in enumerate(scannable.splitlines(), start=1):
        if HARDCODED_OMLX_RE.search(line):
            violations.append(
                f"{rel_path}:{line_no}: hardcoded oMLX in template -> {line.strip()}"
            )
        if HARDCODED_BREW_UPGRADE_RE.search(line):
            violations.append(
                f"{rel_path}:{line_no}: hardcoded brew upgrade omlx -> {line.strip()}"
            )
    return violations


def find_hardcoded_omlx_in_i18n(rel_path: str, data: dict[str, object]) -> list[str]:
    """Return hardcoded oMLX matches in web i18n JSON values."""
    violations: list[str] = []
    for key, value in data.items():
        if isinstance(value, str) and HARDCODED_OMLX_RE.search(value):
            violations.append(
                f"{rel_path}:{key}: hardcoded oMLX in i18n value -> {value!r}"
            )
    return violations


def find_hardcoded_omlx_in_js(rel_path: str, text: str) -> list[str]:
    """Return hardcoded oMLX or brew upgrade omlx matches in web JavaScript."""
    scannable = JS_BLOCK_COMMENT_RE.sub("", text)
    violations: list[str] = []
    for line_no, line in enumerate(scannable.splitlines(), start=1):
        code = JS_LINE_COMMENT_RE.sub("", line)
        if HARDCODED_OMLX_RE.search(code):
            violations.append(
                f"{rel_path}:{line_no}: hardcoded oMLX in JS -> {line.strip()}"
            )
        if HARDCODED_BREW_UPGRADE_RE.search(code):
            violations.append(
                f"{rel_path}:{line_no}: hardcoded brew upgrade omlx -> {line.strip()}"
            )
    return violations


def find_hardcoded_omlx_in_xcstrings(
    rel_path: str, catalog: dict[str, object]
) -> list[str]:
    """Return hardcoded oMLX matches in macOS String Catalog values."""
    strings = catalog.get("strings")
    if not isinstance(strings, dict):
        return [f"{rel_path}: missing strings table"]
    violations: list[str] = []
    for key, entry in strings.items():
        if not isinstance(key, str) or not isinstance(entry, dict):
            continue
        localizations = entry.get("localizations")
        if not isinstance(localizations, dict):
            continue
        for lang, unit in localizations.items():
            if not isinstance(lang, str) or not isinstance(unit, dict):
                continue
            string_unit = unit.get("stringUnit")
            value = string_unit.get("value") if isinstance(string_unit, dict) else None
            if isinstance(value, str) and HARDCODED_OMLX_RE.search(value):
                violations.append(
                    f"{rel_path}:{key}:{lang}: hardcoded oMLX in catalog value -> {value!r}"
                )
    return violations


def find_hardcoded_omlx_in_info_plist(info: dict[str, object]) -> list[str]:
    """Return hardcoded oMLX matches in Info.plist display/privacy keys."""
    violations: list[str] = []
    for key in INFO_PLIST_PRODUCT_KEYS:
        value = info.get(key)
        if not isinstance(value, str) or HARDCODED_OMLX_RE.search(value):
            violations.append(
                f"Info.plist:{key}: hardcoded oMLX or invalid value -> {value!r}"
            )
        elif "$(OMLX_PRODUCT_NAME)" not in value:
            violations.append(
                f"Info.plist:{key}: missing $(OMLX_PRODUCT_NAME) -> {value!r}"
            )
    return violations


def find_hardcoded_omlx_in_swift_ui(rel_path: str, text: str) -> list[str]:
    """Return hardcoded oMLX matches in user-facing Swift UI strings."""
    scannable = _strip_allowed_attribution(rel_path, text)
    if rel_path == "apps/omlx-mac/Sources/Updater/UpdateInstaller.swift":
        # Helper executable error messages live outside the UI target.
        return []
    violations: list[str] = []
    for line_no, line in enumerate(scannable.splitlines(), start=1):
        stripped = line.strip()
        if stripped.startswith(("//", "/*", "*")):
            continue
        code_part = line.split("//", 1)[0]
        if not HARDCODED_OMLX_RE.search(code_part):
            continue
        if any(pattern.search(code_part) for pattern in SWIFT_ALLOWED_LINE_PATTERNS):
            continue
        violations.append(
            f"{rel_path}:{line_no}: hardcoded oMLX in Swift UI -> {stripped}"
        )
    return violations


def find_hardcoded_omlx_in_python(rel_path: str, text: str) -> list[str]:
    """Return hardcoded oMLX matches in user-facing Python modules."""
    violations: list[str] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        code_part = line.split("#", 1)[0]
        if not HARDCODED_OMLX_RE.search(code_part):
            continue
        if any(pattern.search(code_part) for pattern in PYTHON_ALLOWED_LINE_PATTERNS):
            continue
        violations.append(
            f"{rel_path}:{line_no}: hardcoded oMLX in Python -> {stripped}"
        )
    return violations


def find_hardcoded_omlx_in_markdown(rel_path: str, text: str) -> list[str]:
    """Return hardcoded oMLX matches in user-facing Markdown documentation."""
    violations: list[str] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        if HARDCODED_OMLX_RE.search(line):
            violations.append(
                f"{rel_path}:{line_no}: hardcoded oMLX in Markdown -> {line.strip()}"
            )
    return violations


def extract_top_level_formula_url(formula_text: str) -> str:
    """Return the single two-space-indented top-level url value from a formula."""
    matches = [
        match.group(1)
        for line in formula_text.splitlines()
        if (match := TOP_LEVEL_FORMULA_URL_RE.fullmatch(line)) is not None
    ]
    assert (
        len(matches) == 1
    ), f"Expected exactly 1 top-level formula url line, found {len(matches)}"
    return matches[0]


def assert_valid_formula_source_url(formula_text: str) -> str:
    """Validate that a formula's top-level url is the legacy upstream or a GoMLX release tarball."""
    assert "arnavprabhu/GoMLX/archive/refs/tags/v0.8.6rc1.tar.gz" not in formula_text
    url = extract_top_level_formula_url(formula_text)
    assert (
        url != FORBIDDEN_GOMLX_FORMULA_URL
    ), f"Nonexistent GoMLX release URL is forbidden: {url}"
    assert (
        url == LEGACY_FORMULA_SOURCE_URL
        or GOMLX_RELEASE_TARBALL_URL_RE.fullmatch(url) is not None
    ), f"Unexpected top-level formula url: {url!r}"
    return url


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
        assert CUDA_HELPER_IMAGE == "ghcr.io/arnavprabhu/omlx-cuda-helper"
        assert HOMEBREW_INSTALL_COMMAND == "brew install --HEAD arnavprabhu/GoMLX/omlx"
        assert (
            HOMEBREW_KERNEL_REINSTALL_COMMAND
            == "brew reinstall --HEAD arnavprabhu/GoMLX/omlx --with-custom-kernel"
        )
        assert (
            HOMEBREW_UPGRADE_COMMAND
            == "brew upgrade --fetch-HEAD arnavprabhu/GoMLX/omlx"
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
        # Upstream Docker Hub CUDA helper image must also be rejected.
        assert find_forbidden_upstream_references(
            "apps/omlx-web/omlx_web/static/js/cluster.js",
            "const image = 'jundot/omlx-cuda-helper';",
        )
        assert find_forbidden_upstream_references(
            "omlx/prefill_helper/agent.py",
            '"docker pull jundot/omlx-cuda-helper"',
        )
        assert find_forbidden_upstream_references(
            "apps/omlx-cuda-helper/README.md",
            "docker pull jundot/omlx-cuda-helper",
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
        assert_valid_formula_source_url(formula)
        assert (
            'head "https://github.com/arnavprabhu/GoMLX.git", branch: "main"' in formula
        )
        assert "brew install --HEAD arnavprabhu/GoMLX/omlx" in formula
        assert "brew install omlx" not in formula
        assert "--with-custom-kernel requires GoMLX custom kernel sources" in formula
        assert "--with-custom-kernel requires oMLX custom kernel sources" not in formula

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
        assert info["CFBundleDisplayName"] == "$(OMLX_PRODUCT_NAME)"
        assert "$(OMLX_PRODUCT_NAME)" in info["NSLocalNetworkUsageDescription"]
        assert "$(OMLX_PRODUCT_NAME)" in info["NSHumanReadableCopyright"]
        assert not find_hardcoded_omlx_in_info_plist(info)

        pbxproj = (
            REPO_ROOT / "apps" / "omlx-mac" / "oMLX.xcodeproj" / "project.pbxproj"
        ).read_text(encoding="utf-8")
        assert "PRODUCT_BUNDLE_IDENTIFIER = app.omlx;" in pbxproj
        assert "OMLX_PRODUCT_NAME = GoMLX;" in pbxproj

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


class TestProductBrandingGuardrails:
    def test_no_hardcoded_omlx_in_web_templates(self):
        violations: list[str] = []
        for path in sorted(
            (REPO_ROOT / "apps" / "omlx-web" / "omlx_web" / "templates").rglob("*.html")
        ):
            rel = path.relative_to(REPO_ROOT).as_posix()
            violations.extend(
                find_hardcoded_omlx_in_template(rel, path.read_text(encoding="utf-8"))
            )
        assert not violations, "Hardcoded oMLX in web templates:\n" + "\n".join(
            violations
        )

    def test_no_hardcoded_omlx_in_web_i18n_bundles(self):
        i18n_dir = REPO_ROOT / "apps" / "omlx-web" / "omlx_web" / "i18n"
        locale_files = sorted(i18n_dir.glob("*.json"))
        assert len(locale_files) == 12
        violations: list[str] = []
        for path in locale_files:
            rel = path.relative_to(REPO_ROOT).as_posix()
            data = json.loads(path.read_text(encoding="utf-8"))
            violations.extend(find_hardcoded_omlx_in_i18n(rel, data))
        assert not violations, "Hardcoded oMLX in web i18n bundles:\n" + "\n".join(
            violations
        )

    def test_no_hardcoded_omlx_in_web_static_js(self):
        violations: list[str] = []
        js_dir = REPO_ROOT / "apps" / "omlx-web" / "omlx_web" / "static" / "js"
        for path in sorted(js_dir.rglob("*.js")):
            rel = path.relative_to(REPO_ROOT).as_posix()
            violations.extend(
                find_hardcoded_omlx_in_js(rel, path.read_text(encoding="utf-8"))
            )
        assert not violations, "Hardcoded oMLX in web JavaScript:\n" + "\n".join(
            violations
        )

    def test_no_hardcoded_omlx_in_macos_string_catalog(self):
        rel = "apps/omlx-mac/Resources/Localizable.xcstrings"
        catalog = json.loads((REPO_ROOT / rel).read_text(encoding="utf-8"))
        violations = find_hardcoded_omlx_in_xcstrings(rel, catalog)
        assert not violations, "Hardcoded oMLX in macOS String Catalog:\n" + "\n".join(
            violations
        )

    def test_no_hardcoded_omlx_in_swift_ui_strings(self):
        violations: list[str] = []
        for path in sorted(
            (REPO_ROOT / "apps" / "omlx-mac" / "Sources").rglob("*.swift")
        ):
            rel = path.relative_to(REPO_ROOT).as_posix()
            violations.extend(
                find_hardcoded_omlx_in_swift_ui(rel, path.read_text(encoding="utf-8"))
            )
        assert not violations, "Hardcoded oMLX in Swift UI strings:\n" + "\n".join(
            violations
        )

    def test_no_hardcoded_omlx_in_cli_and_prefill_helper_agent(self):
        violations: list[str] = []
        for rel in ("omlx/cli.py", "omlx/prefill_helper/agent.py"):
            text = (REPO_ROOT / rel).read_text(encoding="utf-8")
            violations.extend(find_hardcoded_omlx_in_python(rel, text))
        assert not violations, "Hardcoded oMLX in Python CLI/agent:\n" + "\n".join(
            violations
        )

    def test_no_hardcoded_omlx_in_cuda_helper_readme(self):
        rel = "apps/omlx-cuda-helper/README.md"
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        violations = find_hardcoded_omlx_in_markdown(rel, text)
        assert not violations, "Hardcoded oMLX in CUDA helper README:\n" + "\n".join(
            violations
        )
        assert CUDA_HELPER_IMAGE in text
        assert "jundot/omlx-cuda-helper" not in text

    def test_guardrails_detect_simulated_regressions(self):
        assert find_hardcoded_omlx_in_template(
            "apps/omlx-web/omlx_web/templates/login.html",
            '<h1 class="text-4xl">oMLX</h1>',
        )
        assert find_hardcoded_omlx_in_template(
            "apps/omlx-web/omlx_web/templates/dashboard/_cluster.html",
            "<code>brew upgrade omlx</code>",
        )
        assert not find_hardcoded_omlx_in_template(
            "apps/omlx-web/omlx_web/templates/login.html",
            "<h1>{{ product_name | default('GoMLX') }}</h1>",
        )

        assert find_hardcoded_omlx_in_i18n(
            "apps/omlx-web/omlx_web/i18n/en.json",
            {"app.title": "oMLX Admin"},
        )
        assert not find_hardcoded_omlx_in_i18n(
            "apps/omlx-web/omlx_web/i18n/en.json",
            {"app.title": "{product_name} Admin", "badge": "GoMLX NAX"},
        )

        assert find_hardcoded_omlx_in_js(
            "apps/omlx-web/omlx_web/static/js/theme_preview.js",
            "const LABELS = { title: 'oMLX theme' };",
        )
        assert find_hardcoded_omlx_in_js(
            "apps/omlx-web/omlx_web/static/js/cluster.js",
            "const command = 'brew upgrade omlx';",
        )
        assert not find_hardcoded_omlx_in_js(
            "apps/omlx-web/omlx_web/static/js/dashboard.js",
            "// oMLX keeps the GPU warm\nconst label = window.t('navbar.brand');",
        )

        assert find_hardcoded_omlx_in_xcstrings(
            "apps/omlx-mac/Resources/Localizable.xcstrings",
            {
                "strings": {
                    "server.hero.title": {
                        "localizations": {
                            "en": {
                                "stringUnit": {
                                    "state": "translated",
                                    "value": "oMLX Server",
                                }
                            }
                        }
                    }
                }
            },
        )
        assert not find_hardcoded_omlx_in_xcstrings(
            "apps/omlx-mac/Resources/Localizable.xcstrings",
            {
                "strings": {
                    "server.hero.title": {
                        "localizations": {
                            "en": {
                                "stringUnit": {
                                    "state": "translated",
                                    "value": "%@ Server",
                                }
                            }
                        }
                    }
                }
            },
        )

        assert find_hardcoded_omlx_in_info_plist(
            {
                "CFBundleDisplayName": "oMLX",
                "NSLocalNetworkUsageDescription": "Ask AI uses $(OMLX_PRODUCT_NAME).",
                "NSHumanReadableCopyright": "Copyright $(OMLX_PRODUCT_NAME).",
            }
        )

        assert find_hardcoded_omlx_in_swift_ui(
            "apps/omlx-mac/Sources/Welcome/WelcomeWindow.swift",
            'defaultValue: "Welcome to oMLX",',
        )
        assert not find_hardcoded_omlx_in_swift_ui(
            "apps/omlx-mac/Sources/Welcome/WelcomeWindow.swift",
            'defaultValue: "Welcome to \\(DistributionConfig.productName())",',
        )
        assert not find_hardcoded_omlx_in_swift_ui(
            "apps/omlx-mac/Sources/AppView/Screens/AboutScreen.swift",
            '// MARK: - Credits\nlet name = "oMLX (Upstream)"\n',
        )
        assert not find_hardcoded_omlx_in_swift_ui(
            "apps/omlx-mac/Sources/Config/AppConfig.swift",
            'let dir = base.appendingPathComponent("oMLX", isDirectory: true)',
        )

        assert find_hardcoded_omlx_in_python(
            "omlx/cli.py",
            'print("oMLX native Metal kernel diagnostics")',
        )
        assert find_hardcoded_omlx_in_python(
            "omlx/prefill_helper/agent.py",
            'return "This oMLX comes with helper"',
        )
        assert not find_hardcoded_omlx_in_python(
            "omlx/cli.py",
            'app_path = Path("/Applications/oMLX.app")',
        )
        assert find_hardcoded_omlx_in_markdown(
            "apps/omlx-cuda-helper/README.md",
            "A Prefill Accelerator helper for oMLX.",
        )
        assert not find_hardcoded_omlx_in_markdown(
            "apps/omlx-cuda-helper/README.md",
            "A Prefill Accelerator helper for GoMLX.",
        )


class TestWebBrandingRendering:
    def test_default_and_custom_product_name_render_across_surfaces_and_locales(self):
        pytest.importorskip("fastapi")
        pytest.importorskip("jinja2")
        web_pkg_root = str(REPO_ROOT / "apps" / "omlx-web")
        if web_pkg_root not in sys.path:
            sys.path.insert(0, web_pkg_root)

        from fastapi import Request
        from omlx_web import routes as webui

        prev_host = webui._host
        prev_globals = dict(webui.templates.env.globals)
        prev_loaded_product = webui._loaded_product_name

        async def _require_admin(_request: Request) -> bool:
            return True

        def _make_request(path: str) -> Request:
            return Request(
                {"type": "http", "method": "GET", "path": path, "headers": []}
            )

        try:
            default_host = webui.WebUIHost(
                version="1.0.0-test",
                require_admin=_require_admin,
                is_admin=lambda _req: True,
                ui_language=lambda: "en",
                main_api_key=lambda: "test-key",
            )
            webui.set_host(default_host)
            webui._sync_locale()

            login_html = webui.templates.get_template("login.html").render(
                {"request": _make_request("/admin/"), "api_key_configured": True}
            )
            assert "<title>Login - GoMLX Admin</title>" in login_html
            assert 'alt="GoMLX"' in login_html
            assert ">GoMLX</h1>" in login_html
            assert 'alt="oMLX"' not in login_html
            assert ">oMLX</h1>" not in login_html
            assert "window._distribution =" in login_html
            assert CUDA_HELPER_IMAGE in login_html
            assert HOMEBREW_INSTALL_COMMAND in login_html
            assert HOMEBREW_UPGRADE_COMMAND in login_html

            navbar_html = webui.templates.get_template("dashboard/_navbar.html").render(
                {"request": _make_request("/admin/dashboard")}
            )
            assert 'alt="GoMLX"' in navbar_html
            assert ">GoMLX</a>" in navbar_html
            assert 'alt="oMLX"' not in navbar_html

            cluster_html = webui.templates.get_template(
                "dashboard/_cluster.html"
            ).render({"request": _make_request("/admin/dashboard")})
            assert HOMEBREW_INSTALL_COMMAND in cluster_html
            assert HOMEBREW_UPGRADE_COMMAND in cluster_html
            assert "brew upgrade omlx" not in cluster_html

            chat_html = webui.templates.get_template("chat.html").render(
                {
                    "request": _make_request("/admin/chat"),
                    "api_key": "test-key",
                    "api_key_configured": True,
                    "keyless_allowed": False,
                }
            )
            assert "<title>Chat - GoMLX Admin</title>" in chat_html
            assert 'alt="GoMLX"' in chat_html
            assert "GoMLX Chat" in chat_html
            assert "Chat with GoMLX" in chat_html
            assert 'alt="oMLX"' not in chat_html

            # Custom fork branding across all surfaces and all 12 locales.
            custom_upgrade = "brew upgrade customorg/CustomMLX/omlx"
            custom_host = webui.WebUIHost(
                version="1.0.0-test",
                require_admin=_require_admin,
                is_admin=lambda _req: True,
                ui_language=lambda: "en",
                main_api_key=lambda: "test-key",
                product_name="CustomMLX",
                homebrew_upgrade_command=custom_upgrade,
            )
            webui.set_host(custom_host)
            webui._sync_locale()

            custom_login = webui.templates.get_template("login.html").render(
                {"request": _make_request("/admin/"), "api_key_configured": True}
            )
            assert "<title>Login - CustomMLX Admin</title>" in custom_login
            assert 'alt="CustomMLX"' in custom_login
            assert ">CustomMLX</h1>" in custom_login

            custom_navbar = webui.templates.get_template(
                "dashboard/_navbar.html"
            ).render({"request": _make_request("/admin/dashboard")})
            assert 'alt="CustomMLX"' in custom_navbar
            assert ">CustomMLX</a>" in custom_navbar

            custom_cluster = webui.templates.get_template(
                "dashboard/_cluster.html"
            ).render({"request": _make_request("/admin/dashboard")})
            assert custom_upgrade in custom_cluster

            custom_chat = webui.templates.get_template("chat.html").render(
                {
                    "request": _make_request("/admin/chat"),
                    "api_key": "test-key",
                    "api_key_configured": True,
                    "keyless_allowed": False,
                }
            )
            assert "<title>Chat - CustomMLX Admin</title>" in custom_chat
            assert 'alt="CustomMLX"' in custom_chat
            assert "CustomMLX Chat" in custom_chat

            for lang in webui.SUPPORTED_LANGUAGES:
                locale = webui._load_locale(lang)
                assert (
                    "CustomMLX" in locale["app.title"]
                ), f"{lang}: {locale['app.title']}"
                assert (
                    "CustomMLX" in locale["dashboard.title"]
                ), f"{lang}: {locale['dashboard.title']}"
                assert (
                    "CustomMLX" in locale["chat.title"]
                ), f"{lang}: {locale['chat.title']}"
                for key, value in locale.items():
                    if isinstance(value, str):
                        assert (
                            "{product_name}" not in value
                        ), f"Uninterpolated placeholder in {lang}:{key}"
        finally:
            webui._host = prev_host
            webui.templates.env.globals.clear()
            webui.templates.env.globals.update(prev_globals)
            webui._loaded_product_name = prev_loaded_product
