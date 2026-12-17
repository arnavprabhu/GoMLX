# SPDX-License-Identifier: Apache-2.0
"""Centralized GoMLX distribution identity and repository metadata."""

import os

PRODUCT_NAME = "GoMLX"
DEFAULT_REPO_SLUG = "arnavprabhu/GoMLX"
UPSTREAM_REPO_SLUG = "jundot/omlx"

REPO_URL = f"https://github.com/{DEFAULT_REPO_SLUG}"
RELEASES_URL = f"{REPO_URL}/releases"
CUDA_HELPER_IMAGE = "ghcr.io/arnavprabhu/omlx-cuda-helper"
HOMEBREW_TAP_COMMAND = f"brew tap {DEFAULT_REPO_SLUG} {REPO_URL}"
HOMEBREW_INSTALL_COMMAND = f"brew install --HEAD {DEFAULT_REPO_SLUG}/omlx"
HOMEBREW_KERNEL_REINSTALL_COMMAND = (
    f"brew reinstall --HEAD {DEFAULT_REPO_SLUG}/omlx --with-custom-kernel"
)
HOMEBREW_UPGRADE_COMMAND = f"brew upgrade --fetch-HEAD {DEFAULT_REPO_SLUG}/omlx"

RELEASE_REPO_ENV_VAR = "OMLX_RELEASES_REPO"


def github_repo_slug(repo_slug: str | None = None) -> str:
    """Return the configured GitHub owner/repo slug for release checks."""
    raw = (
        repo_slug if repo_slug is not None else os.environ.get(RELEASE_REPO_ENV_VAR, "")
    )
    cleaned = raw.strip().strip("/")
    return cleaned or DEFAULT_REPO_SLUG


def github_releases_api_url(repo_slug: str | None = None) -> str:
    """Return the GitHub Releases API endpoint for the active repository."""
    return f"https://api.github.com/repos/{github_repo_slug(repo_slug)}/releases"
