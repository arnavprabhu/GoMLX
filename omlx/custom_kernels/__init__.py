# SPDX-License-Identifier: Apache-2.0
"""Optional native custom kernels bundled with oMLX."""

from __future__ import annotations

import importlib

from .._distribution import (
    HOMEBREW_KERNEL_REINSTALL_COMMAND,
    PRODUCT_NAME,
    RELEASES_URL,
)

NATIVE_KERNEL_PACKAGES = (
    "attention",
    "lowbit",
    "oqh",
    "quant_matmul",
    "sparse_index",
)

KERNEL_AFFECTED_FAMILIES: dict[str, tuple[str, ...]] = {
    "attention": ("GLM-5.2", "Qwen3.5"),
    "lowbit": ("GLM-5.2", "MiniMax M3", "Qwen3.5"),
    "oqh": ("oQ / oQH quantized models",),
    "quant_matmul": (
        "GLM-5.2",
        "MiniMax M3",
        "Qwen3.5",
        "gomlx_sym_block_int",
    ),
    "sparse_index": ("GLM-5.2", "MiniMax M3"),
}


def native_kernel_status() -> dict[str, dict[str, object]]:
    """Report availability of every optional native kernel extension.

    Source installs only compile the native extensions when built with
    ``OMLX_WITH_CUSTOM_KERNEL=1`` (which additionally needs the Metal
    toolchain). Without them the affected model families silently fall back
    to much slower generic paths, so availability is surfaced through
    ``GET /api/status`` for diagnosability instead of only a log line.

    Never raises: a package that fails to import is reported as unavailable
    with the stringified error.
    """
    status: dict[str, dict[str, object]] = {}
    for name in NATIVE_KERNEL_PACKAGES:
        try:
            fast = importlib.import_module(f"{__name__}.{name}.fast")
            available = bool(fast.is_native_available())
            error = fast.import_error()
        except Exception as exc:  # noqa: BLE001 - status must never break
            available = False
            error = exc
        status[name] = {
            "available": available,
            "import_error": str(error) if error is not None else None,
        }
    return status


def _detect_install_method() -> str:
    """Safely detect the active installation method ('dmg', 'homebrew', or 'pip')."""
    try:
        from ..utils.install import get_install_method

        method = get_install_method()
        if method in ("dmg", "homebrew", "pip"):
            return method
    except Exception:  # noqa: BLE001 - diagnostics must never fail
        pass
    return "pip"


def kernel_recovery_guidance(install_method: str | None = None) -> dict[str, object]:
    """Return install-specific copyable recovery command and steps for native Metal kernels."""
    method = install_method if install_method in ("dmg", "homebrew", "pip") else _detect_install_method()

    if method == "dmg":
        return {
            "install_method": "dmg",
            "recovery_command": f"open {RELEASES_URL}",
            "recovery_steps": [
                f"Download and reinstall the latest official {PRODUCT_NAME} DMG from {RELEASES_URL} (which bundles precompiled native Metal kernels).",
                f"Quit {PRODUCT_NAME}, replace /Applications/oMLX.app with the new app bundle, and relaunch.",
                "Verify with: omlx diagnose kernels",
            ],
        }

    if method == "homebrew":
        return {
            "install_method": "homebrew",
            "recovery_command": HOMEBREW_KERNEL_REINSTALL_COMMAND,
            "recovery_steps": [
                "Ensure full Xcode with the Metal toolchain is installed: xcodebuild -downloadComponent MetalToolchain",
                f"Rebuild via Homebrew: {HOMEBREW_KERNEL_REINSTALL_COMMAND}",
                "Verify with: omlx diagnose kernels",
            ],
        }

    return {
        "install_method": "pip",
        "recovery_command": "OMLX_WITH_CUSTOM_KERNEL=1 pip install --no-build-isolation -e .",
        "recovery_steps": [
            "Ensure full Xcode with the Metal toolchain is installed: xcodebuild -downloadComponent MetalToolchain",
            "Rebuild native kernels: OMLX_WITH_CUSTOM_KERNEL=1 pip install --no-build-isolation -e . (or run `make kernels` in a source checkout)",
            "Verify with: omlx diagnose kernels",
        ],
    }


def format_kernel_recovery_hint(install_method: str | None = None) -> str:
    """Format a concise, single-line recovery hint tailored to the installation method."""
    guidance = kernel_recovery_guidance(install_method=install_method)
    method = guidance["install_method"]
    command = guidance["recovery_command"]
    if method == "dmg":
        return (
            f"Reinstall the official {PRODUCT_NAME} DMG ({command}) so precompiled native Metal "
            "kernels are bundled, then run `omlx diagnose kernels`."
        )
    if method == "homebrew":
        return (
            f"Rebuild with native Metal kernels (requires full Xcode + Metal toolchain): "
            f"`{command}`, then run `omlx diagnose kernels`."
        )
    return (
        f"Rebuild with native Metal kernels (requires full Xcode + Metal toolchain): "
        f"`{command}` (or `make kernels` in a source checkout), then run `omlx diagnose kernels`."
    )


def native_kernel_health(install_method: str | None = None) -> dict[str, object]:
    """Return aggregated native Metal kernel health, affected families, and recovery guidance.

    Never raises: any unexpected error during probing is captured cleanly.
    """
    try:
        packages = native_kernel_status()
    except Exception as exc:  # noqa: BLE001 - health check must never raise
        packages = {
            name: {"available": False, "import_error": str(exc)}
            for name in NATIVE_KERNEL_PACKAGES
        }

    missing_packages = [
        name
        for name in NATIVE_KERNEL_PACKAGES
        if not bool((packages.get(name) or {}).get("available"))
    ]
    total_count = len(NATIVE_KERNEL_PACKAGES)
    available_count = total_count - len(missing_packages)
    all_available = available_count == total_count

    if all_available:
        overall_status = "ok"
    elif available_count > 0:
        overall_status = "degraded"
    else:
        overall_status = "unavailable"

    affected_families: list[str] = []
    seen_families: set[str] = set()
    for pkg in missing_packages:
        for family in KERNEL_AFFECTED_FAMILIES.get(pkg, ()):
            if family not in seen_families:
                seen_families.add(family)
                affected_families.append(family)

    guidance = kernel_recovery_guidance(install_method=install_method)

    return {
        "status": overall_status,
        "all_available": all_available,
        "available_count": available_count,
        "total_count": total_count,
        "packages": packages,
        "missing_packages": missing_packages,
        "affected_model_families": affected_families,
        "install_method": guidance["install_method"],
        "recovery_command": guidance["recovery_command"],
        "recovery_steps": guidance["recovery_steps"],
    }
