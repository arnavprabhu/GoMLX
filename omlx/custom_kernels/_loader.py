# SPDX-License-Identifier: Apache-2.0
"""Import and ABI checks shared by the native kernel packages."""

from __future__ import annotations

import importlib
import logging
from collections.abc import Callable, Mapping
from pathlib import Path
from types import ModuleType

import mlx.core as mx

logger = logging.getLogger(__name__)
_MISSING = object()


def detach_import_error(exc: Exception) -> Exception:
    """Keep the diagnostic message without retaining import caller frames."""
    exc.__traceback__ = None
    exc.__cause__ = None
    exc.__context__ = None
    return exc


def verify_abi(
    ext: ModuleType | None, import_error: Exception | None, package: str
) -> tuple[ModuleType | None, Exception | None]:
    """Disable the native symbols when the extension rejects mlx arrays.

    An extension built with a nanobind whose ABI tag differs from the mlx
    wheel's imports cleanly and lists every symbol, but its type casters
    live in an isolated NB_DOMAIN, so every call raises ``TypeError:
    incompatible function arguments`` (issue #2139). Probe once at import
    and degrade with a single warning instead of failing per call; builds
    predating the ``abi_probe`` binding are assumed compatible.
    """
    if ext is None:
        return ext, import_error
    probe = getattr(ext, "abi_probe", None)
    if probe is None:
        return ext, import_error
    try:
        probe(mx.zeros((1,)))
    except TypeError as exc:
        logger.warning(
            "%s: native kernels disabled — the extension was built with a "
            "nanobind ABI that does not match this mlx wheel; rebuild it "
            "against the installed mlx (see pyproject build-system pins).",
            package,
        )
        return None, detach_import_error(exc)
    return ext, import_error


def load_extension(
    package: str, package_dir: Path
) -> tuple[ModuleType | None, Exception | None]:
    """Import ``<package>._ext`` and return ``(ext, import_error)``."""
    try:
        ext = importlib.import_module(f"{package}._ext")
    except Exception as exc:  # pragma: no cover - depends on local native build
        error = detach_import_error(exc)
        # Default installs ship no extension; warn only when a built _ext fails
        # to load (e.g. unresolved @rpath/libmlx.dylib, issue #2233) so the
        # silent-slow-path fallback leaves a trace in the server log.
        if any(package_dir.glob("_ext*.so")):
            logger.warning(
                "%s: native extension is present but failed to load; falling "
                "back to the slow path: %s",
                package,
                error,
            )
        return None, error
    return verify_abi(ext, None, package)


def native_stream_kwargs(stream) -> dict[str, object]:
    """Accept the same stream shorthand that mlx.fast kernels accept."""
    if isinstance(stream, mx.DeviceType):
        stream = None
    return {"stream": stream}


def ext_has_symbol(ext: object, name: str) -> bool:
    """Return True when ``ext`` is loaded and exposes ``name``."""
    return ext is not None and hasattr(ext, name)


def require_symbol(
    ext: object,
    name: str,
    message: str | None = None,
    *,
    error_factory: Callable[[str], BaseException | str] | None = None,
):
    """Return ``getattr(ext, name)`` or raise ``RuntimeError`` when absent."""
    fn = None if ext is None else getattr(ext, name, None)
    if fn is not None:
        return fn
    if error_factory is not None:
        err = error_factory(name)
        if isinstance(err, BaseException):
            raise err
        raise RuntimeError(err)
    raise RuntimeError(message or f"{name} native kernel is unavailable")


def call_bool_probe(ext: object, name: str) -> bool:
    """Invoke a zero-argument boolean capability probe on ``ext`` if present."""
    fn = None if ext is None else getattr(ext, name, None)
    return bool(fn()) if fn is not None else False


def ext_getattr(ext: object, module_name: str, name: str):
    """Forward module-level ``__getattr__`` lookups to ``ext``."""
    if ext is not None:
        value = getattr(ext, name, _MISSING)
        if value is not _MISSING:
            return value
    raise AttributeError(f"module {module_name!r} has no attribute {name!r}")


def ext_dir(module_globals: Mapping[str, object], ext: object) -> list[str]:
    """Return sorted module names combined with ``dir(ext)`` when loaded."""
    names = set(module_globals)
    if ext is not None:
        names.update(dir(ext))
    return sorted(names)
