# SPDX-License-Identifier: Apache-2.0
"""Zero-dependency PEP 562 lazy export helper for startup-sensitive modules."""

from __future__ import annotations

import importlib
from collections.abc import Callable, Iterable, Mapping
from typing import Any


def make_lazy_exports(
    module_globals: dict[str, Any],
    exports: Mapping[str, tuple[str, str]],
    *,
    package: str | None = None,
    extra_dir: Iterable[str] = (),
    on_load: Callable[[str, Any], None] | None = None,
) -> tuple[Callable[[str], Any], Callable[[str], Any], Callable[[], list[str]]]:
    """Build ``(_lazy_import, __getattr__, __dir__)`` for a module's lazy exports."""
    module_name = module_globals.get("__name__", "<module>")
    resolved_package = (
        package if package is not None else module_globals.get("__package__")
    )
    extra_names = frozenset(extra_dir)

    def _lazy_import(name: str) -> Any:
        if name in module_globals:
            return module_globals[name]
        mod_name, attr_name = exports[name]
        val = getattr(importlib.import_module(mod_name, resolved_package), attr_name)
        if on_load is not None:
            on_load(name, val)
        module_globals[name] = val
        return val

    def _getattr(name: str) -> Any:
        if name in exports:
            return _lazy_import(name)
        raise AttributeError(f"module {module_name!r} has no attribute {name!r}")

    def _dir() -> list[str]:
        return sorted(set(module_globals) | set(exports) | extra_names)

    return _lazy_import, _getattr, _dir
