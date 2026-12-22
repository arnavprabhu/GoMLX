# SPDX-License-Identifier: Apache-2.0
"""Tests for the zero-dependency omlx._lazy helper and all ten migrated modules."""

from __future__ import annotations

import ast
import importlib
import json
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from omlx._lazy import make_lazy_exports

REPO_ROOT = Path(__file__).resolve().parent.parent

TEN_MIGRATED_MODULES = (
    ("omlx", "omlx/__init__.py", "_LAZY"),
    ("omlx.api", "omlx/api/__init__.py", "_LAZY_EXPORTS"),
    ("omlx.api.audio_routes", "omlx/api/audio_routes.py", "_LAZY_EXPORTS"),
    ("omlx.admin.routes", "omlx/admin/routes.py", "_LAZY_EXPORTS"),
    ("omlx.engine_pool", "omlx/engine_pool.py", "_LAZY_EXPORTS"),
    ("omlx.server", "omlx/server.py", "_LAZY_MODULE_EXPORTS"),
    ("omlx.engine", "omlx/engine/__init__.py", "_LAZY_EXPORTS"),
    ("omlx.models", "omlx/models/__init__.py", "_LAZY_EXPORTS"),
    ("omlx.affine4", "omlx/affine4.py", "_LAZY_EXPORTS"),
    (
        "omlx.engine.transformers_engine",
        "omlx/engine/transformers_engine.py",
        "_LAZY_EXPORTS",
    ),
)


def test_lazy_helper_imports_only_stdlib() -> None:
    source = (REPO_ROOT / "omlx" / "_lazy.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "omlx/_lazy.py must not use relative imports"
            if node.module:
                imported.add(node.module.split(".")[0])
    non_stdlib = imported - sys.stdlib_module_names
    assert non_stdlib == set(), f"Non-stdlib imports in omlx/_lazy.py: {non_stdlib}"


def test_make_lazy_exports_resolves_caches_and_lists_dir(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target_mod = types.ModuleType("fake_lazy_pkg.sub")
    sentinel = object()
    target_mod.__dict__["Thing"] = sentinel

    calls: list[tuple[str, str | None]] = []
    real_import_module = importlib.import_module

    def fake_import_module(name: str, package: str | None = None) -> Any:
        calls.append((name, package))
        if name in ("fake_lazy_pkg.sub", ".sub"):
            return target_mod
        return real_import_module(name, package)

    monkeypatch.setattr(importlib, "import_module", fake_import_module)

    mod_globals: dict[str, Any] = {
        "__name__": "fake_lazy_pkg",
        "__package__": "fake_lazy_pkg",
        "EXISTING": 1,
    }
    exports = {
        "Thing": (".sub", "Thing"),
        "AliasThing": ("fake_lazy_pkg.sub", "Thing"),
    }
    lazy_import, mod_getattr, mod_dir = make_lazy_exports(
        mod_globals,
        exports,
        package="fake_lazy_pkg",
        extra_dir=("EXTRA_NAME",),
    )

    # __dir__ includes globals, exports, and extra_dir without triggering imports.
    assert mod_dir() == sorted(
        {"__name__", "__package__", "EXISTING", "Thing", "AliasThing", "EXTRA_NAME"}
    )
    assert calls == []

    # First resolution imports once and caches in module_globals.
    assert mod_getattr("Thing") is sentinel
    assert mod_globals["Thing"] is sentinel
    assert calls == [(".sub", "fake_lazy_pkg")]

    # Subsequent calls hit module_globals without re-importing.
    assert lazy_import("Thing") is sentinel
    assert calls == [(".sub", "fake_lazy_pkg")]

    # Absolute target also resolves and caches.
    assert mod_getattr("AliasThing") is sentinel
    assert calls == [(".sub", "fake_lazy_pkg"), ("fake_lazy_pkg.sub", "fake_lazy_pkg")]

    # Unknown attribute raises exact PEP 562 AttributeError message.
    with pytest.raises(
        AttributeError,
        match=r"^module 'fake_lazy_pkg' has no attribute 'missing'$",
    ):
        mod_getattr("missing")


def test_make_lazy_exports_monkeypatch_precedence_and_on_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target_mod = types.ModuleType("fake_on_load.sub")
    real_val = object()
    patched_val = object()
    target_mod.__dict__["fn"] = real_val

    import_calls: list[str] = []

    def fake_import_module(name: str, package: str | None = None) -> Any:
        import_calls.append(name)
        return target_mod

    monkeypatch.setattr(importlib, "import_module", fake_import_module)

    # Monkeypatch before resolution wins without importing or calling on_load.
    loaded: list[tuple[str, Any]] = []
    mod_globals: dict[str, Any] = {"__name__": "fake_on_load", "fn": patched_val}
    lazy_import, _, _ = make_lazy_exports(
        mod_globals,
        {"fn": ("fake_on_load.sub", "fn")},
        on_load=lambda name, val: loaded.append((name, val)),
    )
    assert lazy_import("fn") is patched_val
    assert import_calls == []
    assert loaded == []

    # Normal load invokes on_load once; post-load monkeypatch is detected via orig map.
    orig_exports: dict[str, Any] = {}
    mod_globals_2: dict[str, Any] = {"__name__": "fake_on_load_2"}
    lazy_import_2, _, _ = make_lazy_exports(
        mod_globals_2,
        {"fn": ("fake_on_load.sub", "fn")},
        on_load=lambda name, val: orig_exports.setdefault(name, val),
    )

    def is_unpatched(name: str) -> bool:
        if name not in mod_globals_2:
            return True
        return name in orig_exports and mod_globals_2[name] is orig_exports[name]

    assert is_unpatched("fn") is True
    assert import_calls == []

    assert lazy_import_2("fn") is real_val
    assert orig_exports == {"fn": real_val}
    assert is_unpatched("fn") is True
    assert import_calls == ["fake_on_load.sub"]

    mod_globals_2["fn"] = patched_val
    assert lazy_import_2("fn") is patched_val
    assert is_unpatched("fn") is False


@pytest.mark.parametrize("mod_name,rel_path,map_name", TEN_MIGRATED_MODULES)
def test_migrated_module_uses_make_lazy_exports_without_duplication(
    mod_name: str, rel_path: str, map_name: str
) -> None:
    source = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
    tree = ast.parse(source)

    imports_helper = any(
        isinstance(node, ast.ImportFrom)
        and node.module is not None
        and (node.module == "_lazy" or node.module.endswith("._lazy"))
        and any(alias.name == "make_lazy_exports" for alias in node.names)
        for node in tree.body
    )
    assert imports_helper, f"{rel_path} must import make_lazy_exports from _lazy"

    top_level_defs = {
        node.name for node in tree.body if isinstance(node, ast.FunctionDef)
    }
    assert (
        "_lazy_import" not in top_level_defs
    ), f"{rel_path} must not define a duplicate _lazy_import function"
    assert (
        "__dir__" not in top_level_defs
    ), f"{rel_path} must delegate __dir__ to make_lazy_exports"

    calls_helper = False
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            func = node.value.func
            if isinstance(func, ast.Name) and func.id == "make_lazy_exports":
                calls_helper = True
    assert calls_helper, f"{rel_path} must call make_lazy_exports at module level"

    has_map = any(
        (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == map_name
        )
        or (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == map_name for t in node.targets)
        )
        for node in tree.body
    )
    assert has_map, f"{rel_path} must define {map_name}"


@pytest.mark.parametrize(
    "mod_name,map_name,target_submodules",
    [
        ("omlx", "_LAZY", ("omlx.request", "omlx.scheduler", "omlx.cache.stats")),
        (
            "omlx.engine",
            "_LAZY_EXPORTS",
            ("omlx.engine.base", "omlx.engine.batched", "omlx.engine.vlm"),
        ),
        ("omlx.models", "_LAZY_EXPORTS", ("omlx.models.embedding",)),
        (
            "omlx.engine.transformers_engine",
            "_LAZY_EXPORTS",
            ("omlx.engine._transformers_models", "torch"),
        ),
    ],
)
def test_stdlib_importable_modules_dir_includes_lazy_exports_without_importing(
    mod_name: str, map_name: str, target_submodules: tuple[str, ...]
) -> None:
    code = (
        "import importlib, json, sys\n"
        f"mod = importlib.import_module({mod_name!r})\n"
        f"exports = getattr(mod, {map_name!r})\n"
        "names = dir(mod)\n"
        f"targets = {target_submodules!r}\n"
        "loaded = [t for t in targets if t in sys.modules]\n"
        "missing = sorted(set(exports) - set(names))\n"
        "print(json.dumps({'missing': missing, 'loaded': loaded, 'has_torch': 'torch' in names}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    result = json.loads(proc.stdout.strip())
    assert result["missing"] == [], f"{mod_name} dir() missed: {result['missing']}"
    assert result["loaded"] == [], f"dir({mod_name}) eagerly loaded: {result['loaded']}"
    if mod_name == "omlx.engine.transformers_engine":
        assert result["has_torch"] is True


def test_omlx_init_cache_stats_tuple_mapping() -> None:
    import omlx

    assert omlx._LAZY["CacheStats"] == ("omlx.cache.stats", "PagedCacheStats")
    with pytest.raises(
        AttributeError,
        match=r"^module 'omlx' has no attribute 'does_not_exist'$",
    ):
        omlx.__getattr__("does_not_exist")


def test_transformers_engine_torch_import_error_caches_none() -> None:
    code = (
        "import builtins, json\n"
        "real_import = builtins.__import__\n"
        "def block_torch(name, *args, **kwargs):\n"
        "    if name == 'torch' or name.startswith('torch.'):\n"
        "        raise ImportError('blocked torch')\n"
        "    return real_import(name, *args, **kwargs)\n"
        "builtins.__import__ = block_torch\n"
        "import omlx.engine.transformers_engine as te\n"
        "in_dir = 'torch' in dir(te)\n"
        "val = te.torch\n"
        "cached = 'torch' in te.__dict__ and te.__dict__['torch'] is None\n"
        "try:\n"
        "    getattr(te, 'no_such_attr')\n"
        "    err = ''\n"
        "except AttributeError as exc:\n"
        "    err = str(exc)\n"
        "print(json.dumps({'in_dir': in_dir, 'val': val, 'cached': cached, 'err': err}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    result = json.loads(proc.stdout.strip())
    assert result["in_dir"] is True
    assert result["val"] is None
    assert result["cached"] is True
    assert (
        result["err"]
        == "module 'omlx.engine.transformers_engine' has no attribute 'no_such_attr'"
    )


@pytest.mark.parametrize(
    "mod_name,map_name,target_submodules",
    [
        ("omlx.api", "_LAZY_EXPORTS", ("omlx.api.mcp_routes",)),
        (
            "omlx.api.audio_routes",
            "_LAZY_EXPORTS",
            ("omlx.engine.lfm3_speech", "omlx.engine.vlm"),
        ),
        (
            "omlx.admin.routes",
            "_LAZY_EXPORTS",
            ("omlx.patches.deepseek_v4.chat_template_v4",),
        ),
        ("omlx.engine_pool", "_LAZY_EXPORTS", ("omlx.engine.vlm", "omlx.engine.stt")),
        (
            "omlx.server",
            "_LAZY_MODULE_EXPORTS",
            ("omlx.engine.vlm", "omlx.api.decisions"),
        ),
        ("omlx.affine4", "_LAZY_EXPORTS", ("omlx._affine4_impl",)),
    ],
)
def test_full_runtime_modules_dir_includes_lazy_exports_without_importing(
    mod_name: str, map_name: str, target_submodules: tuple[str, ...]
) -> None:
    pytest.importorskip("mlx.core")
    code = (
        "import importlib, json, sys\n"
        f"mod = importlib.import_module({mod_name!r})\n"
        f"exports = getattr(mod, {map_name!r})\n"
        "names = dir(mod)\n"
        f"targets = {target_submodules!r}\n"
        "loaded = [t for t in targets if t in sys.modules]\n"
        "missing = sorted(set(exports) - set(names))\n"
        "print(json.dumps({'missing': missing, 'loaded': loaded}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    result = json.loads(proc.stdout.strip())
    assert result["missing"] == [], f"{mod_name} dir() missed: {result['missing']}"
    assert result["loaded"] == [], f"dir({mod_name}) eagerly loaded: {result['loaded']}"


def test_admin_routes_is_lazy_unpatched_non_importing() -> None:
    pytest.importorskip("mlx.core")
    code = (
        "import json, sys\n"
        "import omlx.admin.routes as routes\n"
        "before_unpatched = routes._is_lazy_unpatched('REASONING_EFFORT_PROMPTS')\n"
        "imported_before = 'omlx.patches.deepseek_v4.chat_template_v4' in sys.modules\n"
        "routes.REASONING_EFFORT_PROMPTS = {}\n"
        "after_patch = routes._is_lazy_unpatched('REASONING_EFFORT_PROMPTS')\n"
        "imported_after_patch = 'omlx.patches.deepseek_v4.chat_template_v4' in sys.modules\n"
        "bf16_in_dict_before = 'checkpoint_has_bf16_leaves' in routes.__dict__\n"
        "bf16_unpatched = routes._is_lazy_unpatched('checkpoint_has_bf16_leaves')\n"
        "bf16_in_dict_after_check = 'checkpoint_has_bf16_leaves' in routes.__dict__\n"
        "routes.checkpoint_has_bf16_leaves = lambda *a, **kw: False\n"
        "bf16_after_patch = routes._is_lazy_unpatched('checkpoint_has_bf16_leaves')\n"
        "print(json.dumps({\n"
        "    'before_unpatched': before_unpatched,\n"
        "    'imported_before': imported_before,\n"
        "    'after_patch': after_patch,\n"
        "    'imported_after_patch': imported_after_patch,\n"
        "    'bf16_in_dict_before': bf16_in_dict_before,\n"
        "    'bf16_unpatched': bf16_unpatched,\n"
        "    'bf16_in_dict_after_check': bf16_in_dict_after_check,\n"
        "    'bf16_after_patch': bf16_after_patch,\n"
        "}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    result = json.loads(proc.stdout.strip())
    assert result["before_unpatched"] is True
    assert result["imported_before"] is False
    assert result["after_patch"] is False
    assert result["imported_after_patch"] is False
    assert result["bf16_in_dict_before"] is False
    assert result["bf16_unpatched"] is True
    assert result["bf16_in_dict_after_check"] is False
    assert result["bf16_after_patch"] is False
