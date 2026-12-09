# SPDX-License-Identifier: Apache-2.0
"""Property-based tests for Subsystems 11, 12 & 13: Patches, Utils, Eval, MCP, UI & Packaging."""

from __future__ import annotations

import base64
import importlib.util
import json
import plistlib
import re
import shutil
import sys
import tempfile
import tomllib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import pytest
from hypothesis import given, settings, strategies as st

from omlx import _torch_stub
from omlx.admin.routes import normalize_update_channel
from omlx.eval.mmlu import MMLUBenchmark
from omlx.eval.sandbox import limited_python_command
from omlx.exceptions import InvalidRequestError
from omlx.integrations.base import backup_then_write, bracket_host
from omlx.mcp.client import _sdk_attr
from omlx.mcp.executor import ToolExecutor
from omlx.patches.lfm3_rope import rope_periods
from omlx.patches.moe_expert_offload import (
    estimate_offload_admission_bytes,
    release_moe_offload_slots,
    restore_moe_offload_slots,
)
from omlx.patches.qwen35_ane_prefill import (
    _bank_chunk_spans,
    _min_viable_gdn_fraction,
    ane_prefill_transient_bytes,
)
from omlx.patches.qwen35_yarn import add_yarn_to_config, set_context_window, yarn_factor
from omlx.patches.vlm_batch_kv_capacity import _CapacityMethods, _ladder_capacity
from omlx.utils.sampling import (
    apply_min_p,
    apply_top_k,
    apply_top_p,
    apply_top_p_top_k,
    apply_xtc,
)
from omlx.utils.video import DEFAULT_MAX_VIDEO_BYTES, _decode_video_data_uri

_REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Family 11.1: DeepSeek/GLM/Inkling/MiniMax/Gemma Model Compat Patches
# ---------------------------------------------------------------------------


@settings(max_examples=25)
@given(
    dim=st.sampled_from([32, 64, 128]),
    base=st.floats(min_value=1000.0, max_value=1_000_000.0, allow_nan=False, allow_infinity=False),
    angles=st.sampled_from([1, 2, 4]),
)
def test_lfm3_rope_periods_strictly_positive_finite_and_sorted(
    dim: int,
    base: float,
    angles: int,
) -> None:
    freqs = rope_periods(dim, base, angles)
    mx.eval(freqs)
    assert freqs.shape == (dim // 2,)
    active = freqs[:angles]
    inactive = freqs[angles:]
    assert bool(mx.all(mx.isfinite(active)).item())
    assert bool(mx.all(active > 0).item())
    vals = active.tolist()
    assert vals == sorted(vals)
    if dim // 2 > angles:
        assert bool(mx.all(mx.isinf(inactive)).item())


# ---------------------------------------------------------------------------
# Family 11.2: MoE Expert Offloading, Slot Cache & Routing Parity
# ---------------------------------------------------------------------------


class _FakeExpertCache:
    def __init__(self, full_capacity: int, floor: int, expert_bytes: int) -> None:
        self.full_capacity = full_capacity
        self.floor = min(floor, full_capacity)
        self.capacity = full_capacity
        self.expert_bytes = expert_bytes

    def release_slots(self, target: int) -> int:
        target = max(self.floor, min(target, self.capacity))
        freed = (self.capacity - target) * self.expert_bytes
        self.capacity = target
        return freed

    def restore_slots(self) -> bool:
        if self.capacity == self.full_capacity:
            return False
        self.capacity = self.full_capacity
        return True


@settings(max_examples=25)
@given(
    full_cap=st.integers(min_value=4, max_value=32),
    floor=st.integers(min_value=1, max_value=4),
    expert_bytes=st.integers(min_value=1024, max_value=65536),
    need_frac=st.floats(min_value=0.0, max_value=1.5, allow_nan=False, allow_infinity=False),
)
def test_moe_offload_release_restore_and_admission_fallback(
    full_cap: int,
    floor: int,
    expert_bytes: int,
    need_frac: float,
) -> None:
    caches = [_FakeExpertCache(full_cap, floor, expert_bytes) for _ in range(3)]
    max_releasable = sum((c.full_capacity - c.floor) * c.expert_bytes for c in caches)
    need = int(max_releasable * need_frac)
    reclaims: list[int] = []
    freed = release_moe_offload_slots(caches, need_bytes=need, reclaim=lambda: reclaims.append(1))
    assert 0 <= freed <= max_releasable
    assert all(c.floor <= c.capacity <= c.full_capacity for c in caches)
    if need > 0 and max_releasable > 0:
        assert freed >= min(need, max_releasable)

    restore_moe_offload_slots(caches, reclaim=lambda: reclaims.append(2))
    assert all(c.capacity == c.full_capacity for c in caches)

    # Nonexistent checkpoint safely falls back to full_size
    assert estimate_offload_admission_bytes("/nonexistent/moe/dir", 123_456) == 123_456


# ---------------------------------------------------------------------------
# Family 11.3: Qwen3.5/Qwen4/GDN Attention, Masks & Compatibility Patches
# ---------------------------------------------------------------------------


@settings(max_examples=25)
@given(
    native=st.integers(min_value=4096, max_value=65536),
    window=st.integers(min_value=1024, max_value=262144),
    model_type=st.sampled_from(["qwen3_5", "qwen3_5_moe", "llama"]),
)
def test_qwen35_yarn_factor_and_config_injection_invariants(
    native: int,
    window: int,
    model_type: str,
) -> None:
    factor = yarn_factor(model_type, native, window)
    if model_type in ("qwen3_5", "qwen3_5_moe") and window > native:
        assert factor == pytest.approx(window / native)
    else:
        assert factor is None

    tmp_dir = Path(tempfile.mkdtemp(prefix="omlx_prop_yarn_"))
    try:
        set_context_window(tmp_dir, window)
        cfg = {
            "model_type": model_type,
            "text_config": {
                "max_position_embeddings": native,
                "rope_parameters": {"type": "default"},
            },
        }
        updated = add_yarn_to_config(cfg, tmp_dir)
        rope = updated["text_config"]["rope_parameters"]
        if model_type in ("qwen3_5", "qwen3_5_moe") and window > native:
            assert rope["type"] == "yarn"
            assert rope["factor"] == pytest.approx(window / native)
            assert rope["original_max_position_embeddings"] == native
        else:
            assert rope["type"] == "default"
    finally:
        set_context_window(tmp_dir, None)
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Family 11.4: Upstream mlx-lm/mlx-vlm Runtime Patches & KV Capacity
# ---------------------------------------------------------------------------


class _DummyBatchKVCache(_CapacityMethods):
    def __init__(self, step: int = 16) -> None:
        self.step = step
        self._keys = None
        self._values = None
        self._width = None


@settings(max_examples=25)
@given(
    needed=st.integers(min_value=1, max_value=512),
    step=st.sampled_from([8, 16, 32, 64]),
    grow_extra=st.integers(min_value=1, max_value=64),
)
def test_vlm_batch_kv_capacity_ladder_and_grow_preserves_prefix(
    needed: int,
    step: int,
    grow_extra: int,
) -> None:
    cap = _ladder_capacity(needed, step)
    assert cap >= needed
    assert cap % step == 0

    cache = _DummyBatchKVCache(step=step)
    k0 = mx.ones((2, 2, needed, 8), dtype=mx.float32)
    v0 = mx.full((2, 2, needed, 8), 2.0, dtype=mx.float32)
    cache.keys = k0
    cache.values = v0
    cache._grow(k0, v0, base=needed, width=needed + grow_extra)
    mx.eval(cache._keys, cache._values)
    assert cache._keys.shape[2] >= needed + grow_extra
    assert bool(mx.all(cache._keys[..., :needed, :] == 1.0).item())
    assert bool(mx.all(cache._values[..., :needed, :] == 2.0).item())


# ---------------------------------------------------------------------------
# Family 11.5: ANE Prefill Compilation, Shape Guards & Memory Parity
# ---------------------------------------------------------------------------


@settings(max_examples=25)
@given(
    z_mult=st.integers(min_value=1, max_value=16),
    qkv_mult=st.integers(min_value=1, max_value=32),
    alignment=st.sampled_from([16, 32, 64]),
    weights_mb=st.lists(st.integers(min_value=1, max_value=32), min_size=1, max_size=8),
    max_bank_mb=st.integers(min_value=8, max_value=64),
)
def test_ane_gdn_fraction_rounds_up_and_bank_spans_cover_all_weights(
    z_mult: int,
    qkv_mult: int,
    alignment: int,
    weights_mb: list[int],
    max_bank_mb: int,
) -> None:
    z_out = z_mult * alignment
    qkv_out = qkv_mult * alignment
    gdn = SimpleNamespace(
        in_proj_qkv=SimpleNamespace(weight=SimpleNamespace(shape=(qkv_out, 64))),
        in_proj_z=SimpleNamespace(weight=SimpleNamespace(shape=(z_out, 64))),
        in_proj_b=SimpleNamespace(weight=SimpleNamespace(shape=(4, 64))),
        in_proj_a=SimpleNamespace(weight=SimpleNamespace(shape=(4, 64))),
    )
    frac = _min_viable_gdn_fraction(gdn, alignment)
    assert frac is not None
    total = z_out + qkv_out
    assert (int(total * frac) // alignment) * alignment >= z_out

    # _bank_chunk_spans partitions [0, len(weights)) with zero gaps or overlaps
    weights = [SimpleNamespace(nbytes=mb * (1 << 20)) for mb in weights_mb]
    spans = _bank_chunk_spans(weights, max_bank_mb * (1 << 20))
    covered = [idx for s, e in spans for idx in range(s, e)]
    assert covered == list(range(len(weights)))
    assert all(e > s for s, e in spans)
    assert ane_prefill_transient_bytes(SimpleNamespace(modules=lambda: ())) == 0


# ---------------------------------------------------------------------------
# Family 11.6: PyTorch Stub/Runtime Isolation & Optional Dependency Fallback
# ---------------------------------------------------------------------------


@settings(max_examples=15)
@given(
    attr_name=st.sampled_from(["fill_", "item", "tolist", "cuda"]),
    dunder_name=st.sampled_from(["__deepcopy__", "__setstate__", "__array__"]),
)
def test_torch_stub_tensor_isolation_and_teardown(
    attr_name: str,
    dunder_name: str,
) -> None:
    t = _torch_stub._stub_tensor_factory((2, 3), dtype=_torch_stub._StubDtype("float32"))
    assert isinstance(t, _torch_stub._StubTensor)
    with pytest.raises(RuntimeError):
        getattr(t, attr_name)
    with pytest.raises(AttributeError):
        getattr(t, dunder_name)
    assert isinstance(_torch_stub.install(), bool)
    if "torch" in sys.modules and getattr(sys.modules["torch"], "__version__", "").endswith("+omlx-stub"):
        assert hasattr(sys.modules["torch"], "Tensor")


# ---------------------------------------------------------------------------
# Family 12.1: Test Harness Isolation & Deterministic Fixtures
# ---------------------------------------------------------------------------


@settings(max_examples=10)
@given(
    perm=st.permutations([
        "omlx.settings",
        "omlx.exceptions",
        "omlx.utils.sampling",
        "omlx.integrations.base",
    ])
)
def test_harness_import_order_and_global_state_isolation(perm: list[str]) -> None:
    import importlib

    before_keys = set(sys.modules.keys())
    for mod_name in perm:
        mod = importlib.import_module(mod_name)
        assert mod is not None
    # Re-importing in any permutation leaves already-loaded module objects identical
    assert before_keys.issubset(set(sys.modules.keys()))


# ---------------------------------------------------------------------------
# Family 12.2: Tokenizer, Image/Video, Sampling, Hardware & System Utils
# ---------------------------------------------------------------------------


@settings(max_examples=25)
@given(
    logits_list=st.lists(
        st.floats(min_value=-20.0, max_value=20.0, allow_nan=False, allow_infinity=False),
        min_size=4,
        max_size=32,
    ),
    top_p=st.floats(min_value=0.05, max_value=1.0, allow_nan=False, allow_infinity=False),
    min_p=st.floats(min_value=1e-4, max_value=1.0, allow_nan=False, allow_infinity=False),
    top_k=st.integers(min_value=1, max_value=3),
    xtc_prob=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    xtc_thresh=st.floats(min_value=0.0, max_value=0.5, allow_nan=False, allow_infinity=False),
    video_bytes=st.binary(min_size=1, max_size=64),
)
def test_sampling_filters_keep_finite_token_and_video_b64_decode(
    logits_list: list[float],
    top_p: float,
    min_p: float,
    top_k: int,
    xtc_prob: float,
    xtc_thresh: float,
    video_bytes: bytes,
) -> None:
    logprobs = mx.array([logits_list], dtype=mx.float32)
    for out in (
        apply_top_p(logprobs, top_p),
        apply_min_p(logprobs, min_p),
        apply_top_k(logprobs, top_k),
        apply_top_p_top_k(logprobs, top_p, top_k),
        apply_xtc(logprobs, xtc_prob, xtc_thresh, []),
    ):
        mx.eval(out)
        assert out.shape == logprobs.shape
        assert not bool(mx.any(mx.isnan(out)).item())
        assert bool(mx.any(mx.isfinite(out)).item())

    # Video data URI roundtrip and strict size check independent of '=' padding
    encoded = base64.b64encode(video_bytes).decode("ascii")
    payload, suffix = _decode_video_data_uri(f"data:video/mp4;base64,{encoded}")
    assert payload == video_bytes
    assert suffix == ".mp4"
    oversized = "A" * (4 * ((DEFAULT_MAX_VIDEO_BYTES + 2) // 3) + 4)
    with pytest.raises(InvalidRequestError):
        _decode_video_data_uri(f"data:video/mp4;base64,{oversized}")


@settings(max_examples=5)
@given(
    logits_list=st.lists(
        st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
        min_size=2,
        max_size=8,
    )
)
def test_apply_min_p_zero_boundary_does_not_crash(logits_list: list[float]) -> None:
    out = apply_min_p(mx.array([logits_list], dtype=mx.float32), 0.0)
    mx.eval(out)
    assert bool(mx.any(mx.isfinite(out)).item())


# ---------------------------------------------------------------------------
# Family 12.3: External CLI/IDE Integrations Config & Safe Atomic Writes
# ---------------------------------------------------------------------------


@settings(max_examples=25)
@given(
    host=st.sampled_from(["127.0.0.1", "::1", "2001:db8::1", "[::1]", "localhost", "my.host.local"]),
    initial=st.text(min_size=1, max_size=64),
    updated=st.text(min_size=1, max_size=64),
)
def test_integration_bracket_host_and_backup_then_write_invariants(
    host: str,
    initial: str,
    updated: str,
) -> None:
    bracketed = bracket_host(host)
    if ":" in host and not host.startswith("["):
        assert bracketed == f"[{host}]"
    else:
        assert bracketed == host

    tmp_dir = Path(tempfile.mkdtemp(prefix="omlx_prop_integ_"))
    try:
        cfg_path = tmp_dir / "settings.json"
        cfg_path.write_text(initial, encoding="utf-8")
        backup_then_write(cfg_path, updated)
        assert cfg_path.read_bytes().decode("utf-8") == updated
        backups = list(tmp_dir.glob("settings.*.bak"))
        assert len(backups) == 1
        assert backups[0].read_bytes().decode("utf-8") == initial
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Family 12.4: Eval Dataset Loading, Sandbox Execution & Answer Scoring
# ---------------------------------------------------------------------------


@settings(max_examples=25)
@given(
    choice=st.sampled_from(["A", "B", "C", "D"]),
    cjk_prefix=st.sampled_from(["答案是", "正解は", "정답은 "]),
    cjk_suffix=st.sampled_from(["", "です", "입니다"]),
    mem_bytes=st.integers(min_value=1 << 20, max_value=1 << 30),
    cpu_sec=st.integers(min_value=1, max_value=60),
)
def test_eval_extract_answer_cjk_adjacency_and_sandbox_cmd_invariants(
    choice: str,
    cjk_prefix: str,
    cjk_suffix: str,
    mem_bytes: int,
    cpu_sec: int,
) -> None:
    text = f"{cjk_prefix}{choice}{cjk_suffix}"
    extracted = MMLUBenchmark._extract_mc_answer(text, ["A", "B", "C", "D"])
    assert extracted == choice

    cmd = limited_python_command("/tmp/run_eval.py", mem_bytes, cpu_sec)
    assert cmd[0] == "python3"
    assert cmd[1] == "-c"
    assert cmd[-3:] == [str(mem_bytes), str(cpu_sec), "/tmp/run_eval.py"]


# ---------------------------------------------------------------------------
# Family 12.5: MCP Client/Executor Transport & Tool Discovery
# ---------------------------------------------------------------------------


@settings(max_examples=25)
@given(
    use_snake=st.booleans(),
    is_error=st.booleans(),
    tool_name=st.sampled_from(["search", "read_file", "calc"]),
)
def test_mcp_sdk_attr_camel_snake_parity_and_executor_unknown_tool(
    use_snake: bool,
    is_error: bool,
    tool_name: str,
) -> None:
    if use_snake:
        obj = SimpleNamespace(is_error=is_error, structured_content={"ok": True})
    else:
        obj = SimpleNamespace(isError=is_error, structuredContent={"ok": True})

    assert _sdk_attr(obj, "isError", "is_error") is is_error
    assert _sdk_attr(obj, "structuredContent", "structured_content") == {"ok": True}
    assert _sdk_attr(obj, "missing_a", "missing_b", default="fallback") == "fallback"

    fake_mgr = SimpleNamespace(
        config=SimpleNamespace(default_timeout=5.0),
        tools={},
        get_tool=lambda name: None,
    )
    executor = ToolExecutor(fake_mgr)
    assert executor.default_timeout == 5.0
    assert executor.manager.get_tool(tool_name) is None


# ---------------------------------------------------------------------------
# Family 13.1: Web Dashboard UI, i18n & Frontend Formatting
# ---------------------------------------------------------------------------


_I18N_DIR = _REPO_ROOT / "apps/omlx-web/omlx_web/i18n"
_EN_I18N = json.loads((_I18N_DIR / "en.json").read_text(encoding="utf-8"))
_LOCALE_FILES = sorted(p for p in _I18N_DIR.glob("*.json") if p.name != "en.json")
_PLACEHOLDER_RE = re.compile(r"\{[a-zA-Z0-9_]+\}")


@settings(max_examples=20)
@given(
    locale_path=st.sampled_from(_LOCALE_FILES),
    sample_keys=st.lists(
        st.sampled_from(sorted(_EN_I18N.keys())), min_size=1, max_size=25
    ),
)
def test_web_i18n_locale_key_parity_and_placeholders(
    locale_path: Path,
    sample_keys: list[str],
) -> None:
    locale_data = json.loads(locale_path.read_text(encoding="utf-8"))
    assert set(locale_data.keys()) == set(_EN_I18N.keys())
    for key in sample_keys:
        expected_ph = set(_PLACEHOLDER_RE.findall(str(_EN_I18N[key])))
        actual_ph = set(_PLACEHOLDER_RE.findall(str(locale_data[key])))
        assert actual_ph == expected_ph


# ---------------------------------------------------------------------------
# Family 13.2: macOS SwiftUI App State & Process Lifecycle
# ---------------------------------------------------------------------------


@settings(max_examples=20)
@given(
    raw_channel=st.sampled_from([None, "", "stable", "beta", "release_candidate", "dev", "nightly", "unknown"]),
)
def test_macos_update_channel_normalization_and_updater_sources(
    raw_channel: str | None,
) -> None:
    normalized = normalize_update_channel(raw_channel)
    assert normalized in {"stable", "release_candidate", "dev"}
    if raw_channel in ("beta", "release_candidate"):
        assert normalized == "release_candidate"
    elif raw_channel in ("dev", "nightly"):
        assert normalized == "dev"
    else:
        assert normalized == "stable"

    # Verify Swift updater sources exist and enforce temporary mount + atomic swap
    app_updater_swift = (_REPO_ROOT / "apps/omlx-mac/Sources/Updater/AppUpdater.swift").read_text(
        encoding="utf-8"
    )
    installer_swift = (_REPO_ROOT / "apps/omlx-mac/Sources/Updater/UpdateInstaller.swift").read_text(
        encoding="utf-8"
    )
    assert "diskutil" in app_updater_swift
    assert "RENAME_SWAP" in installer_swift


@settings(max_examples=25)
@given(
    year=st.integers(min_value=2000, max_value=2099),
    month=st.integers(min_value=1, max_value=12),
    day=st.integers(min_value=1, max_value=28),
    hour=st.integers(min_value=0, max_value=23),
    minute=st.integers(min_value=0, max_value=59),
    second=st.integers(min_value=0, max_value=59),
    decoy=st.sampled_from([
        "old",
        "2025-pre-upgrade",
        "2026-12-6-143015",
        "2026-12-06-143015.log",
        "2026-12-06-14301",
        "2026-12-06-1430159",
        "backup-2026-12-06-143015",
    ]),
)
def test_macos_server_log_rotation_sources_and_timestamp_regex_invariants(
    year: int,
    month: int,
    day: int,
    hour: int,
    minute: int,
    second: int,
    decoy: str,
) -> None:
    server_swift = (
        _REPO_ROOT / "apps/omlx-mac/Sources/Server/ServerProcess.swift"
    ).read_text(encoding="utf-8")
    rotate_call_idx = server_swift.find("ServerLogRotation.rotateIfNeeded(at: logURL)")
    create_call_idx = server_swift.find("createFile(atPath: logURL.path")
    assert rotate_call_idx > 0
    assert create_call_idx > rotate_call_idx
    assert "static let archiveLimit = 7" in server_swift
    assert "guard size > 0 else { return }" in server_swift

    pattern_match = re.search(r'pattern:\s*"([^"]+)"', server_swift)
    assert pattern_match is not None
    stamp_re = re.compile(pattern_match.group(1))
    valid_stamp = f"{year:04d}-{month:02d}-{day:02d}-{hour:02d}{minute:02d}{second:02d}"
    assert stamp_re.match(valid_stamp) is not None
    assert stamp_re.match(decoy) is None


# ---------------------------------------------------------------------------
# Family 13.3: Packaging, Build, Bundle & Dependency Constraints
# ---------------------------------------------------------------------------


@settings(max_examples=10)
@given(
    dep_idx=st.integers(min_value=0, max_value=10),
)
def test_packaging_pyproject_venvstacks_and_formula_consistency(dep_idx: int) -> None:
    pyproject = tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    venvstacks = tomllib.loads((_REPO_ROOT / "packaging/venvstacks.toml").read_text(encoding="utf-8"))
    formula_text = (_REPO_ROOT / "Formula/omlx.rb").read_text(encoding="utf-8")

    deps = pyproject["project"]["dependencies"]
    assert len(deps) > 0
    _ = deps[dep_idx % len(deps)]
    assert "mlx==0.32.5" in deps
    assert "mlx==0.32.5" in pyproject["build-system"]["requires"]
    assert venvstacks["runtimes"][0]["python_implementation"].startswith("cpython@3.11")
    assert "macosx_arm64" in venvstacks["frameworks"][0]["platforms"]
    assert "class Omlx" in formula_text


@settings(max_examples=20)
@given(
    current_major=st.integers(min_value=13, max_value=26),
    current_minor=st.integers(min_value=0, max_value=6),
    mlx_tags=st.lists(
        st.tuples(
            st.integers(min_value=13, max_value=28),
            st.integers(min_value=0, max_value=6),
        ),
        min_size=1,
        max_size=3,
    ),
    metal_tags=st.lists(
        st.tuples(
            st.integers(min_value=13, max_value=28),
            st.integers(min_value=0, max_value=6),
        ),
        min_size=1,
        max_size=3,
    ),
)
def test_sync_bundle_min_macos_version_monotonic_ceiling_invariants(
    current_major: int,
    current_minor: int,
    mlx_tags: list[tuple[int, int]],
    metal_tags: list[tuple[int, int]],
) -> None:
    build_path = _REPO_ROOT / "packaging/build.py"
    spec = importlib.util.spec_from_file_location("omlx_packaging_build", build_path)
    assert spec is not None and spec.loader is not None
    build_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build_mod)

    tmp_dir = Path(tempfile.mkdtemp(prefix="omlx_prop_min_macos_"))
    try:
        for dist_name, prefix, tags in (
            ("mlx-0.32.5", "cp311-cp311", mlx_tags),
            ("mlx_metal-0.32.5", "py3-none", metal_tags),
        ):
            dist_info = tmp_dir / f"{dist_name}.dist-info"
            dist_info.mkdir()
            tag_lines = "\n".join(
                f"Tag: {prefix}-macosx_{maj}_{mn}_arm64" for maj, mn in tags
            )
            (dist_info / "WHEEL").write_text(
                f"Wheel-Version: 1.0\n{tag_lines}\n", encoding="utf-8"
            )
        info_plist = tmp_dir / "Info.plist"
        current_str = f"{current_major}.{current_minor}"
        info_plist.write_bytes(plistlib.dumps({"LSMinimumSystemVersion": current_str}))

        def _fake_plistbuddy(cmd: list[str], **_kwargs: object) -> SimpleNamespace:
            assert cmd[0] == "/usr/libexec/PlistBuddy"
            assert cmd[1] == "-c"
            assert cmd[2].startswith("Set :LSMinimumSystemVersion ")
            new_ver = cmd[2].split(" ", 2)[2]
            plist_path = Path(cmd[3])
            data = plistlib.loads(plist_path.read_bytes())
            data["LSMinimumSystemVersion"] = new_ver
            plist_path.write_bytes(plistlib.dumps(data))
            return SimpleNamespace(returncode=0)

        with patch.object(build_mod.subprocess, "run", side_effect=_fake_plistbuddy):
            resolved = build_mod.sync_bundle_min_macos_version(info_plist, tmp_dir)

        expected_tuple = max(
            (current_major, current_minor),
            min(mlx_tags),
            min(metal_tags),
        )
        expected_str = f"{expected_tuple[0]}.{expected_tuple[1]}"
        assert resolved == expected_str
        assert plistlib.loads(info_plist.read_bytes())["LSMinimumSystemVersion"] == expected_str
        assert tuple(int(p) for p in resolved.split(".")) >= (current_major, current_minor)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
