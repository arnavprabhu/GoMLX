"""Unit tests for centralized AdapterSwitch, Mistral Large 5 PEFT, unstarted stream lease release, and admin profile/alias invariants."""

from __future__ import annotations

import asyncio
import json
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import pytest

from omlx.lora_adapters import AdapterSwitch, _from_mistral_release
from omlx.model_profiles import filter_profile_fields
from omlx.model_settings import ModelSettings, ModelSettingsManager
from omlx.patches.mistral_large5.release import rename_module
from omlx.request import Request, SamplingParams


def _write_test_adapter(
    adapter_dir: Path,
    *,
    lora_a: mx.array,
    lora_b: mx.array,
    target_key: str = "model.layers.0.self_attn.q_proj",
    scale: float = 2.0,
) -> Path:
    adapter_dir.mkdir(parents=True, exist_ok=True)
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"lora_parameters": {"rank": int(lora_a.shape[0]), "scale": scale}})
    )
    mx.save_safetensors(
        str(adapter_dir / "adapters.safetensors"),
        {
            f"{target_key}.lora_a": lora_a,
            f"{target_key}.lora_b": lora_b,
        },
    )
    return adapter_dir


class _TinyResetLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(4, 4, bias=False)
        self.self_attn.q_proj.weight = mx.eye(4, dtype=mx.float32)
        self.reset_calls = 0

    def reset_projection_state(self) -> None:
        self.reset_calls += 1


class _TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = [_TinyResetLayer()]


def test_adapter_switch_lazy_wrapping_and_zero_reload_switching(tmp_path: Path) -> None:
    model = _TinyModel()
    orig_proj = model.layers[0].self_attn.q_proj
    switch = AdapterSwitch(model)

    a_dir = _write_test_adapter(
        tmp_path / "adapter_a",
        lora_a=mx.ones((4, 2), dtype=mx.float32),
        lora_b=mx.full((2, 4), 0.5, dtype=mx.float32),
        scale=1.0,
    )
    b_dir = _write_test_adapter(
        tmp_path / "adapter_b",
        lora_a=mx.ones((4, 2), dtype=mx.float32),
        lora_b=mx.full((2, 4), 2.0, dtype=mx.float32),
        scale=1.0,
    )

    assert switch.load(str(a_dir)) == 1
    assert switch.load(str(b_dir)) == 1
    # Lazy invariant: base model projection is untouched until an adapter is selected.
    assert model.layers[0].self_attn.q_proj is orig_proj
    assert model.layers[0].reset_calls == 0
    assert switch.active is None
    assert switch.cache_key(None) is None
    assert switch.cache_key(str(a_dir)) != switch.cache_key(str(b_dir))

    x = mx.array([[1.0, 0.0, 0.0, 0.0]], dtype=mx.float32)
    base_out = model.layers[0].self_attn.q_proj(x)
    mx.eval(base_out)

    # Selecting None while already None is a no-op.
    switch.select(None)
    assert model.layers[0].reset_calls == 0
    assert model.layers[0].self_attn.q_proj is orig_proj

    # Select adapter A -> wraps once and invalidates projection state.
    switch.select(str(a_dir))
    assert switch.active == str(a_dir)
    assert model.layers[0].reset_calls == 1
    out_a = model.layers[0].self_attn.q_proj(x)
    mx.eval(out_a)
    # x @ I + (x @ ones(4,2)) @ full(2,4, 0.5) = [1,0,0,0] + [1,1,1,1]
    assert mx.allclose(out_a, base_out + 1.0, atol=1e-5).item()

    # Re-selecting A is an O(1) no-op (no reset_projection_state call).
    switch.select(str(a_dir))
    assert model.layers[0].reset_calls == 1

    # Switch A -> B
    switch.select(str(b_dir))
    assert switch.active == str(b_dir)
    assert model.layers[0].reset_calls == 2
    out_b = model.layers[0].self_attn.q_proj(x)
    mx.eval(out_b)
    assert mx.allclose(out_b, base_out + 4.0, atol=1e-5).item()

    # Switch B -> base (None)
    switch.select(None)
    assert switch.active is None
    assert model.layers[0].reset_calls == 3
    out_base_again = model.layers[0].self_attn.q_proj(x)
    mx.eval(out_base_again)
    assert mx.allclose(out_base_again, base_out, atol=1e-5).item()

    # sync() removes B and keeps A.
    failures = switch.sync([str(a_dir)])
    assert failures == {}
    assert switch.has_adapter(str(a_dir))
    assert not switch.has_adapter(str(b_dir))


def test_mistral_large5_peft_remapping_and_width_validation(tmp_path: Path) -> None:
    from omlx.lora_adapters import AdapterError, _pairs, _read_spec

    assert rename_module("attention.wo") == "self_attn.o_proj"
    assert rename_module("ffn.ffn.w1") == "mlp.w1"
    assert rename_module("shared_experts.w2") == "mlp.shared_experts.w2"

    # Build a PEFT adapter using Mistral Large 5 release keys (attention.wo)
    peft_dir = tmp_path / "mistral_peft"
    peft_dir.mkdir()
    (peft_dir / "adapter_config.json").write_text(
        json.dumps({"r": 2, "lora_alpha": 2, "peft_type": "LORA"})
    )
    mx.save_safetensors(
        str(peft_dir / "adapter_model.safetensors"),
        {
            "base_model.model.layers.0.attention.wo.lora_A.weight": mx.ones((2, 8)),
            "base_model.model.layers.0.attention.wo.lora_B.weight": mx.ones((8, 2)),
        },
    )
    spec = _read_spec(peft_dir)
    loaded = mx.load(str(spec.weights))
    assert isinstance(loaded, dict)
    weights: dict[str, mx.array] = loaded
    pairs = _pairs(spec, {k: list(v.shape) for k, v in weights.items()})

    class _MistralLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.o_proj = nn.Linear(8, 8, bias=False)
            self.self_attn.qkv_proj = nn.Linear(8, 16, bias=False)
            self.self_attn.q_size = 8
            self.self_attn.k_size = 4
            self.self_attn.v_size = 4

    class _MistralModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model_type = "mistral_large5"
            self.layers = [_MistralLayer()]
            self.args = SimpleNamespace(
                model_type="mistral_large5",
                text_config={
                    "model_type": "mistral_large5",
                    "num_attention_heads": 2,
                    "num_key_value_heads": 1,
                    "head_dim": 4,
                },
            )

    model = _MistralModel()
    model_layers: list[nn.Module] = list(model.layers)
    plan, remaining = _from_mistral_release(
        model, spec, pairs, weights, model_layers, allow_wrapped=True
    )
    assert len(plan) == 1
    assert remaining == {}

    # Width mismatch on fused wq raises AdapterError.
    bad_dir = tmp_path / "mistral_bad_fused"
    bad_dir.mkdir()
    (bad_dir / "adapter_config.json").write_text(
        json.dumps({"r": 2, "lora_alpha": 2, "peft_type": "LORA"})
    )
    mx.save_safetensors(
        str(bad_dir / "adapter_model.safetensors"),
        {
            "base_model.model.layers.0.attention.wq.lora_A.weight": mx.ones((2, 8)),
            "base_model.model.layers.0.attention.wq.lora_B.weight": mx.ones((10, 2)),
        },
    )
    bad_spec = _read_spec(bad_dir)
    bad_loaded = mx.load(str(bad_spec.weights))
    assert isinstance(bad_loaded, dict)
    bad_weights: dict[str, mx.array] = bad_loaded
    bad_pairs = _pairs(bad_spec, {k: list(v.shape) for k, v in bad_weights.items()})
    with pytest.raises((AdapterError, ValueError)):
        _from_mistral_release(
            model, bad_spec, bad_pairs, bad_weights, model_layers, allow_wrapped=True
        )


def test_lora_adapters_does_not_eagerly_import_mistral_patch() -> None:
    # Ensure top-level module does not bind mistral_large5 at import time.
    import omlx.lora_adapters as la

    assert "mistral_large5" not in la.__dict__
    assert "rename_module" not in la.__dict__


def test_request_lora_cache_keys_isolate_prefix_and_vlm_ranges() -> None:
    req_base = Request(
        request_id="r-base",
        prompt="hi",
        sampling_params=SamplingParams(max_tokens=4),
        prompt_token_ids=[1, 2, 3, 4],
    )
    req_lora = Request(
        request_id="r-lora",
        prompt="hi",
        sampling_params=SamplingParams(max_tokens=4),
        prompt_token_ids=[1, 2, 3, 4],
        lora_adapter="/tmp/a",
        lora_cache_keys=("lora:abc123",),
        vlm_image_hash="img:1",
        vlm_cache_key_start=2,
        vlm_cache_key_ranges=[(2, "img:1")],
    )
    assert req_base.vlm_extra_keys_for_cache is None
    assert req_lora.vlm_extra_keys_for_cache == ("lora:abc123", "img:1")
    assert req_lora.vlm_extra_key_token_start_for_cache == 0
    assert req_lora.vlm_extra_key_ranges_for_cache == [
        (0, ("lora:abc123",)),
        (2, ("lora:abc123", "img:1")),
    ]


@pytest.mark.asyncio
async def test_cleanup_streaming_response_releases_lease_when_unstarted() -> None:
    from omlx.server import _CleanupStreamingResponse

    released = 0

    async def on_unstarted() -> None:
        nonlocal released
        released += 1

    async def never_entered():
        yield b"chunk"

    resp = _CleanupStreamingResponse(never_entered(), on_unstarted=on_unstarted)

    async def failing_send(message) -> None:
        raise RuntimeError("client disconnected before response start")

    async def dummy_receive():
        return {"type": "http.disconnect"}

    with pytest.raises(RuntimeError, match="client disconnected"):
        await resp({"type": "http"}, dummy_receive, failing_send)

    assert released == 1
    # Idempotent: calling cleanup again does not double-release.
    await resp.cleanup_if_unstarted()
    assert released == 1


@pytest.mark.asyncio
async def test_cleanup_streaming_response_skips_unstarted_hook_once_started() -> None:
    from omlx.server import _CleanupStreamingResponse

    unstarted_calls = 0

    async def on_unstarted() -> None:
        nonlocal unstarted_calls
        unstarted_calls += 1

    async def body():
        yield b"ok"

    resp = _CleanupStreamingResponse(body(), on_unstarted=on_unstarted)
    sent: list[dict] = []

    async def send(message) -> None:
        sent.append(message)

    async def receive():
        await asyncio.sleep(3600)
        return {"type": "http.disconnect"}

    await resp({"type": "http"}, receive, send)
    assert unstarted_calls == 0
    assert any(m.get("body") == b"ok" for m in sent)


def test_engine_pool_shared_lora_eligibility_and_signature() -> None:
    from omlx.engine_pool import EngineEntry, EnginePool

    class _TestPool(EnginePool):
        def _distributed_deployment_for_entry(self, entry: EngineEntry) -> Any:
            return None

        @staticmethod
        def _entry_is_diffusion_model(entry: EngineEntry) -> bool:
            return entry.config_model_type == "flux"

    pool = _TestPool.__new__(_TestPool)
    pool._entries = {}
    pool._settings_manager = None

    llm = EngineEntry(
        model_id="qwen-llm",
        model_path="/tmp/qwen-llm",
        model_type="llm",
        engine_type="batched",
        estimated_size=1,
    )
    vlm = EngineEntry(
        model_id="qwen-vlm",
        model_path="/tmp/qwen-vlm",
        model_type="vlm",
        engine_type="vlm",
        estimated_size=1,
    )
    voice = EngineEntry(
        model_id="omni-voice",
        model_path="/tmp/omni-voice",
        model_type="vlm",
        engine_type="vlm",
        estimated_size=1,
        realtime_voice=True,
    )
    diffusion = EngineEntry(
        model_id="flux-diff",
        model_path="/tmp/flux-diff",
        model_type="vlm",
        engine_type="vlm",
        estimated_size=1,
        config_model_type="flux",
    )
    pool._entries = {
        "qwen-llm": llm,
        "qwen-vlm": vlm,
        "omni-voice": voice,
        "flux-diff": diffusion,
    }

    assert pool._supports_shared_lora(llm) is True
    assert pool._supports_shared_lora(vlm) is True
    assert pool._supports_shared_lora(voice) is False
    assert pool._supports_shared_lora(diffusion) is False

    base_s = ModelSettings(lora_adapter=None)
    lora_s = ModelSettings(lora_adapter="/tmp/adapter-a")
    # Shared-LoRA models share the same signature across base and adapter profiles.
    assert pool._engine_runtime_signature(
        "qwen-llm", base_s
    ) == pool._engine_runtime_signature("qwen-llm", lora_s)
    assert pool._engine_runtime_signature(
        "qwen-vlm", base_s
    ) == pool._engine_runtime_signature("qwen-vlm", lora_s)
    # Non-eligible models still include lora_adapter in the signature.
    assert pool._engine_runtime_signature(
        "omni-voice", base_s
    ) != pool._engine_runtime_signature("omni-voice", lora_s)


def test_explicit_lora_adapter_null_clears_base_and_case_insensitive_alias(
    tmp_path: Path,
) -> None:
    assert filter_profile_fields({"lora_adapter": None, "temperature": None}) == {
        "lora_adapter": None
    }
    assert filter_profile_fields({"lora_adapter": ""}) == {"lora_adapter": None}

    mgr = ModelSettingsManager(tmp_path)
    mgr.set_settings(
        "qwen-base",
        ModelSettings(model_alias="MyModel", lora_adapter="/tmp/base-lora"),
    )
    assert mgr.get_model_id_for_alias("mymodel") == "qwen-base"
    assert mgr.get_model_id_for_alias("MYMODEL") == "qwen-base"

    mgr.save_profile(
        model_id="qwen-base",
        name="clean-base",
        display_name="Clean Base",
        description="",
        settings={"lora_adapter": None},
        expose_as_model=True,
    )
    resolved = mgr.get_exposed_profile_runtime_settings_for_request(
        "MYMODEL:clean-base"
    )
    assert resolved is not None
    base_id, runtime_settings = resolved
    assert base_id == "qwen-base"
    assert runtime_settings.lora_adapter is None


@pytest.mark.asyncio
async def test_sync_lora_adapters_retains_adapter_used_by_active_batches(
    tmp_path: Path,
) -> None:
    from omlx.engine.batched import BatchedEngine
    from omlx.scheduler import Scheduler

    model = _TinyModel()
    switch = AdapterSwitch(model)
    a_dir = _write_test_adapter(
        tmp_path / "adapter_a",
        lora_a=mx.ones((4, 2), dtype=mx.float32),
        lora_b=mx.full((2, 4), 0.5, dtype=mx.float32),
        scale=1.0,
    )
    b_dir = _write_test_adapter(
        tmp_path / "adapter_b",
        lora_a=mx.ones((4, 2), dtype=mx.float32),
        lora_b=mx.full((2, 4), 2.0, dtype=mx.float32),
        scale=2.0,
    )
    switch.load(str(a_dir))
    switch.load(str(b_dir))
    switch.select(str(a_dir))

    running_req = Request(
        request_id="r-a",
        prompt="a",
        sampling_params=SamplingParams(max_tokens=1),
        prompt_token_ids=[1],
        lora_adapter=str(a_dir),
    )
    prefilling_req = Request(
        request_id="p-a",
        prompt="a",
        sampling_params=SamplingParams(max_tokens=1),
        prompt_token_ids=[1],
        lora_adapter=str(a_dir),
    )
    scheduler: Any = Scheduler.__new__(Scheduler)
    scheduler.running = {"r-a": running_req}
    scheduler.prefilling = deque()
    scheduler.set_adapter_switch(switch)

    engine: Any = BatchedEngine.__new__(BatchedEngine)
    engine._adapter_switch = switch
    engine._engine = SimpleNamespace(engine=SimpleNamespace(scheduler=scheduler))

    # The adapter referenced by a running batch must survive sync().
    failures = await engine.sync_lora_adapters([str(b_dir)])
    assert failures == {}
    assert switch.has_adapter(str(a_dir))
    assert switch.has_adapter(str(b_dir))
    assert switch.active == str(a_dir)

    # The same protection applies to chunked prefills.
    scheduler.running = {}
    scheduler.prefilling = deque([prefilling_req])
    await engine.sync_lora_adapters([str(b_dir)])
    assert switch.has_adapter(str(a_dir))
    assert switch.active == str(a_dir)

    # Once no active batch references it, the next sync drops it.
    scheduler.prefilling = deque()
    await engine.sync_lora_adapters([str(b_dir)])
    assert not switch.has_adapter(str(a_dir))
    assert switch.has_adapter(str(b_dir))


@pytest.mark.asyncio
async def test_admin_routes_sync_model_lora_adapters_on_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import AsyncMock, MagicMock

    from omlx.admin import routes as admin_routes
    from omlx.engine_pool import EngineEntry, EnginePool
    from omlx.model_settings import ModelSettingsManager

    mgr = ModelSettingsManager(tmp_path)
    mgr.set_settings("m1", ModelSettings())
    mgr.save_profile(
        model_id="m1",
        name="coding",
        display_name="Coding",
        description="",
        settings={"temperature": 0.1},
        expose_as_model=True,
    )
    pool: Any = EnginePool()
    pool._entries["m1"] = EngineEntry(
        model_id="m1",
        model_path=str(tmp_path),
        model_type="llm",
        engine_type="batched",
        estimated_size=1,
    )
    sync = AsyncMock(return_value={})
    pool.sync_model_lora_adapters = sync
    monkeypatch.setattr(admin_routes, "_get_settings_manager", lambda: mgr)
    monkeypatch.setattr(admin_routes, "_get_engine_pool", lambda: pool)
    monkeypatch.setattr(admin_routes, "_get_server_state", lambda: MagicMock())

    await admin_routes.update_model_profile(
        "m1",
        "coding",
        admin_routes.UpdateProfileRequest(display_name="Coding 2"),
        is_admin=True,
    )
    sync.assert_awaited_once_with("m1")

    await admin_routes.delete_model_profile("m1", "coding", is_admin=True)
    assert sync.await_count == 2
    assert sync.await_args_list[-1].args == ("m1",)

    await admin_routes.update_model_settings(
        "m1",
        admin_routes.ModelSettingsRequest(temperature=0.25),
        is_admin=True,
    )
    assert sync.await_count == 3
    assert sync.await_args_list[-1].args == ("m1",)


def test_schedule_waiting_does_not_latch_adapter_on_rejected_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import nullcontext
    from itertools import count
    from unittest.mock import MagicMock, patch

    from omlx.scheduler import (
        Scheduler,
        SchedulerConfig,
        _PreflightRejection,
    )

    model = MagicMock()
    model.layers = []
    del model._omlx_prefill
    tokenizer = MagicMock()
    tokenizer.eos_token_id = 2
    scheduler: Any = Scheduler(
        model=model,
        tokenizer=tokenizer,
        config=SchedulerConfig(
            max_num_seqs=8,
            prefill_step_size=4,
            chunked_prefill=True,
            paged_cache_block_size=0,
        ),
    )
    scheduler.batch_generator = MagicMock()
    uids = count(42)
    scheduler.batch_generator.insert.side_effect = lambda *a, **k: [next(uids)]
    scheduler._current_sampler_params = ()
    select_adapter = MagicMock()
    scheduler._ensure_batch_generator = MagicMock()
    scheduler._select_adapter_for = select_adapter

    def _preflight_memory_check(req: Request) -> _PreflightRejection | None:
        if req.request_id == "rejected":
            return _PreflightRejection(
                message="too large", estimated_bytes=2048, limit_bytes=1024
            )
        return None

    scheduler._preflight_memory_check = _preflight_memory_check
    scheduler._try_schedule_vlm_mtp = MagicMock(return_value=False)
    scheduler._record_prefix_cache_result = MagicMock()
    scheduler._dflash_prepare_request = MagicMock()
    scheduler._stop_sequences_for_insert = MagicMock(return_value=MagicMock())
    scheduler._dflash_bind_uid = MagicMock()

    rejected = Request(
        request_id="rejected",
        prompt=[1],
        sampling_params=SamplingParams(max_tokens=1),
        prompt_token_ids=[1],
        num_prompt_tokens=1,
        lora_adapter="/tmp/adapter-a",
    )
    accepted = Request(
        request_id="accepted",
        prompt=[1],
        sampling_params=SamplingParams(max_tokens=1),
        prompt_token_ids=[1],
        num_prompt_tokens=1,
        lora_adapter="/tmp/adapter-b",
    )
    scheduler.waiting.append(rejected)
    scheduler.waiting.append(accepted)
    scheduler.requests = {
        rejected.request_id: rejected,
        accepted.request_id: accepted,
    }

    with (
        patch("omlx.scheduler.mx.stream", nullcontext),
        patch("omlx.scheduler._block_drafter_for", return_value=None),
    ):
        scheduled, rejected_outputs = scheduler._schedule_waiting()

    assert [request.request_id for request in scheduled] == ["accepted"]
    assert [output.request_id for output in rejected_outputs] == ["rejected"]
    # A rejected request must not select or latch its adapter for the batch.
    select_adapter.assert_called_once_with("/tmp/adapter-b")
