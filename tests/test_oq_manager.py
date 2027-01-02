# SPDX-License-Identifier: Apache-2.0
"""Tests for the OQManager admin component."""

import json
import shutil
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest

import omlx.admin.routes as admin_routes
from omlx.admin import oq_manager
from omlx.admin.oq_manager import OQManager, QuantStatus, QuantTask
from omlx.model_settings import ModelSettings, ModelSettingsManager


@pytest.fixture
def fp_model_dir(tmp_path):
    """One directory with a full-precision (quantizable) source model."""
    d = tmp_path / "models1"
    d.mkdir()
    model = d / "Llama-3B"
    model.mkdir()
    (model / "config.json").write_text(
        json.dumps(
            {
                "model_type": "llama",
                "num_hidden_layers": 32,
            }
        )
    )
    (model / "model.safetensors").write_bytes(b"\x00" * 4096)
    return d


@pytest.fixture
def second_fp_model_dir(tmp_path):
    """A second directory holding a different full-precision model."""
    d = tmp_path / "models2"
    d.mkdir()
    model = d / "Qwen-7B"
    model.mkdir()
    (model / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen2",
                "num_hidden_layers": 28,
            }
        )
    )
    (model / "model.safetensors").write_bytes(b"\x00" * 4096)
    return d


class TestOQManagerUpdateModelDirs:
    @pytest.mark.asyncio
    async def test_picks_up_added_dir(self, fp_model_dir, second_fp_model_dir):
        # Mirrors the real Settings UI flow: server starts with one model
        # directory, the user adds a second one at runtime via Settings, and
        # _apply_model_dirs_runtime calls update_model_dirs(). Without that
        # call, models in the newly added directory never show up in the oQ
        # Quantization "Source Model" dropdown.
        manager = OQManager(model_dirs=[str(fp_model_dir)])
        source_before, _ = await manager.list_quantizable_models()
        names_before = {m["name"] for m in source_before}
        assert "Llama-3B" in names_before
        assert "Qwen-7B" not in names_before

        manager.update_model_dirs([str(fp_model_dir), str(second_fp_model_dir)])

        source_after, _ = await manager.list_quantizable_models()
        names_after = {m["name"] for m in source_after}
        assert "Llama-3B" in names_after
        assert "Qwen-7B" in names_after

    def test_output_dir_tracks_primary_dir(self, fp_model_dir, second_fp_model_dir):
        # Output is always written to the primary (first) directory.
        manager = OQManager(model_dirs=[str(fp_model_dir)])
        assert manager._output_dir == fp_model_dir

        manager.update_model_dirs([str(second_fp_model_dir), str(fp_model_dir)])
        assert manager._output_dir == second_fp_model_dir


class TestOQManagerMxfp8Discovery:
    @pytest.mark.asyncio
    async def test_mxfp8_source_is_available_for_quantization(self, tmp_path):
        root = tmp_path / "models"
        root.mkdir()
        model = root / "MiniMax-M3-MXFP8"
        model.mkdir()
        (model / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "minimax_m3_vl",
                    "text_config": {
                        "num_hidden_layers": 60,
                        "num_local_experts": 128,
                        "num_mtp_modules": 1,
                    },
                    "vision_config": {"num_hidden_layers": 32},
                    "quantization_config": {
                        "quant_method": "mxfp8",
                        "activation_scheme": "dynamic",
                        "weight_block_size": [1, 32],
                    },
                }
            ),
            encoding="utf-8",
        )
        (model / "model.safetensors").write_bytes(b"\x00" * 4096)

        manager = OQManager(model_dirs=[str(root)])
        source_models, all_models = await manager.list_quantizable_models()

        assert [entry["name"] for entry in source_models] == ["MiniMax-M3-MXFP8"]
        assert source_models[0]["is_quantized"] is False
        assert source_models[0]["is_vlm"] is True
        # The published checkpoint advertises this training metadata but has
        # no MTP/nextn tensors, so it must not offer fake MTP preservation.
        assert source_models[0]["has_mtp_heads"] is False
        assert source_models[0]["num_layers"] == 60
        assert [entry["name"] for entry in all_models] == ["MiniMax-M3-MXFP8"]


class TestOQManagerMtpDetection:
    def _write_model(self, root, name, *, index_weight_map=None):
        model = root / name
        model.mkdir()
        (model / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "qwen3_5",
                    "text_config": {
                        "model_type": "qwen3_5_text",
                        "num_hidden_layers": 32,
                        "mtp_num_hidden_layers": 1,
                    },
                }
            )
        )
        (model / "model.safetensors").write_bytes(b"\x00" * 4096)
        if index_weight_map is not None:
            (model / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "metadata": {},
                        "weight_map": index_weight_map,
                    }
                )
            )
        return model

    @pytest.mark.asyncio
    async def test_config_only_mtp_is_not_reported_as_preservable(self, tmp_path):
        root = tmp_path / "models"
        root.mkdir()
        self._write_model(root, "QwenPawLike")

        manager = OQManager(model_dirs=[str(root)])
        source_models, _ = await manager.list_quantizable_models()

        [model] = source_models
        assert model["has_mtp_heads"] is False

    @pytest.mark.asyncio
    async def test_mtp_weight_index_is_reported_as_preservable(self, tmp_path):
        root = tmp_path / "models"
        root.mkdir()
        self._write_model(
            root,
            "QwenMtp",
            index_weight_map={
                "language_model.mtp.fc.weight": "model.safetensors",
            },
        )

        manager = OQManager(model_dirs=[str(root)])
        source_models, _ = await manager.list_quantizable_models()

        [model] = source_models
        assert model["has_mtp_heads"] is True

    @pytest.mark.asyncio
    async def test_inkling_mtp_config_is_reported_as_preservable(self, tmp_path):
        root = tmp_path / "models"
        root.mkdir()
        model = root / "Inkling-Small"
        model.mkdir()
        (model / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "inkling_mm_model",
                    "text_config": {
                        "hidden_size": 4096,
                        "num_hidden_layers": 42,
                    },
                    "vision_config": {},
                    "mtp_config": {"num_nextn_predict_layers": 8},
                }
            )
        )
        (model / "model.safetensors").write_bytes(b"\x00" * 4096)
        (model / "mtp.safetensors").write_bytes(b"\x00" * 4096)
        (model / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "metadata": {},
                    "weight_map": {
                        "model.mtp.layers.0.input_proj.weight": "mtp.safetensors",
                    },
                }
            )
        )

        manager = OQManager(model_dirs=[str(root)])
        source_models, _ = await manager.list_quantizable_models()

        [model_info] = source_models
        assert model_info["has_mtp_heads"] is True

    @pytest.mark.asyncio
    @pytest.mark.parametrize("with_sidecar", [True, False])
    async def test_inkling2_bundled_dspark_is_distinct_from_mtp(
        self, tmp_path, with_sidecar
    ):
        model = self._write_model(
            tmp_path,
            "Inkling-2-Mini",
            index_weight_map={"model.embed_tokens.weight": "model.safetensors"},
        )
        (model / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "inkling2_loop",
                    "text_config": {
                        "num_hidden_layers": 24,
                        "loop_config": {
                            "core_start": 6,
                            "core_end": 18,
                            "num_passes": 3,
                        },
                    },
                    "mtp_config": {
                        "num_hidden_layers": 3,
                        "markov_head_type": "rnn_hidden",
                        "target_layer_ids": [5, 23, 41, 48],
                    },
                    "quantization_config": {"quant_method": "modelopt"},
                }
            )
        )
        if with_sidecar:
            (model / "mtp.safetensors").write_bytes(b"\x00" * 4096)

        source_models, _ = await OQManager(
            model_dirs=[str(tmp_path)]
        ).list_quantizable_models()

        [source] = source_models
        assert source["has_bundled_dspark"] is with_sidecar
        assert source["has_mtp_heads"] is False

    @pytest.mark.asyncio
    async def test_start_quantization_disables_preserve_mtp_without_weights(
        self, tmp_path, monkeypatch
    ):
        root = tmp_path / "models"
        root.mkdir()
        self._write_model(root, "QwenPawLike")

        manager = OQManager(model_dirs=[str(root)])

        async def _noop_run(task_id):
            return None

        monkeypatch.setattr(manager, "_run_quantization", _noop_run)

        task = await manager.start_quantization(
            str(root / "QwenPawLike"),
            4,
            preserve_mtp=True,
        )
        await manager._active_tasks[task.task_id]

        assert task.preserve_mtp is False
        assert task.output_name == "QwenPawLike-oQ4"


class TestOQManagerAssistantCombine:
    """Gemma 4 assistant MTP combine wiring through start/run."""

    def _write_gemma4_base(self, root):
        model = root / "gemma-4-test"
        model.mkdir()
        (model / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "gemma4",
                    "vision_config": {},
                    "text_config": {"model_type": "gemma4_text", "hidden_size": 24},
                }
            )
        )
        (model / "model.safetensors").write_bytes(b"\x00" * 4096)
        return model

    def _write_assistant(self, root, backbone_hidden=24):
        model = root / "gemma-4-test-assistant"
        model.mkdir()
        (model / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "gemma4_assistant",
                    "backbone_hidden_size": backbone_hidden,
                    "text_config": {
                        "model_type": "gemma4_text",
                        "num_hidden_layers": 4,
                    },
                }
            )
        )
        (model / "model.safetensors").write_bytes(b"\x00" * 512)
        return model

    @pytest.mark.asyncio
    async def test_start_names_output_with_mtp_suffix(self, tmp_path, monkeypatch):
        root = tmp_path / "models"
        root.mkdir()
        base = self._write_gemma4_base(root)
        assistant = self._write_assistant(root)

        manager = OQManager(model_dirs=[str(root)])

        async def _noop_run(task_id):
            return None

        monkeypatch.setattr(manager, "_run_quantization", _noop_run)

        task = await manager.start_quantization(
            str(base),
            4,
            mtp_assistant_model_path=str(assistant),
        )
        await manager._active_tasks[task.task_id]

        assert task.output_name == "gemma-4-test-oQ4-mtp"
        assert task.mtp_assistant_model_path == str(assistant)

    @pytest.mark.asyncio
    async def test_start_rejects_mismatched_assistant(self, tmp_path):
        root = tmp_path / "models"
        root.mkdir()
        base = self._write_gemma4_base(root)
        assistant = self._write_assistant(root, backbone_hidden=32)

        manager = OQManager(model_dirs=[str(root)])

        with pytest.raises(ValueError, match="backbone_hidden_size"):
            await manager.start_quantization(
                str(base),
                4,
                mtp_assistant_model_path=str(assistant),
            )
        assert manager._tasks == {}

    @pytest.mark.asyncio
    async def test_run_invokes_combine_after_quantization(self, tmp_path, monkeypatch):
        root = tmp_path / "models"
        root.mkdir()
        base = self._write_gemma4_base(root)
        assistant = self._write_assistant(root)

        manager = OQManager(model_dirs=[str(root)])

        def _fake_quantize(model_path, output_path, *args, **kwargs):
            from pathlib import Path

            Path(output_path).mkdir(parents=True)

        combine_calls = []
        monkeypatch.setattr("omlx.oq.quantize_oq_streaming", _fake_quantize)
        monkeypatch.setattr(
            "omlx.oq.combine_mtp_into_output",
            lambda out, asst: combine_calls.append((out, asst)),
        )

        task = await manager.start_quantization(
            str(base),
            4,
            mtp_assistant_model_path=str(assistant),
        )
        await manager._active_tasks[task.task_id]

        assert task.status is QuantStatus.COMPLETED
        assert combine_calls == [(task.output_path, str(assistant))]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("fails", [False, True])
    async def test_finished_task_releases_mlx_buffers(
        self, fp_model_dir, monkeypatch, fails
    ):
        weights = []
        held_at_clear = []

        def _fake_quantize(model_path, output_path, *args, **kwargs):
            model = set()
            weights.append(weakref.ref(model))
            Path(output_path).mkdir(parents=True)
            if fails:
                raise RuntimeError("calibration failed")

        monkeypatch.setattr("omlx.oq.quantize_oq_streaming", _fake_quantize)
        monkeypatch.setattr(oq_manager.logger, "exception", lambda *args: None)
        monkeypatch.setattr(oq_manager.mx, "synchronize", lambda: None)
        monkeypatch.setattr(
            oq_manager.mx,
            "clear_cache",
            lambda: held_at_clear.extend(ref() is not None for ref in weights),
        )

        manager = OQManager(model_dirs=[str(fp_model_dir)])
        task = await manager.start_quantization(str(fp_model_dir / "Llama-3B"), 4)
        await manager._active_tasks[task.task_id]

        assert task.status is (QuantStatus.FAILED if fails else QuantStatus.COMPLETED)
        assert held_at_clear == [False]

    @pytest.mark.asyncio
    async def test_run_dispatches_gemma4_assistant_to_legacy_combine(
        self, tmp_path, monkeypatch
    ):
        # The real dispatcher must route a gemma4_assistant donor to the
        # legacy assistant merge.
        root = tmp_path / "models"
        root.mkdir()
        base = self._write_gemma4_base(root)
        assistant = self._write_assistant(root)

        manager = OQManager(model_dirs=[str(root)])

        def _fake_quantize(model_path, output_path, *args, **kwargs):
            from pathlib import Path

            Path(output_path).mkdir(parents=True)

        legacy_calls = []
        monkeypatch.setattr("omlx.oq.quantize_oq_streaming", _fake_quantize)
        monkeypatch.setattr(
            "omlx.oq.combine_gemma4_assistant_mtp",
            lambda out, asst: legacy_calls.append((out, asst)),
        )

        task = await manager.start_quantization(
            str(base),
            4,
            mtp_assistant_model_path=str(assistant),
        )
        await manager._active_tasks[task.task_id]

        assert task.status is QuantStatus.COMPLETED
        assert legacy_calls == [(task.output_path, str(assistant))]


class TestOQManagerMtpDonorCombine:
    """Native Qwen3.5/3.6 donor head graft wiring through start/run."""

    _GEOMETRY = {
        "vocab_size": 16,
        "hidden_size": 8,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 4,
        "intermediate_size": 16,
        "rms_norm_eps": 1e-06,
        "rope_theta": 10000,
    }

    def _write_source(self, root, *, with_mtp=False):
        model = root / "Qwen-Test"
        model.mkdir()
        config = {"model_type": "qwen3_5", "num_hidden_layers": 2, **self._GEOMETRY}
        if with_mtp:
            config["mtp_num_hidden_layers"] = 1
        (model / "config.json").write_text(json.dumps(config))
        (model / "model.safetensors").write_bytes(b"\x00" * 4096)
        if with_mtp:
            (model / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "metadata": {},
                        "weight_map": {"mtp.fc.weight": "model.safetensors"},
                    }
                )
            )
        (model / "tokenizer.json").write_bytes(b'{"v": "tok"}')
        return model

    def _write_donor(self, root, *, model_type="qwen3_5"):
        model = root / "Qwen-Test-Donor"
        model.mkdir()
        config = {
            "model_type": model_type,
            "num_hidden_layers": 2,
            "mtp_num_hidden_layers": 1,
            **self._GEOMETRY,
        }
        (model / "config.json").write_text(json.dumps(config))
        (model / "model.safetensors").write_bytes(b"\x00" * 512)
        (model / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "metadata": {},
                    "weight_map": {
                        "mtp.fc.weight": "model.safetensors",
                        "mtp.norm.weight": "model.safetensors",
                    },
                }
            )
        )
        (model / "tokenizer.json").write_bytes(b'{"v": "tok"}')
        return model

    @pytest.mark.asyncio
    async def test_start_names_output_with_mtp_suffix(self, tmp_path, monkeypatch):
        root = tmp_path / "models"
        root.mkdir()
        source = self._write_source(root)
        donor = self._write_donor(root)

        manager = OQManager(model_dirs=[str(root)])

        async def _noop_run(task_id):
            return None

        monkeypatch.setattr(manager, "_run_quantization", _noop_run)

        task = await manager.start_quantization(
            str(source),
            4,
            mtp_assistant_model_path=str(donor),
        )
        await manager._active_tasks[task.task_id]

        assert task.output_name == "Qwen-Test-oQ4-mtp"
        assert task.mtp_assistant_model_path == str(donor)

    @pytest.mark.asyncio
    async def test_start_rejects_preserve_mtp_with_donor(self, tmp_path):
        root = tmp_path / "models"
        root.mkdir()
        # Source ships its own mtp weights so the preserve flag survives the
        # auto-disable and hits the mutual-exclusion check.
        source = self._write_source(root, with_mtp=True)
        donor = self._write_donor(root)

        manager = OQManager(model_dirs=[str(root)])

        with pytest.raises(ValueError, match="not both"):
            await manager.start_quantization(
                str(source),
                4,
                preserve_mtp=True,
                mtp_assistant_model_path=str(donor),
            )
        assert manager._tasks == {}

    @pytest.mark.asyncio
    async def test_start_rejects_family_mismatch_donor(self, tmp_path):
        root = tmp_path / "models"
        root.mkdir()
        source = self._write_source(root)
        donor = self._write_donor(root, model_type="qwen3_6")

        manager = OQManager(model_dirs=[str(root)])

        with pytest.raises(ValueError, match="does not match the recipient"):
            await manager.start_quantization(
                str(source),
                4,
                mtp_assistant_model_path=str(donor),
            )
        assert manager._tasks == {}

    @pytest.mark.asyncio
    async def test_run_invokes_donor_combine_after_quantization(
        self, tmp_path, monkeypatch
    ):
        root = tmp_path / "models"
        root.mkdir()
        source = self._write_source(root)
        donor = self._write_donor(root)

        manager = OQManager(model_dirs=[str(root)])

        def _fake_quantize(model_path, output_path, *args, **kwargs):
            from pathlib import Path

            Path(output_path).mkdir(parents=True)

        combine_calls = []
        monkeypatch.setattr("omlx.oq.quantize_oq_streaming", _fake_quantize)
        monkeypatch.setattr(
            "omlx.oq.combine_mtp_into_output",
            lambda out, donor_path: combine_calls.append((out, donor_path)),
        )

        task = await manager.start_quantization(
            str(source),
            4,
            mtp_assistant_model_path=str(donor),
        )
        await manager._active_tasks[task.task_id]

        assert task.status is QuantStatus.COMPLETED
        assert combine_calls == [(task.output_path, str(donor))]

    @pytest.mark.asyncio
    async def test_list_models_includes_hidden_size(self, tmp_path):
        root = tmp_path / "models"
        root.mkdir()
        self._write_source(root)

        manager = OQManager(model_dirs=[str(root)])
        source_models, all_models = await manager.list_quantizable_models()

        [model] = source_models
        assert model["hidden_size"] == 8
        assert all_models[0]["hidden_size"] == 8


class TestOQManagerDtypeSupport:
    @pytest.mark.asyncio
    async def test_start_quantization_rejects_deepseek_v4_float16(self, tmp_path):
        root = tmp_path / "models"
        root.mkdir()
        model = root / "DeepSeek-V4-Flash"
        model.mkdir()
        (model / "config.json").write_text(
            json.dumps({"model_type": "deepseek_v4"}),
            encoding="utf-8",
        )

        manager = OQManager(model_dirs=[str(root)])

        with pytest.raises(ValueError, match="dtype=float16.*deepseek_v4"):
            await manager.start_quantization(str(model), 4, dtype="float16")

        assert manager._tasks == {}
        assert not (root / "DeepSeek-V4-Flash-oQ4-fp16").exists()


class TestOQManagerProgress:
    def test_byte_level_quant_progress_disables_time_estimator(self):
        task = QuantTask(
            task_id="task",
            model_name="Model",
            model_path="/tmp/Model",
            oq_level=2.5,
            output_name="Model-oQ2.5e",
            output_path="/tmp/Model-oQ2.5e",
            status=QuantStatus.QUANTIZING,
            progress=39.0,
            progress_meta={"processed_bytes": 31, "total_bytes": 100},
        )

        assert OQManager._has_explicit_quant_progress(task) is True

    def test_non_byte_quant_progress_can_use_time_estimator(self):
        task = QuantTask(
            task_id="task",
            model_name="Model",
            model_path="/tmp/Model",
            oq_level=2.5,
            output_name="Model-oQ2.5e",
            output_path="/tmp/Model-oQ2.5e",
            status=QuantStatus.QUANTIZING,
            progress=30.0,
            progress_meta={},
        )

        assert OQManager._has_explicit_quant_progress(task) is False


class TestOQManagerEnhanced:
    @pytest.mark.asyncio
    async def test_start_quantization_uses_enhanced_name_and_cache_path(
        self, fp_model_dir, monkeypatch
    ):
        manager = OQManager(model_dirs=[str(fp_model_dir)])

        async def _noop_run(task_id):
            return None

        monkeypatch.setattr(manager, "_run_quantization", _noop_run)

        task = await manager.start_quantization(
            str(fp_model_dir / "Llama-3B"),
            4,
            enhanced=True,
            imatrix_num_samples=8,
            imatrix_seq_length=128,
        )
        await manager._active_tasks[task.task_id]

        assert task.enhanced is True
        assert task.output_name == "Llama-3B-oQ4e"
        assert ".oqe_imatrix" in task.imatrix_cache_path
        assert task.imatrix_cache_path.endswith("-s8-l128.npz")


@pytest.mark.asyncio
async def test_start_rejects_output_dir_of_active_task(fp_model_dir, monkeypatch):
    manager = OQManager(model_dirs=[str(fp_model_dir)])

    async def _noop_run(task_id):
        return None

    monkeypatch.setattr(manager, "_run_quantization", _noop_run)
    # Both names resolve to Llama-3B-oQ4.
    twin = fp_model_dir / "Llama-3B-bf16"
    shutil.copytree(fp_model_dir / "Llama-3B", twin)

    await manager.start_quantization(str(fp_model_dir / "Llama-3B"), 4)
    with pytest.raises(ValueError, match="Another quantization is writing"):
        await manager.start_quantization(str(twin), 4)


@pytest.mark.asyncio
async def test_start_route_uses_model_trust_remote_code(
    fp_model_dir, tmp_path, monkeypatch
):
    source = fp_model_dir / "Llama-3B"
    calls = []

    def _fake_quantize(model_path, output_path, *args, **kwargs):
        calls.append(kwargs)
        Path(output_path).mkdir(parents=True)

    monkeypatch.setattr("omlx.oq.quantize_oq_streaming", _fake_quantize)
    manager = OQManager(model_dirs=[str(fp_model_dir)])
    settings_manager = ModelSettingsManager(tmp_path)
    settings_manager.set_settings("Llama-3B", ModelSettings(trust_remote_code=True))
    pool = SimpleNamespace(
        _entries={"Llama-3B": SimpleNamespace(model_path=str(source))}
    )
    monkeypatch.setattr(admin_routes, "_oq_manager", manager)
    monkeypatch.setattr(admin_routes, "_get_engine_pool", lambda: pool)
    monkeypatch.setattr(admin_routes, "_get_settings_manager", lambda: settings_manager)

    result = await admin_routes.start_oq_quantization(
        admin_routes.OQStartRequest(model_path=str(source), oq_level=4),
        is_admin=True,
    )
    await manager._active_tasks[result["task"]["task_id"]]

    assert [call["trust_remote_code"] for call in calls] == [True]


class TestOQManagerHfCacheDiscovery:
    """HF cache models (non-MLX) should appear as quantization sources."""

    @pytest.mark.asyncio
    async def test_hf_cache_model_is_available_for_quantization(self, tmp_path):
        """Models stored in HF Hub cache layout should be discoverable
        for oQ quantization, even when they are non-MLX PyTorch checkpoints."""
        hf_cache = tmp_path / "hf_cache"
        # Create HF cache layout: models--Org--Repo/snapshots/<hash>/
        hf_entry = hf_cache / "models--Org--MyModel"
        snapshots = hf_entry / "snapshots"
        commit_hash = "abc123def456"
        model_dir = snapshots / commit_hash
        model_dir.mkdir(parents=True)
        (model_dir / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "llama",
                    "num_hidden_layers": 32,
                    "hidden_size": 4096,
                }
            )
        )
        (model_dir / "model.safetensors").write_bytes(b"\x00" * 4096)
        # Create refs/main to point to the commit hash
        refs = hf_entry / "refs"
        refs.mkdir()
        (refs / "main").write_text(commit_hash)

        manager = OQManager(model_dirs=[str(hf_cache)])
        source_models, all_models = await manager.list_quantizable_models()

        assert len(source_models) == 1
        assert source_models[0]["name"] == "Org--MyModel"
        assert source_models[0]["source_repo_id"] == "Org/MyModel"
        assert commit_hash in source_models[0]["path"]
        assert source_models[0]["num_layers"] == 32

    @pytest.mark.asyncio
    async def test_hf_cache_quantization_uses_repo_identity(
        self, tmp_path, monkeypatch
    ):
        output_dir = tmp_path / "models"
        output_dir.mkdir()
        hf_cache = tmp_path / "hf_cache"
        hf_entry = hf_cache / "models--Org--MyModel"
        commit_hash = "abc123def456"
        model_dir = hf_entry / "snapshots" / commit_hash
        model_dir.mkdir(parents=True)
        (model_dir / "config.json").write_text(
            json.dumps({"model_type": "llama", "num_hidden_layers": 32})
        )
        (model_dir / "model.safetensors").write_bytes(b"\x00" * 4096)

        manager = OQManager(model_dirs=[str(output_dir), str(hf_cache)])

        async def _noop_run(task_id):
            return None

        monkeypatch.setattr(manager, "_run_quantization", _noop_run)
        source_models, _ = await manager.list_quantizable_models()
        assert [model["name"] for model in source_models] == ["Org--MyModel"]

        task = await manager.start_quantization(
            source_models[0]["path"],
            4,
            enhanced=True,
            imatrix_num_samples=8,
            imatrix_seq_length=128,
        )
        await manager._active_tasks[task.task_id]

        assert task.model_name == "Org/MyModel"
        # Output name must use the bare repo name (no double-dash org prefix):
        # huggingface_hub rejects repo_ids containing "--" on upload.
        assert task.output_name == "MyModel-oQ4e"
        assert Path(task.output_path) == output_dir / "MyModel-oQ4e"
        imatrix_path = Path(task.imatrix_cache_path)
        assert imatrix_path.parent == output_dir / ".oqe_imatrix"
        assert imatrix_path.name.startswith("MyModel-")

    @pytest.mark.asyncio
    async def test_hf_cache_excludes_bin_only_checkpoint(self, tmp_path):
        hf_cache = tmp_path / "hf_cache"
        hf_entry = hf_cache / "models--Org--BinOnly"
        commit_hash = "abc123"
        model_dir = hf_entry / "snapshots" / commit_hash
        model_dir.mkdir(parents=True)
        (model_dir / "config.json").write_text(
            json.dumps({"model_type": "llama", "num_hidden_layers": 32})
        )
        (model_dir / "pytorch_model.bin").write_bytes(b"\x00" * 4096)
        refs = hf_entry / "refs"
        refs.mkdir()
        (refs / "main").write_text(commit_hash)

        manager = OQManager(model_dirs=[str(hf_cache)])
        source_models, all_models = await manager.list_quantizable_models()

        assert source_models == []
        assert all_models == []
        with pytest.raises(ValueError, match=r"No \.safetensors files found"):
            await manager.start_quantization(str(model_dir), 4)
        assert manager._tasks == {}

    @pytest.mark.asyncio
    async def test_hf_cache_fallback_without_refs(self, tmp_path):
        """HF cache entry without refs/main should still be discovered
        via the latest-by-mtime fallback."""
        hf_cache = tmp_path / "hf_cache"
        hf_entry = hf_cache / "models--Meta--Llama"
        snapshots = hf_entry / "snapshots"
        commit_hash = "deadbeef"
        model_dir = snapshots / commit_hash
        model_dir.mkdir(parents=True)
        (model_dir / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "llama",
                    "num_hidden_layers": 16,
                }
            )
        )
        (model_dir / "model.safetensors").write_bytes(b"\x00" * 4096)
        # No refs/main file — fallback to latest snapshot by mtime

        manager = OQManager(model_dirs=[str(hf_cache)])
        source_models, _ = await manager.list_quantizable_models()

        assert len(source_models) == 1
        assert source_models[0]["name"] == "Meta--Llama"
        assert source_models[0]["source_repo_id"] == "Meta/Llama"

    @pytest.mark.asyncio
    async def test_hf_cache_excludes_models_without_model_type(self, tmp_path):
        """HF cache models without model_type in config should be excluded
        because MLX cannot resolve the model class for quantization."""
        hf_cache = tmp_path / "hf_cache"
        hf_entry = hf_cache / "models--Org--NoType"
        snapshots = hf_entry / "snapshots"
        commit_hash = "abc123"
        model_dir = snapshots / commit_hash
        model_dir.mkdir(parents=True)
        # Config with no model_type
        (model_dir / "config.json").write_text(
            json.dumps({"architectures": ["LlamaForCausalLM"]})
        )
        (model_dir / "model.safetensors").write_bytes(b"\x00" * 4096)
        refs = hf_entry / "refs"
        refs.mkdir()
        (refs / "main").write_text(commit_hash)

        manager = OQManager(model_dirs=[str(hf_cache)])
        source_models, all_models = await manager.list_quantizable_models()

        assert len(source_models) == 0
        assert len(all_models) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("layer_key", ["n_layers", "num_hidden_layers"])
async def test_v41_source_metadata_and_converted_filter(tmp_path, layer_key):
    root = tmp_path / "models"
    root.mkdir()
    base = {
        "model_type": "deepseek_v41",
        "text_config": {layer_key: 40, "dim": 5120, "n_routed_experts": 384},
    }
    for name, config in (
        (
            "original",
            {
                **base,
                "quantization_config": {"quant_method": "fp8", "expert_dtype": "fp4"},
            },
        ),
        ("converted", {**base, "omlx_deepseek_v41": {"version": 1}}),
    ):
        folder = root / name
        folder.mkdir()
        (folder / "config.json").write_text(json.dumps(config))
        (folder / "model.safetensors").write_bytes(bytes(64))
    sources, all_models = await OQManager(
        model_dirs=[str(root)]
    ).list_quantizable_models()
    assert [row["name"] for row in sources] == ["original"]
    assert sources[0]["num_layers"] == 40
    assert sources[0]["num_experts"] == 384
    assert sources[0]["hidden_size"] == 5120
    assert {row["name"]: row["is_quantized"] for row in all_models} == {
        "original": False,
        "converted": True,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "settings, message",
    [
        ({"oq_level": 8, "enhanced": True}, "Choose oQ2, oQ2.5, oQ2.7, oQ3 or oQ4"),
        ({"oq_level": 4, "dtype": "float16"}, "requires dtype='bfloat16'"),
        ({"oq_level": 3, "group_size": 32}, "group_size=64"),
    ],
)
async def test_v41_rejects_unsupported_settings_before_queueing(
    tmp_path, settings, message
):
    source = tmp_path / "DeepSeek-V4.1"
    source.mkdir()
    (source / "config.json").write_text(json.dumps({"model_type": "deepseek_v41"}))
    manager = OQManager(model_dirs=[str(tmp_path)])
    with pytest.raises(ValueError, match=message):
        await manager.start_quantization(str(source), **settings)
    assert not manager._active_tasks
    assert list(tmp_path.iterdir()) == [source]


@pytest.mark.asyncio
async def test_v41_preserve_ngram_table_names_output_and_reaches_export(
    tmp_path, monkeypatch
):
    source = tmp_path / "DeepSeek-V4.1"
    source.mkdir()
    (source / "config.json").write_text(json.dumps({"model_type": "deepseek_v41"}))
    (source / "model.safetensors").write_bytes(bytes(64))
    calls = []

    def _fake_quantize(model_path, output_path, *args, **kwargs):
        calls.append(kwargs)
        Path(output_path).mkdir(parents=True)

    monkeypatch.setattr("omlx.oq.quantize_oq_streaming", _fake_quantize)
    manager = OQManager(model_dirs=[str(tmp_path)])
    task = await manager.start_quantization(
        str(source), 4, enhanced=True, preserve_ngram_table=True
    )
    await manager._active_tasks[task.task_id]

    assert task.status is QuantStatus.COMPLETED
    assert task.output_name == "DeepSeek-V4.1-oQ4e-ngram"
    assert [call["preserve_ngram_table"] for call in calls] == [True]


@pytest.mark.asyncio
async def test_preserve_ngram_table_is_rejected_outside_v41(tmp_path):
    source = tmp_path / "Llama"
    source.mkdir()
    (source / "config.json").write_text(json.dumps({"model_type": "llama"}))
    (source / "model.safetensors").write_bytes(bytes(64))
    manager = OQManager(model_dirs=[str(tmp_path)])
    with pytest.raises(ValueError, match="only available for DeepSeek V4.1"):
        await manager.start_quantization(str(source), 4, preserve_ngram_table=True)
    assert not manager._active_tasks


class TestOQManagerUnreadableEntries:
    """Unreadable entries in a model dir must not empty the source list."""

    @staticmethod
    def _deny_iterdir(monkeypatch, *denied: Path):
        original_iterdir = Path.iterdir

        def fake_iterdir(path):
            if path in denied:
                raise PermissionError("Operation not permitted")
            return original_iterdir(path)

        monkeypatch.setattr(Path, "iterdir", fake_iterdir)

    @pytest.mark.asyncio
    async def test_unreadable_hidden_system_dir_is_skipped(
        self, fp_model_dir, monkeypatch
    ):
        """A volume's .Spotlight-V100 / .Trashes is EPERM without Full Disk
        Access; the scan should still list the real models."""
        spotlight = fp_model_dir / ".Spotlight-V100"
        spotlight.mkdir()
        trashes = fp_model_dir / ".Trashes"
        trashes.mkdir()
        self._deny_iterdir(monkeypatch, spotlight, trashes)

        manager = OQManager(model_dirs=[str(fp_model_dir)])
        source_models, all_models = await manager.list_quantizable_models()

        assert [m["name"] for m in source_models] == ["Llama-3B"]
        assert [m["name"] for m in all_models] == ["Llama-3B"]

    @pytest.mark.asyncio
    async def test_unreadable_model_group_and_root_are_skipped(
        self, fp_model_dir, second_fp_model_dir, tmp_path, monkeypatch
    ):
        """An unreadable organization folder or model root is skipped while
        models in readable directories are still listed."""
        locked_group = fp_model_dir / "LockedOrg"
        locked_group.mkdir()
        locked_root = tmp_path / "locked_root"
        locked_root.mkdir()
        self._deny_iterdir(monkeypatch, locked_group, locked_root)

        manager = OQManager(
            model_dirs=[str(locked_root), str(fp_model_dir), str(second_fp_model_dir)]
        )
        source_models, _ = await manager.list_quantizable_models()

        assert sorted(m["name"] for m in source_models) == ["Llama-3B", "Qwen-7B"]


class TestOQPreflightGuardrails:
    """Preflight disk hard-block, RAM soft guardrail, and estimate fit fields."""

    @staticmethod
    def _write_minimal_safetensors(
        path: Path, tensors: dict[str, tuple[str, list[int]]]
    ):
        import struct

        header = {}
        offset = 0
        dtype_sizes = {"BF16": 2, "F16": 2, "F32": 4, "U32": 4}
        for name, (dtype, shape) in tensors.items():
            n = 1
            for d in shape:
                n *= d
            nbytes = n * dtype_sizes[dtype]
            header[name] = {
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [offset, offset + nbytes],
            }
            offset += nbytes
        header_bytes = json.dumps(header).encode("utf-8")
        with open(path, "wb") as f:
            f.write(struct.pack("<Q", len(header_bytes)))
            f.write(header_bytes)
            f.write(b"\x00" * offset)

    def test_build_hardware_fit_enforces_five_percent_disk_buffer(
        self, tmp_path, monkeypatch
    ):
        from omlx.quant_preflight import (
            build_hardware_fit,
            compute_disk_required_bytes,
        )

        est_output = 1_000_000_000
        expected_required = compute_disk_required_bytes(est_output)
        assert expected_required == 1_050_000_000

        monkeypatch.setattr(
            shutil,
            "disk_usage",
            lambda _p: shutil._ntuple_diskusage(
                total=10_000_000_000, used=8_960_000_000, free=1_040_000_000
            ),
        )
        monkeypatch.setattr(
            "omlx.utils.psutil_compat.virtual_memory",
            lambda: SimpleNamespace(available=16_000_000_000),
        )

        fit = build_hardware_fit(
            tmp_path, est_output, 4_000_000_000, memory_mode="streaming"
        )
        assert fit["disk_required_bytes"] == 1_050_000_000
        assert fit["disk_free_bytes"] == 1_040_000_000
        assert fit["fits_disk"] is False
        assert fit["ram_available_bytes"] == 16_000_000_000
        assert fit["ram_required_bytes"] == 4_000_000_000
        assert fit["fits_ram"] is True
        assert fit["memory_mode"] == "streaming"

    @pytest.mark.asyncio
    async def test_start_quantization_blocks_low_disk_and_gates_low_ram(
        self, fp_model_dir, monkeypatch
    ):
        manager = OQManager(model_dirs=[str(fp_model_dir)])

        async def _noop_run(task_id):
            return None

        monkeypatch.setattr(manager, "_run_quantization", _noop_run)
        monkeypatch.setattr(
            "omlx.oq.estimate_bpw_and_size",
            lambda *_a, **_kw: {
                "effective_bpw": 4.2,
                "output_size_bytes": 2_000_000_000,
                "output_size_formatted": "1.9 GB",
                "memory_streaming_bytes": 8_000_000_000,
                "memory_streaming_formatted": "7.5 GB",
            },
        )

        # Low disk space is a hard block even when allow_low_memory=True.
        monkeypatch.setattr(
            shutil,
            "disk_usage",
            lambda _p: shutil._ntuple_diskusage(
                total=5_000_000_000, used=3_500_000_000, free=1_500_000_000
            ),
        )
        monkeypatch.setattr(
            "omlx.utils.psutil_compat.virtual_memory",
            lambda: SimpleNamespace(available=32_000_000_000),
        )
        with pytest.raises(ValueError, match="Insufficient free disk space"):
            await manager.start_quantization(
                str(fp_model_dir / "Llama-3B"), 4, allow_low_memory=True
            )

        # Plenty of disk, but tight RAM: fails unless allow_low_memory=True.
        monkeypatch.setattr(
            shutil,
            "disk_usage",
            lambda _p: shutil._ntuple_diskusage(
                total=50_000_000_000, used=10_000_000_000, free=40_000_000_000
            ),
        )
        monkeypatch.setattr(
            "omlx.utils.psutil_compat.virtual_memory",
            lambda: SimpleNamespace(available=4_000_000_000),
        )
        with pytest.raises(ValueError, match="allow_low_memory"):
            await manager.start_quantization(str(fp_model_dir / "Llama-3B"), 4)

        task = await manager.start_quantization(
            str(fp_model_dir / "Llama-3B"), 4, allow_low_memory=True
        )
        await manager._active_tasks[task.task_id]
        assert task.output_name == "Llama-3B-oQ4"

    @pytest.mark.asyncio
    async def test_api_start_returns_400_on_low_disk_for_oq_and_sym(
        self, fp_model_dir, monkeypatch
    ):
        from fastapi import HTTPException

        manager = OQManager(model_dirs=[str(fp_model_dir)])
        prev_mgr = admin_routes._oq_manager
        admin_routes._oq_manager = manager
        monkeypatch.setattr(
            shutil,
            "disk_usage",
            lambda _p: shutil._ntuple_diskusage(
                total=1_000_000, used=999_000, free=1_000
            ),
        )
        monkeypatch.setattr(
            "omlx.utils.psutil_compat.virtual_memory",
            lambda: SimpleNamespace(available=64_000_000_000),
        )
        monkeypatch.setattr(
            "omlx.oq.estimate_bpw_and_size",
            lambda *_a, **_kw: {
                "effective_bpw": 4.0,
                "output_size_bytes": 500_000,
                "output_size_formatted": "488 KB",
                "memory_streaming_bytes": 1_000_000,
                "memory_streaming_formatted": "1.0 MB",
            },
        )
        monkeypatch.setattr(
            admin_routes,
            "_get_settings_manager",
            lambda: SimpleNamespace(
                get_settings=lambda _m: SimpleNamespace(trust_remote_code=False)
            ),
        )
        monkeypatch.setattr(
            admin_routes,
            "_get_engine_pool",
            lambda: SimpleNamespace(_entries={}),
        )

        try:
            oq_req = admin_routes.OQStartRequest(
                model_path=str(fp_model_dir / "Llama-3B"),
                quant_format="oq",
                oq_level=4.0,
            )
            with pytest.raises(HTTPException) as exc_info:
                await admin_routes.start_oq_quantization(oq_req, is_admin=True)
            assert exc_info.value.status_code == 400
            assert "Insufficient free disk space" in exc_info.value.detail
        finally:
            admin_routes._oq_manager = prev_mgr

    def test_quant_preflight_module_imports_without_mlx_or_admin(self):
        import subprocess
        import sys

        code = (
            "import sys; import omlx.quant_preflight; "
            "assert 'mlx' not in sys.modules; "
            "assert 'mlx.core' not in sys.modules; "
            "assert 'omlx.admin' not in sys.modules"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert result.returncode == 0, result.stderr

    def test_validate_quant_preflight_surface_guidance_and_typed_error(
        self, tmp_path, monkeypatch
    ):
        from omlx.quant_preflight import PreflightError, validate_quant_preflight

        monkeypatch.setattr(
            shutil,
            "disk_usage",
            lambda _p: shutil._ntuple_diskusage(
                total=50_000_000_000, used=10_000_000_000, free=40_000_000_000
            ),
        )
        monkeypatch.setattr(
            "omlx.utils.psutil_compat.virtual_memory",
            lambda: SimpleNamespace(available=2_000_000_000),
        )

        with pytest.raises(PreflightError) as web_exc:
            validate_quant_preflight(
                tmp_path,
                1_000_000_000,
                8_000_000_000,
                memory_mode="full_model",
                surface="web",
            )
        assert isinstance(web_exc.value, ValueError)
        assert web_exc.value.reason == "ram"
        assert "allow_low_memory=true" in str(web_exc.value)

        with pytest.raises(PreflightError) as cli_stream_exc:
            validate_quant_preflight(
                tmp_path,
                1_000_000_000,
                8_000_000_000,
                memory_mode="full_model",
                surface="cli",
                can_stream=True,
            )
        assert "--streaming" in str(cli_stream_exc.value)
        assert "--allow-low-memory" in str(cli_stream_exc.value)

        with pytest.raises(PreflightError) as cli_nostream_exc:
            validate_quant_preflight(
                tmp_path,
                1_000_000_000,
                8_000_000_000,
                memory_mode="full_model",
                surface="cli",
                can_stream=False,
            )
        assert "--streaming" not in str(cli_nostream_exc.value)
        assert "--allow-low-memory" in str(cli_nostream_exc.value)

    def test_estimate_sym_block_int_streaming_false_and_target_bpw(self, tmp_path):
        from omlx.sym_block_int import estimate_sym_block_int

        model_dir = tmp_path / "mini-model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text('{"model_type": "llama"}\n')
        shard = model_dir / "model.safetensors"
        self._write_minimal_safetensors(
            shard,
            {
                "model.layers.0.self_attn.q_proj.weight": ("BF16", [128, 128]),
                "model.layers.0.mlp.down_proj.weight": ("BF16", [128, 128]),
            },
        )
        source_bytes = shard.stat().st_size

        est_stream = estimate_sym_block_int(model_dir, "w6s", streaming=True)
        assert est_stream["memory_mode"] == "streaming"

        est_full = estimate_sym_block_int(model_dir, "w6s", streaming=False)
        assert est_full["memory_mode"] == "full_model"
        assert est_full["memory_streaming"] == max(256 * 1024 * 1024, source_bytes)

        est_bpw = estimate_sym_block_int(
            model_dir, "w6s", streaming=True, target_bpw=4.5
        )
        assert est_bpw["memory_mode"] == "full_model"
        assert est_bpw["memory_streaming"] == max(256 * 1024 * 1024, source_bytes)


class TestQuantOptionDefaults:
    def test_defaults_shared_across_request_and_task(self):
        from omlx.admin.oq_manager import (
            QUANT_DEFAULTS,
            QuantTask,
            default_hadamard_for_format,
        )

        req = admin_routes.OQStartRequest(model_path="/tmp/model")
        task = QuantTask(
            task_id="t1",
            model_name="m",
            model_path="/tmp/model",
            oq_level=4.0,
            output_name="out",
            output_path="/tmp/out",
        )

        assert req.hadamard is None
        assert default_hadamard_for_format("oq") is False
        assert default_hadamard_for_format("gomlx_sym") is True
        assert req.sym_preset == QUANT_DEFAULTS.sym_preset == "w6s"
        for field_name in (
            "quant_format",
            "group_size",
            "sensitivity_model_path",
            "text_only",
            "dtype",
            "preserve_mtp",
            "auto_proxy_sensitivity",
            "enhanced",
            "imatrix_cache_path",
            "imatrix_reuse_cache",
            "imatrix_strict",
            "imatrix_num_samples",
            "imatrix_seq_length",
            "mtp_assistant_model_path",
            "preserve_ngram_table",
            "sym_mse_clip",
            "sym_quantize_experts",
            "sym_hessian_refine",
            "sym_include_quantized",
        ):
            assert getattr(req, field_name) == getattr(QUANT_DEFAULTS, field_name)
            assert getattr(task, field_name) == getattr(QUANT_DEFAULTS, field_name)

    @pytest.mark.asyncio
    async def test_start_route_oq_hadamard_default_and_override(
        self, fp_model_dir, tmp_path, monkeypatch
    ):
        source = fp_model_dir / "Llama-3B"
        calls = []

        def _fake_quantize(model_path, output_path, *args, **kwargs):
            calls.append(kwargs)
            Path(output_path).mkdir(parents=True)

        monkeypatch.setattr("omlx.oq.quantize_oq_streaming", _fake_quantize)
        manager = OQManager(model_dirs=[str(fp_model_dir)])
        settings_manager = ModelSettingsManager(tmp_path)
        pool = SimpleNamespace(
            _entries={"Llama-3B": SimpleNamespace(model_path=str(source))}
        )
        monkeypatch.setattr(admin_routes, "_oq_manager", manager)
        monkeypatch.setattr(admin_routes, "_get_engine_pool", lambda: pool)
        monkeypatch.setattr(
            admin_routes, "_get_settings_manager", lambda: settings_manager
        )

        res_default = await admin_routes.start_oq_quantization(
            admin_routes.OQStartRequest(model_path=str(source), oq_level=4),
            is_admin=True,
        )
        await manager._active_tasks[res_default["task"]["task_id"]]
        assert res_default["task"]["hadamard"] is False

        res_explicit = await admin_routes.start_oq_quantization(
            admin_routes.OQStartRequest(
                model_path=str(source), oq_level=4, hadamard=True
            ),
            is_admin=True,
        )
        await manager._active_tasks[res_explicit["task"]["task_id"]]
        assert res_explicit["task"]["hadamard"] is True
        assert [call["hadamard"] for call in calls] == [False, True]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "bad_kwargs, expected_msg",
        [
            ({"imatrix_num_samples": 0}, "imatrix_num_samples"),
            ({"imatrix_num_samples": 4097}, "imatrix_num_samples"),
            ({"imatrix_seq_length": 63}, "imatrix_seq_length"),
            ({"imatrix_seq_length": 8193}, "imatrix_seq_length"),
        ],
    )
    async def test_hadamard_enforces_imatrix_bounds(
        self, fp_model_dir, monkeypatch, bad_kwargs, expected_msg
    ):
        source = fp_model_dir / "Llama-3B"
        manager = OQManager(model_dirs=[str(fp_model_dir)])
        monkeypatch.setattr(admin_routes, "_oq_manager", manager)

        with pytest.raises(ValueError, match=expected_msg):
            await manager.start_quantization(
                str(source), 4, enhanced=False, hadamard=True, **bad_kwargs
            )

        client = TestOQPathConfinement._make_client()
        resp = client.post(
            "/admin/api/oq/start",
            json={
                "model_path": str(source),
                "oq_level": 4,
                "enhanced": False,
                "hadamard": True,
                **bad_kwargs,
            },
        )
        assert resp.status_code == 400
        assert expected_msg in resp.json()["detail"]
        assert manager.get_tasks() == []

    def test_estimate_oq_forwards_group_size(self, fp_model_dir, monkeypatch):
        from omlx.admin.oq_manager import QUANT_DEFAULTS

        source = fp_model_dir / "Llama-3B"
        seen_group_sizes: list[int] = []

        def _fake_estimate(model_path, oq_level, group_size=64, **kwargs):
            seen_group_sizes.append(group_size)
            return {
                "group_size": group_size,
                "output_size_bytes": 1024,
                "memory_streaming_bytes": 1024,
            }

        manager = OQManager(model_dirs=[str(fp_model_dir)])
        monkeypatch.setattr(admin_routes, "_oq_manager", manager)
        monkeypatch.setattr("omlx.oq.estimate_bpw_and_size", _fake_estimate)
        client = TestOQPathConfinement._make_client()

        resp_default = client.get(
            "/admin/api/oq/estimate",
            params={"model_path": str(source), "oq_level": 4},
        )
        assert resp_default.status_code == 200
        assert resp_default.json()["group_size"] == QUANT_DEFAULTS.group_size

        resp_override = client.get(
            "/admin/api/oq/estimate",
            params={"model_path": str(source), "oq_level": 4, "group_size": 128},
        )
        assert resp_override.status_code == 200
        assert resp_override.json()["group_size"] == 128
        assert seen_group_sizes == [QUANT_DEFAULTS.group_size, 128]


class TestSymPresetManifest:
    """Backend SymBlock preset manifest stays derived from sym_block_int.py."""

    def test_manifest_matches_sym_block_int_constants(self):
        from omlx.sym_block_int import (
            PRESETS,
            _AUTO_BUDGET_BPW,
            _DENSE_ONLY_PRESETS,
            _MOE_EXPERT_PRESETS,
        )

        manifest = admin_routes._build_sym_preset_manifest()
        assert len(manifest) == len(PRESETS)
        assert manifest[0]["id"] == "w6s"
        assert {entry["id"] for entry in manifest} == set(PRESETS)

        for entry in manifest:
            pid = entry["id"]
            dense_bits, mlp_bits = PRESETS[pid]
            is_dense_only = pid in _DENSE_ONLY_PRESETS
            is_moe_preset = pid in _MOE_EXPERT_PRESETS
            assert entry["i18n_key"] == f"models.oq.sym_preset.{pid}"
            assert entry["source_pool"] == (
                "mlx_quantized" if is_dense_only else "full_precision"
            )
            assert entry["dense_bits"] == dense_bits
            assert entry["mlp_bits"] == mlp_bits
            assert entry["target_bpw"] == _AUTO_BUDGET_BPW.get(pid)
            assert entry["supports_experts"] is (not is_dense_only)
            assert entry["defaults"] == {
                "hadamard": True,
                "mse_clip": True,
                "quantize_experts": is_moe_preset,
                "hessian_refine": False,
                "include_quantized": is_dense_only,
            }

    def test_manifest_defaults_track_quant_defaults(self, monkeypatch):
        from omlx.admin.oq_manager import QuantOptionDefaults

        custom_defaults = QuantOptionDefaults(
            sym_hadamard=False,
            sym_mse_clip=False,
            sym_hessian_refine=True,
        )
        monkeypatch.setattr(admin_routes, "QUANT_DEFAULTS", custom_defaults)

        manifest = admin_routes._build_sym_preset_manifest()
        assert manifest
        for entry in manifest:
            defaults = entry["defaults"]
            assert defaults["hadamard"] is False
            assert defaults["mse_clip"] is False
            assert defaults["hessian_refine"] is True

    @pytest.mark.asyncio
    async def test_list_oq_models_includes_sym_presets(self, fp_model_dir, monkeypatch):
        manager = OQManager(model_dirs=[str(fp_model_dir)])
        monkeypatch.setattr(admin_routes, "_oq_manager", manager)

        payload = await admin_routes.list_oq_models(is_admin=True)
        assert "models" in payload
        assert "all_models" in payload
        assert "sym_presets" in payload
        assert payload["sym_presets"] == admin_routes._build_sym_preset_manifest()


class TestOQPathConfinement:
    """Verify oQ estimate/start routes and OQManager confine all model paths."""

    @staticmethod
    def _make_client():
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        async def _fake_require_admin():
            return True

        app = FastAPI()
        app.include_router(admin_routes.router)
        app.dependency_overrides[admin_routes.require_admin] = _fake_require_admin
        return TestClient(app)

    @staticmethod
    def _write_model(path: Path) -> Path:
        path.mkdir(parents=True, exist_ok=True)
        (path / "config.json").write_text(
            json.dumps({"model_type": "llama", "num_hidden_layers": 2})
        )
        (path / "model.safetensors").write_bytes(b"\x00" * 4096)
        return path

    def test_estimate_oq_rejects_unconfined_paths(self, tmp_path, monkeypatch):
        model_dir = tmp_path / "models"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(json.dumps({"model_type": "llama"}))
        valid_model = self._write_model(model_dir / "Llama-3B")
        outside_model = self._write_model(tmp_path / "outside-model")
        symlink_model = model_dir / "Symlink-Model"
        symlink_model.symlink_to(outside_model)
        traversal = str(model_dir / "Llama-3B" / ".." / ".." / "outside-model")

        manager = OQManager(model_dirs=[str(model_dir)])
        monkeypatch.setattr(admin_routes, "_oq_manager", manager)
        client = self._make_client()

        for params in (
            {"model_path": str(outside_model)},
            {"model_path": str(outside_model), "quant_format": "gomlx_sym"},
            {"model_path": traversal},
            {"model_path": str(model_dir)},
            {"model_path": str(symlink_model)},
            {
                "model_path": str(valid_model),
                "mtp_assistant_model_path": str(outside_model),
            },
        ):
            resp = client.get("/admin/api/oq/estimate", params=params)
            assert resp.status_code == 400, params

        empty_manager = OQManager(model_dirs=[])
        monkeypatch.setattr(admin_routes, "_oq_manager", empty_manager)
        resp_empty = client.get(
            "/admin/api/oq/estimate", params={"model_path": str(valid_model)}
        )
        assert resp_empty.status_code == 400

    def test_start_oq_route_rejects_unconfined_paths(self, tmp_path, monkeypatch):
        model_dir = tmp_path / "models"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(json.dumps({"model_type": "llama"}))
        valid_model = self._write_model(model_dir / "Llama-3B")
        outside_model = self._write_model(tmp_path / "outside-model")
        symlink_model = model_dir / "Symlink-Model"
        symlink_model.symlink_to(outside_model)
        traversal = str(model_dir / "Llama-3B" / ".." / ".." / "outside-model")

        manager = OQManager(model_dirs=[str(model_dir)])
        monkeypatch.setattr(admin_routes, "_oq_manager", manager)
        client = self._make_client()

        for payload in (
            {"model_path": str(outside_model), "oq_level": 4},
            {
                "model_path": str(outside_model),
                "quant_format": "gomlx_sym",
                "sym_preset": "w6s",
            },
            {"model_path": traversal, "oq_level": 4},
            {"model_path": str(model_dir), "oq_level": 4},
            {"model_path": str(symlink_model), "oq_level": 4},
            {
                "model_path": str(valid_model),
                "oq_level": 4,
                "sensitivity_model_path": str(outside_model),
            },
            {
                "model_path": str(valid_model),
                "oq_level": 4,
                "mtp_assistant_model_path": str(outside_model),
            },
        ):
            resp = client.post("/admin/api/oq/start", json=payload)
            assert resp.status_code == 400, payload

        assert manager.get_tasks() == []

        empty_manager = OQManager(model_dirs=[])
        monkeypatch.setattr(admin_routes, "_oq_manager", empty_manager)
        resp_empty = client.post(
            "/admin/api/oq/start",
            json={"model_path": str(valid_model), "oq_level": 4},
        )
        assert resp_empty.status_code == 400
        assert empty_manager.get_tasks() == []

    @pytest.mark.asyncio
    async def test_oq_manager_start_methods_enforce_confinement(self, tmp_path):
        model_dir = tmp_path / "models"
        model_dir.mkdir()
        valid_model = self._write_model(model_dir / "Llama-3B")
        outside_model = self._write_model(tmp_path / "outside-model")

        manager = OQManager(model_dirs=[str(model_dir)])
        with pytest.raises(ValueError, match="configured model directories"):
            await manager.start_quantization(str(outside_model), 4)
        with pytest.raises(ValueError, match="configured model directories"):
            await manager.start_quantization(
                str(valid_model), 4, sensitivity_model_path=str(outside_model)
            )
        with pytest.raises(ValueError, match="configured model directories"):
            await manager.start_quantization(
                str(valid_model), 4, mtp_assistant_model_path=str(outside_model)
            )
        with pytest.raises(ValueError, match="configured model directories"):
            await manager.start_sym_quantization(str(outside_model), "w6s")

        empty_manager = OQManager(model_dirs=[])
        with pytest.raises(ValueError, match="configured model directories"):
            await empty_manager.start_quantization(str(valid_model), 4)
        with pytest.raises(ValueError, match="configured model directories"):
            await empty_manager.start_sym_quantization(str(valid_model), "w6s")

        assert manager.get_tasks() == []
        assert empty_manager.get_tasks() == []

    def test_estimate_oq_allows_hf_cache_snapshot(self, tmp_path, monkeypatch):
        hf_cache = tmp_path / "hf_cache"
        snapshot = hf_cache / "models--Org--Llama-3B" / "snapshots" / "abc123"
        self._write_model(snapshot)

        manager = OQManager(model_dirs=[str(hf_cache)])
        monkeypatch.setattr(admin_routes, "_oq_manager", manager)
        monkeypatch.setattr(
            "omlx.oq.estimate_bpw_and_size",
            lambda model_path, oq_level, **kwargs: {
                "model_path": model_path,
                "oq_level": oq_level,
            },
        )
        client = self._make_client()

        resp = client.get(
            "/admin/api/oq/estimate",
            params={"model_path": str(snapshot), "oq_level": 4},
        )
        assert resp.status_code == 200
        assert resp.json()["model_path"] == str(snapshot.resolve())

    def test_start_oq_route_confines_imatrix_cache_path(self, tmp_path, monkeypatch):
        from omlx.oq import _imatrix_metadata_path

        model_dir = tmp_path / "models"
        model_dir.mkdir()
        valid_model = self._write_model(model_dir / "Llama-3B")

        outside_dir = tmp_path / "outside"
        outside_dir.mkdir()
        outside_canary = outside_dir / "canary.npz"
        outside_canary.write_bytes(b"")
        outside_meta = outside_dir / "outside.json"
        outside_meta.write_text("{}")

        symlink_npz = model_dir / "escape.npz"
        symlink_npz.symlink_to(outside_canary)
        symlink_dir = model_dir / "escape_dir"
        symlink_dir.symlink_to(outside_dir)
        symlink_non_npz = model_dir / "config_link.npz"
        symlink_non_npz.symlink_to(valid_model / "config.json")

        sidecar_target = model_dir / "sidecar_escape.npz"
        _imatrix_metadata_path(sidecar_target).symlink_to(outside_meta)

        dir_named_npz = model_dir / "dir.npz"
        dir_named_npz.mkdir()

        traversal = str(model_dir / "Llama-3B" / ".." / ".." / "outside" / "canary.npz")

        manager = OQManager(model_dirs=[str(model_dir)])

        async def _noop_run(task_id):
            return None

        monkeypatch.setattr(manager, "_run_quantization", _noop_run)
        monkeypatch.setattr(admin_routes, "_oq_manager", manager)
        settings_manager = ModelSettingsManager(tmp_path)
        pool = SimpleNamespace(_entries={})
        monkeypatch.setattr(admin_routes, "_get_engine_pool", lambda: pool)
        monkeypatch.setattr(
            admin_routes, "_get_settings_manager", lambda: settings_manager
        )
        client = self._make_client()

        base_payload = {
            "model_path": str(valid_model),
            "oq_level": 4.0,
            "dtype": "bfloat16",
            "enhanced": True,
            "imatrix_reuse_cache": True,
            "imatrix_num_samples": 1,
            "imatrix_seq_length": 64,
            "allow_low_memory": True,
        }

        for bad_path in (
            str(outside_canary),
            traversal,
            str(symlink_npz),
            str(symlink_dir / "nested" / "cache.npz"),
            str(sidecar_target),
            str(model_dir / "cache.json"),
            str(model_dir / "cache"),
            str(model_dir / ".npz"),
            str(symlink_non_npz),
            str(dir_named_npz),
            f"{model_dir / 'cache.npz'}/",
            "   ",
        ):
            resp = client.post(
                "/admin/api/oq/start",
                json={**base_payload, "imatrix_cache_path": bad_path},
            )
            assert resp.status_code == 400, bad_path

        resp_non_enhanced = client.post(
            "/admin/api/oq/start",
            json={
                "model_path": str(valid_model),
                "oq_level": 4.0,
                "enhanced": False,
                "imatrix_cache_path": str(outside_canary),
            },
        )
        assert resp_non_enhanced.status_code == 400
        assert manager.get_tasks() == []

        valid_cache = model_dir / "custom_caches" / "nested" / "llama.npz"
        resp_ok = client.post(
            "/admin/api/oq/start",
            json={**base_payload, "imatrix_cache_path": str(valid_cache)},
        )
        assert resp_ok.status_code == 200
        assert resp_ok.json()["task"]["imatrix_cache_path"] == str(
            valid_cache.resolve()
        )

    @pytest.mark.asyncio
    async def test_oq_manager_confines_imatrix_cache_path(self, tmp_path, monkeypatch):
        from omlx.oq import _imatrix_metadata_path

        model_dir = tmp_path / "models"
        model_dir.mkdir()
        valid_model = self._write_model(model_dir / "Llama-3B")

        outside_dir = tmp_path / "outside"
        outside_dir.mkdir()
        outside_canary = outside_dir / "canary.npz"
        outside_meta = outside_dir / "outside.json"

        symlink_npz = model_dir / "escape.npz"
        symlink_npz.symlink_to(outside_canary)

        sidecar_target = model_dir / "sidecar_escape.npz"
        _imatrix_metadata_path(sidecar_target).symlink_to(outside_meta)

        dir_named_npz = model_dir / "dir.npz"
        dir_named_npz.mkdir()

        traversal = str(model_dir / "Llama-3B" / ".." / ".." / "outside" / "canary.npz")

        manager = OQManager(model_dirs=[str(model_dir)])

        async def _noop_run(task_id):
            return None

        monkeypatch.setattr(manager, "_run_quantization", _noop_run)

        for bad_path, match in (
            (str(outside_canary), "configured model directories"),
            (traversal, "configured model directories"),
            (str(symlink_npz), "configured model directories"),
            (str(sidecar_target), "configured model directories"),
            (str(model_dir / "cache.txt"), r"\.npz"),
            (str(dir_named_npz), "directory"),
            ("   ", "must not be empty"),
        ):
            with pytest.raises(ValueError, match=match):
                await manager.start_quantization(
                    str(valid_model),
                    4,
                    enhanced=True,
                    imatrix_cache_path=bad_path,
                    imatrix_num_samples=1,
                    imatrix_seq_length=64,
                    allow_low_memory=True,
                )

        with pytest.raises(ValueError, match="configured model directories"):
            await manager.start_quantization(
                str(valid_model),
                4,
                enhanced=False,
                imatrix_cache_path=str(outside_canary),
                allow_low_memory=True,
            )

        assert manager.get_tasks() == []

        default_task = await manager.start_quantization(
            str(valid_model),
            4,
            enhanced=True,
            imatrix_cache_path="",
            imatrix_num_samples=1,
            imatrix_seq_length=64,
            allow_low_memory=True,
        )
        await manager._active_tasks[default_task.task_id]
        assert ".oqe_imatrix" in default_task.imatrix_cache_path
        assert default_task.imatrix_cache_path.endswith("-s1-l64.npz")
        assert (
            Path(default_task.imatrix_cache_path)
            .resolve()
            .is_relative_to(model_dir.resolve())
        )

        custom_cache = model_dir / "custom_caches" / "nested" / "llama.npz"
        custom_task = await manager.start_quantization(
            str(valid_model),
            3,
            enhanced=True,
            imatrix_cache_path=str(custom_cache),
            imatrix_num_samples=1,
            imatrix_seq_length=64,
            allow_low_memory=True,
        )
        await manager._active_tasks[custom_task.task_id]
        assert custom_task.imatrix_cache_path == str(custom_cache.resolve())
