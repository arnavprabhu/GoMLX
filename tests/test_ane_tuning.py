# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import re
from types import SimpleNamespace

import pytest

from omlx.admin import ane_tuning
from omlx.custom_kernels.quant_matmul import ane as fast
from omlx.model_settings import ModelSettings
from omlx.utils import hardware

_REAL_BANK_COMPILER_AVAILABLE = fast.ane_bank_compiler_available


@pytest.fixture(autouse=True)
def _clear_runs(monkeypatch):
    ane_tuning._runs.clear()
    monkeypatch.setattr(ane_tuning, "_pin_speed_priority", lambda pool: None)
    monkeypatch.setattr(
        ane_tuning, "_restore_speed_priority", lambda pool, previous: None
    )
    # run_tuning preflights the compiler probes; the pipeline tests here drive
    # a mocked measurement stack on runners without the extension, so pretend
    # the compiler exists. Unavailable-path tests re-stub the probes.
    monkeypatch.setattr(fast, "ane_available", lambda: True)
    monkeypatch.setattr(fast, "ane_bank_compiler_available", lambda: True)
    yield
    ane_tuning._runs.clear()


def test_nax_fraction_grid_covers_faster_gpu_balance(monkeypatch):
    import omlx.custom_kernels.nax as nax

    monkeypatch.setattr(nax, "is_nax_available", lambda: True)
    assert ane_tuning._fraction_grid() == [0.15, 0.25, 0.35, 0.45, 0.53]


def test_cpu_worker_search_space_is_independent_of_saved_settings():
    assert ane_tuning._cpu_thread_grid() == [6, 8, 10, 12, 14, 16]
    assert ane_tuning._COARSE_SAMPLES == 7
    assert ane_tuning._FINALIST_SAMPLES == 9


def test_candidate_settings_are_transient_copy():
    base = ModelSettings(qwen35_ane_prefill_tail_padding_min_tokens=1500)
    request = ane_tuning.ANETuningRequest(model_id="qwen", sequence_length=2048)
    candidate = ane_tuning._Candidate(
        "test", True, 0.25, True, 0.35, True, 0.125, 0.20, 0.10
    )

    tuned = ane_tuning._settings_for_candidate(base, request, candidate)

    assert tuned is not base
    assert tuned.qwen35_ane_prefill_enabled is True
    assert tuned.qwen35_ane_prefill_fraction == 0.25
    assert tuned.qwen35_ane_prefill_gdn_fraction == 0.35
    assert tuned.qwen35_ane_prefill_cpu_enabled is True
    assert tuned.qwen35_ane_prefill_cpu_fraction == 0.125
    assert tuned.qwen35_ane_prefill_cpu_down_fraction == 0.20
    assert tuned.qwen35_ane_prefill_cpu_gdn_fraction == 0.10
    assert tuned.qwen35_ane_prefill_tail_padding_min_tokens == 0
    assert base.qwen35_ane_prefill_enabled is False
    assert base.qwen35_ane_prefill_fraction is None
    assert base.qwen35_ane_prefill_tail_padding_min_tokens == 1500


def test_candidate_settings_preserve_single_ane_mode():
    base = ModelSettings(qwen35_ane_prefill_dual_ane=False)
    request = ane_tuning.ANETuningRequest(model_id="qwen")
    candidate = ane_tuning._Candidate(
        "single", True, 0.45, True, 0.45, True, 0.14, 0.20, 0.13
    )

    tuned = ane_tuning._settings_for_candidate(base, request, candidate)

    assert tuned.qwen35_ane_prefill_dual_ane is False
    assert tuned.qwen35_ane_prefill_cpu_enabled is True
    assert tuned.qwen35_ane_prefill_cpu_fraction == 0.14
    assert tuned.qwen35_ane_prefill_cpu_down_fraction == 0.20
    assert tuned.qwen35_ane_prefill_cpu_gdn_fraction == 0.13


def test_candidate_settings_apply_tuner_boolean_overrides():
    base = ModelSettings(qwen35_ane_prefill_cpu_shared_resource=True)
    request = ane_tuning.ANETuningRequest(
        model_id="qwen",
        allow_cpu=False,
        allow_cpu_gate=False,
        allow_cpu_down=False,
        allow_ane_gdn=False,
        allow_cpu_gdn=False,
        allow_cpu_shared_resource=False,
    )
    candidate = ane_tuning._Candidate(
        "constrained", True, 0.45, True, 0.45, True, 0.14, 0.20, 0.13
    )

    tuned = ane_tuning._settings_for_candidate(base, request, candidate)

    assert tuned.qwen35_ane_prefill_enabled is True
    assert tuned.qwen35_ane_prefill_gdn is False
    assert tuned.qwen35_ane_prefill_cpu_enabled is False
    assert tuned.qwen35_ane_prefill_cpu_fraction == 0.0
    assert tuned.qwen35_ane_prefill_cpu_down_fraction == 0.0
    assert tuned.qwen35_ane_prefill_cpu_gdn_fraction == 0.0
    assert tuned.qwen35_ane_prefill_cpu_shared_resource is False


def test_fused_candidate_uses_per_ane_fraction_and_one_cpu_hidden_share():
    base = ModelSettings(qwen35_ane_prefill_cpu_down_fraction=0.2)
    request = ane_tuning.ANETuningRequest(model_id="qwen")
    candidate = ane_tuning._Candidate(
        label="fused",
        enabled=True,
        mlp_fraction=0.19,
        cpu_enabled=True,
        cpu_fraction=0.14,
        cpu_down_fraction=0.2,
        fused_down=True,
        cpu_threads=12,
    )

    tuned = ane_tuning._settings_for_candidate(base, request, candidate)

    assert tuned.qwen35_ane_prefill_fused_down is True
    assert tuned.qwen35_ane_prefill_fraction == 0.19
    assert tuned.qwen35_ane_prefill_cpu_fraction == 0.14
    assert tuned.qwen35_ane_prefill_cpu_down_fraction == 0.0
    assert tuned.qwen35_ane_prefill_cpu_threads == 12


def test_fused_profile_refinement_balances_aggregate_dual_ane_width():
    candidate = ane_tuning._Candidate(
        label="fused",
        enabled=True,
        mlp_fraction=0.19,
        cpu_enabled=True,
        cpu_fraction=0.14,
        fused_down=True,
    )
    operations = 64
    result = {
        "_profile": {
            "mlp": {
                "operations": operations,
                "ane0_eval_ns": 10e6 * operations,
                "ane1_eval_ns": 10e6 * operations,
                "cpu_completion_ns": 10e6 * operations,
                "gpu_completion_ns": 10e6 * operations,
            }
        }
    }

    refined = ane_tuning._profile_refinement(candidate, result)

    assert refined.mlp_fraction == 0.19
    assert refined.cpu_fraction == 0.14
    assert refined.fused_down is True


def test_tuner_overrides_reduce_planned_search_matrix():
    full = ane_tuning.create_run(ane_tuning.ANETuningRequest(model_id="full"))
    constrained = ane_tuning.create_run(
        ane_tuning.ANETuningRequest(
            model_id="constrained",
            allow_cpu=False,
            allow_ane_gdn=False,
        )
    )

    assert constrained.total == 9
    assert constrained.total < full.total


def test_full_model_profile_rebalances_representative_prediction(monkeypatch):
    monkeypatch.setattr(
        ane_tuning, "_fraction_grid", lambda: [0.4, 0.45, 0.5, 0.53, 0.6]
    )
    candidate = ane_tuning._Candidate(
        "predicted", True, 0.5, True, 0.6, True, 0.125, 0.25
    )
    result = {
        "_profile": {
            "mlp": {
                "operations": 192,
                "ane0_eval_ns": 19.03e6 * 192,
                "ane1_eval_ns": 18.97e6 * 192,
                "cpu_completion_ns": 16.33e6 * 192,
                "gpu_completion_ns": 16.20e6 * 192,
            },
            "gdn": {
                "operations": 144,
                "ane0_eval_ns": 11.47e6 * 144,
                "ane1_eval_ns": 11.48e6 * 144,
                "gpu_completion_ns": 8.72e6 * 144,
            },
        }
    }

    refined = ane_tuning._profile_refinement(candidate, result)

    assert refined.mlp_fraction == 0.465
    assert refined.cpu_fraction == 0.135
    assert refined.cpu_down_fraction == 0.25
    assert refined.gdn_fraction == 0.53


def test_profile_refinement_reads_only_native_profile_keys():
    """Every key the refinement consumes must exist in the native schema.

    Regression guard: profile refinement must stay synchronized with the
    metrics exported by the compiled native extension.
    """
    import inspect

    from omlx.custom_kernels.quant_matmul import ane as fast

    source = inspect.getsource(ane_tuning._profile_refinement)
    used = set(re.findall(r'\.get\("([a-z0-9_]+_ns|operations)"', source))
    assert used, "expected the refinement to read profile keys"
    missing = used - set(fast._ANE_PROFILE_KEYS)
    assert not missing, f"refinement reads keys absent from the schema: {missing}"


def test_full_model_profile_rebalances_three_way_gdn_prediction(monkeypatch):
    monkeypatch.setattr(
        ane_tuning, "_fraction_grid", lambda: [0.4, 0.45, 0.5, 0.53, 0.6]
    )
    candidate = ane_tuning._Candidate(
        "predicted", True, 0.5, True, 0.6, True, 0.0, 0.0, 0.15
    )
    operations = 144
    result = {
        "_profile": {
            "gdn": {
                "operations": operations,
                "ane0_eval_ns": 11.47e6 * operations,
                "ane1_eval_ns": 11.48e6 * operations,
                "cpu_completion_ns": 5.0e6 * operations,
                "gpu_completion_ns": 8.72e6 * operations,
            }
        }
    }

    refined = ane_tuning._profile_refinement(candidate, result)

    assert refined.gdn_fraction == 0.465
    assert refined.cpu_gdn_fraction == 0.25


@pytest.mark.asyncio
async def test_tuner_recommends_best_combined_split(monkeypatch):
    async def measure(run, pool, settings, candidate):
        assert settings.qwen35_ane_prefill_dual_ane is False
        tps = 100.0 if not candidate.enabled else 125.0
        return {
            "label": candidate.label,
            "enabled": candidate.enabled,
            "mlp_fraction": candidate.mlp_fraction,
            "gdn_enabled": candidate.gdn_enabled,
            "gdn_fraction": candidate.gdn_fraction,
            "cpu_enabled": candidate.cpu_enabled,
            "cpu_fraction": candidate.cpu_fraction,
            "cpu_down_fraction": candidate.cpu_down_fraction,
            "processing_tps": tps,
            "samples": [tps],
        }

    async def calibrate(run, engine, settings):
        return ane_tuning._CalibrationChoice(
            mlp_fraction=0.5,
            cpu_fraction=0.125,
            cpu_down_fraction=0.2,
            gdn_enabled=True,
            gdn_fraction=0.5,
            cpu_enabled=True,
            cpu_threads=8,
            cpu_shared_resource=True,
        )

    monkeypatch.setattr(ane_tuning, "_measure_candidate", measure)
    monkeypatch.setattr(ane_tuning, "_calibrate_components", calibrate)
    async def get_engine(*args, **kwargs):
        return object()

    pool = SimpleNamespace(
        _settings_manager=SimpleNamespace(
            get_settings=lambda model_id: ModelSettings()
        ),
        get_loaded_model_ids=lambda: [],
        get_engine=get_engine,
    )
    run = ane_tuning.create_run(
        ane_tuning.ANETuningRequest(model_id="qwen", repeats=1)
    )

    monkeypatch.setattr(hardware, "get_chip_name", lambda: "Apple M2 Max")
    await ane_tuning.run_tuning(run, pool)

    assert run.status == "completed"
    assert run.current == run.total
    assert run.recommendation == {
        "enabled": True,
        "dual_ane": False,
        "mlp_fraction": 0.5,
        "gdn_enabled": True,
        "gdn_fraction": 0.5,
        "cpu_enabled": True,
        "cpu_fraction": 0.125,
        "cpu_down_fraction": 0.2,
        "cpu_gdn_fraction": None,
        "fused_down": False,
        "causal_pipeline": False,
        "attn_mlp_fraction": None,
        "attn_q_gate": False,
        "cpu_threads": 8,
        "cpu_shared_resource": True,
        "processing_tps": 125.0,
        "speedup_percent": 25.0,
        "sequence_length": 2048,
        "tail_padding_min_tokens": 1639,
    }


@pytest.mark.asyncio
async def test_fused_tuner_verifies_the_actual_calibrated_worker_counts(monkeypatch):
    measured_threads = []

    async def measure(run, pool, settings, candidate):
        measured_threads.append(candidate.cpu_threads)
        tps = {None: 100.0, 8: 120.0, 12: 130.0}[candidate.cpu_threads]
        return {
            **ane_tuning._empty_result(candidate),
            "processing_tps": tps,
            "samples": [tps],
        }

    async def calibrate(run, engine, settings):
        return ane_tuning._CalibrationChoice(
            mlp_fraction=0.19,
            cpu_fraction=0.14,
            cpu_down_fraction=0.0,
            gdn_enabled=True,
            gdn_fraction=0.45,
            cpu_enabled=True,
            cpu_threads=8,
            cpu_shared_resource=True,
            fused_down=True,
            alternate_mlp_fraction=0.22,
            alternate_cpu_fraction=0.11,
            alternate_cpu_threads=12,
        )

    monkeypatch.setattr(ane_tuning, "_measure_candidate", measure)
    monkeypatch.setattr(ane_tuning, "_calibrate_components", calibrate)

    async def get_engine(*args, **kwargs):
        return object()

    pool = SimpleNamespace(
        _settings_manager=SimpleNamespace(
            get_settings=lambda model_id: ModelSettings()
        ),
        get_loaded_model_ids=lambda: [],
        get_engine=get_engine,
    )
    run = ane_tuning.create_run(
        ane_tuning.ANETuningRequest(model_id="qwen", repeats=1)
    )

    await ane_tuning.run_tuning(run, pool)

    assert measured_threads == [None, 8, 12]
    assert run.recommendation["cpu_threads"] == 12
    assert run.recommendation["mlp_fraction"] == 0.22
    assert run.recommendation["cpu_fraction"] == 0.11


@pytest.mark.asyncio
async def test_fused_tuner_can_spend_runner_up_slot_on_gdn(monkeypatch):
    measured = []

    async def measure(run, pool, settings, candidate):
        measured.append(
            (candidate.cpu_threads, candidate.gdn_fraction, candidate.cpu_gdn_fraction)
        )
        if not candidate.enabled:
            tps = 100.0
        elif candidate.gdn_fraction == 0.53:
            tps = 130.0
        else:
            tps = 120.0
        return {
            **ane_tuning._empty_result(candidate),
            "processing_tps": tps,
            "samples": [tps],
        }

    async def calibrate(run, engine, settings):
        return ane_tuning._CalibrationChoice(
            mlp_fraction=0.19,
            cpu_fraction=0.14,
            cpu_down_fraction=0.0,
            gdn_enabled=True,
            gdn_fraction=0.45,
            cpu_enabled=True,
            cpu_threads=8,
            cpu_shared_resource=True,
            cpu_gdn_fraction=0.125,
            fused_down=True,
            alternate_mlp_fraction=0.19,
            alternate_cpu_fraction=0.14,
            alternate_cpu_threads=8,
            alternate_gdn_fraction=0.53,
            alternate_cpu_gdn_fraction=0.0,
            alternate_reason="GDN topology",
        )

    monkeypatch.setattr(ane_tuning, "_measure_candidate", measure)
    monkeypatch.setattr(ane_tuning, "_calibrate_components", calibrate)

    async def get_engine(*args, **kwargs):
        return object()

    pool = SimpleNamespace(
        _settings_manager=SimpleNamespace(
            get_settings=lambda model_id: ModelSettings()
        ),
        get_loaded_model_ids=lambda: [],
        get_engine=get_engine,
    )
    run = ane_tuning.create_run(
        ane_tuning.ANETuningRequest(model_id="qwen", repeats=1)
    )

    await ane_tuning.run_tuning(run, pool)

    assert measured == [
        (None, None, None),
        (8, 0.45, 0.125),
        (8, 0.53, 0.0),
    ]
    assert run.recommendation["gdn_fraction"] == 0.53
    assert run.recommendation["cpu_gdn_fraction"] == 0.0


@pytest.mark.asyncio
async def test_full_model_gdn_correction_precedes_worker_runner_up(monkeypatch):
    measured = []

    async def measure(run, pool, settings, candidate):
        measured.append(
            (candidate.cpu_threads, candidate.gdn_fraction, candidate.cpu_gdn_fraction)
        )
        tps = 100.0 if not candidate.enabled else 120.0
        if candidate.gdn_fraction == 0.45:
            tps = 130.0
        return {
            **ane_tuning._empty_result(candidate),
            "processing_tps": tps,
            "samples": [tps],
        }

    async def calibrate(run, engine, settings):
        return ane_tuning._CalibrationChoice(
            mlp_fraction=0.19,
            cpu_fraction=0.14,
            cpu_down_fraction=0.0,
            gdn_enabled=True,
            gdn_fraction=0.50,
            cpu_enabled=True,
            cpu_threads=8,
            cpu_shared_resource=True,
            cpu_gdn_fraction=0.10,
            fused_down=True,
            alternate_mlp_fraction=0.19,
            alternate_cpu_fraction=0.14,
            alternate_cpu_threads=12,
            alternate_gdn_fraction=0.50,
            alternate_cpu_gdn_fraction=0.10,
            alternate_reason="CPU worker count",
        )

    def profile_refinement(candidate, result, gdn_floor=None):
        return ane_tuning.replace(
            candidate,
            gdn_fraction=0.45,
            cpu_gdn_fraction=0.125,
        )

    monkeypatch.setattr(ane_tuning, "_measure_candidate", measure)
    monkeypatch.setattr(ane_tuning, "_calibrate_components", calibrate)
    monkeypatch.setattr(ane_tuning, "_profile_refinement", profile_refinement)

    async def get_engine(*args, **kwargs):
        return object()

    pool = SimpleNamespace(
        _settings_manager=SimpleNamespace(
            get_settings=lambda model_id: ModelSettings(
                qwen35_ane_prefill_cpu_threads=14,
                qwen35_ane_prefill_gdn_fraction=0.60,
            )
        ),
        get_loaded_model_ids=lambda: [],
        get_engine=get_engine,
    )
    run = ane_tuning.create_run(
        ane_tuning.ANETuningRequest(model_id="qwen", repeats=1)
    )

    await ane_tuning.run_tuning(run, pool)

    assert measured == [
        (None, None, None),
        (8, 0.50, 0.10),
        (8, 0.45, 0.125),
    ]
    assert run.recommendation["gdn_fraction"] == 0.45
    assert run.recommendation["cpu_gdn_fraction"] == 0.125


@pytest.mark.asyncio
async def test_tuner_keeps_gpu_for_sub_noise_gain(monkeypatch):
    async def measure(run, pool, settings, candidate):
        tps = 100.5 if candidate.enabled else 100.0
        return {
            "label": candidate.label,
            "enabled": candidate.enabled,
            "mlp_fraction": candidate.mlp_fraction,
            "gdn_enabled": candidate.gdn_enabled,
            "gdn_fraction": candidate.gdn_fraction,
            "cpu_enabled": candidate.cpu_enabled,
            "cpu_fraction": candidate.cpu_fraction,
            "cpu_down_fraction": candidate.cpu_down_fraction,
            "processing_tps": tps,
            "samples": [tps],
        }

    async def calibrate(run, engine, settings):
        return ane_tuning._CalibrationChoice(
            0.5, 0.125, 0.2, True, 0.5, True, 8, True
        )

    monkeypatch.setattr(ane_tuning, "_measure_candidate", measure)
    monkeypatch.setattr(ane_tuning, "_calibrate_components", calibrate)
    async def get_engine(*args, **kwargs):
        return object()

    pool = SimpleNamespace(
        _settings_manager=SimpleNamespace(
            get_settings=lambda model_id: ModelSettings()
        ),
        get_loaded_model_ids=lambda: [],
        get_engine=get_engine,
    )
    run = ane_tuning.create_run(
        ane_tuning.ANETuningRequest(model_id="qwen", repeats=1)
    )

    await ane_tuning.run_tuning(run, pool)

    assert run.status == "completed"
    assert run.recommendation["enabled"] is False
    assert run.recommendation["processing_tps"] == 100.0


def _trace(mlp_ops: int = 0, gdn_ops: int = 0, profiling: bool = True) -> dict:
    return {
        "profiling_available": profiling,
        "sequence_length": 8192,
        "categories": {
            "mlp": {"operations": mlp_ops},
            "gdn": {"operations": gdn_ops},
        },
    }


def test_ane_execution_observed_distinguishes_compiled_from_ran():
    # Programs compiled but no operation ran: the fixed-shape check failed.
    assert ane_tuning._ane_execution_observed(_trace(mlp_ops=0, gdn_ops=0)) is False
    assert ane_tuning._ane_execution_observed(_trace(mlp_ops=126)) is True
    assert ane_tuning._ane_execution_observed(_trace(gdn_ops=48)) is True


def test_required_mlp_execution_cannot_be_masked_by_gdn():
    trace = _trace(mlp_ops=0, gdn_ops=48)

    assert ane_tuning._ane_execution_observed(trace, require_mlp=True) is False
    assert (
        ane_tuning._ane_execution_observed(
            trace, require_mlp=True, require_gdn=True
        )
        is False
    )


def test_ane_execution_is_unknown_without_the_profiler():
    """Zero counters prove nothing when the profiler never ran.

    ane_profile_set_enabled() can return False, and the import is
    wrapped in a bare except, so the counters are zero regardless of what the
    hardware did. Treating that as an idle ANE would reject working candidates.
    """
    assert ane_tuning._ane_execution_observed(None) is None
    assert ane_tuning._ane_execution_observed({}) is None
    assert ane_tuning._ane_execution_observed(_trace(profiling=False)) is None
    assert (
        ane_tuning._ane_execution_observed(_trace(mlp_ops=126, profiling=False)) is None
    )


def test_prefill_step_size_ignores_the_qwen35_floor():
    """The qwen35 floor is zeroed on any ANE-aligned engine, so the config
    value alone is the right hint and the floor must not inflate it."""
    engine = SimpleNamespace(
        _scheduler_config=SimpleNamespace(prefill_step_size=2048),
        _engine=SimpleNamespace(
            engine=SimpleNamespace(
                scheduler=SimpleNamespace(_qwen35_prefill_floor=4096)
            )
        ),
    )
    assert ane_tuning._prefill_step_size(engine) == 2048


def test_prefill_step_size_reads_scheduler_config():
    engine = SimpleNamespace(_scheduler_config=SimpleNamespace(prefill_step_size=4096))
    assert ane_tuning._prefill_step_size(engine) == 4096
    assert ane_tuning._prefill_step_size(SimpleNamespace()) is None
    bad = SimpleNamespace(_scheduler_config=SimpleNamespace(prefill_step_size="nope"))
    assert ane_tuning._prefill_step_size(bad) is None


def _measure_env(monkeypatch, *, trace):
    """Stub out everything _measure_candidate needs except the guard itself."""

    class _Engine:
        tokenizer = object()
        _scheduler_config = SimpleNamespace(prefill_step_size=2048)

        async def stream_generate(self, **kwargs):
            if False:  # pragma: no cover - never yields
                yield None

    class _Pool:
        async def get_engine(self, model_id, **kwargs):
            return _Engine()

    monkeypatch.setattr(ane_tuning, "_ane_is_active", lambda engine: True)
    monkeypatch.setattr(
        ane_tuning, "_generate_prompt", lambda tok, length, profile: [0] * length
    )

    async def _fake_run_single_test(**kwargs):
        return {"processing_tps": 400.0, "ane_trace": trace}

    monkeypatch.setattr(ane_tuning, "_run_single_test", _fake_run_single_test)
    return _Pool()


@pytest.mark.asyncio
async def test_measure_rejects_candidate_whose_ane_never_executed(monkeypatch):
    """A compiled-but-idle ANE must not be reported as a measured result.

    Regression guard: with sequence_length mismatched to the scheduler's
    prefill chunk size, every chunk fails the fixed-shape check, so the
    candidate really measures GPU-only plus the cost of compiling and pinning
    unused programs. Ranking that against real candidates is misleading.
    """
    pool = _measure_env(monkeypatch, trace=_trace(mlp_ops=0))
    run = ane_tuning.create_run(
        ane_tuning.ANETuningRequest(model_id="qwen", sequence_length=8192, repeats=1)
    )
    candidate = ane_tuning._Candidate("MLP 35%", True, 0.35, False, None)

    with pytest.raises(RuntimeError) as excinfo:
        await ane_tuning._measure_candidate(run, pool, ModelSettings(), candidate)

    message = str(excinfo.value)
    assert "never executed" in message
    # The message must be actionable: name the chunk size to use.
    assert "sequence_length=2048" in message


@pytest.mark.asyncio
async def test_idle_gdn_branch_is_not_blamed_on_chunk_size(monkeypatch):
    """MLP ran on the same chunks, so the chunk width cannot be the cause."""
    pool = _measure_env(monkeypatch, trace=_trace(mlp_ops=126, gdn_ops=0))
    run = ane_tuning.create_run(
        ane_tuning.ANETuningRequest(model_id="qwen", sequence_length=2048, repeats=1)
    )
    candidate = ane_tuning._Candidate("MLP 50%", True, 0.5, True, 0.5)

    with pytest.raises(RuntimeError) as excinfo:
        await ane_tuning._measure_candidate(run, pool, ModelSettings(), candidate)

    message = str(excinfo.value)
    assert "mlp=378, gdn=0" in message
    assert "set sequence_length" not in message


@pytest.mark.asyncio
async def test_measure_accepts_candidate_whose_ane_executed(monkeypatch):
    pool = _measure_env(monkeypatch, trace=_trace(mlp_ops=126))
    run = ane_tuning.create_run(
        ane_tuning.ANETuningRequest(model_id="qwen", sequence_length=2048, repeats=1)
    )
    candidate = ane_tuning._Candidate("MLP 35%", True, 0.35, False, None)

    result = await ane_tuning._measure_candidate(run, pool, ModelSettings(), candidate)

    assert result["processing_tps"] == 400.0
    assert result["samples"] == [400.0, 400.0, 400.0]


@pytest.mark.asyncio
async def test_sequential_execution_cannot_win_as_two_chunks(monkeypatch):
    pool = _measure_env(monkeypatch, trace=_trace(mlp_ops=126, gdn_ops=96))
    run = ane_tuning.create_run(ane_tuning.ANETuningRequest(model_id="qwen"))
    candidate = ane_tuning._Candidate(
        "Two chunks", True, 0.88, True, 0.5, causal_pipeline=True
    )
    pipeline = SimpleNamespace(active=True, pairs=1, attn_q_gate=False)
    backbone = SimpleNamespace(_omlx_ane_causal_pipeline_config=pipeline)
    monkeypatch.setattr(ane_tuning, "_loaded_model", lambda engine: backbone)

    with pytest.raises(RuntimeError, match="two chunks"):
        await ane_tuning._measure_candidate(run, pool, ModelSettings(), candidate)


@pytest.mark.asyncio
async def test_measure_prompt_uses_four_exact_ane_tiles(monkeypatch):
    """Account for stream_generate consuming the final input token."""
    pool = _measure_env(monkeypatch, trace=_trace(mlp_ops=126))
    lengths = []
    monkeypatch.setattr(
        ane_tuning,
        "_generate_prompt",
        lambda tok, length, profile: lengths.append(length) or [0] * length,
    )
    run = ane_tuning.create_run(
        ane_tuning.ANETuningRequest(model_id="qwen", sequence_length=2048, repeats=1)
    )
    candidate = ane_tuning._Candidate("MLP 35%", True, 0.35, False, None)

    await ane_tuning._measure_candidate(run, pool, ModelSettings(), candidate)

    assert lengths == [2048 + 1, 2048 * 4 + 1]


@pytest.mark.asyncio
async def test_gpu_only_candidate_is_never_rejected_for_idle_ane(monkeypatch):
    """The GPU-only baseline has no ANE trace by design."""
    pool = _measure_env(monkeypatch, trace=None)
    run = ane_tuning.create_run(
        ane_tuning.ANETuningRequest(model_id="qwen", sequence_length=8192, repeats=1)
    )
    candidate = ane_tuning._Candidate("GPU only", False)

    result = await ane_tuning._measure_candidate(run, pool, ModelSettings(), candidate)

    assert result["enabled"] is False
    assert result["processing_tps"] == 400.0


@pytest.mark.asyncio
async def test_candidate_is_kept_when_the_profiler_is_unavailable(monkeypatch):
    """Without the profiler the guard must not fire: it cannot tell either way."""
    pool = _measure_env(monkeypatch, trace=_trace(mlp_ops=0, profiling=False))
    run = ane_tuning.create_run(
        ane_tuning.ANETuningRequest(model_id="qwen", sequence_length=8192, repeats=1)
    )
    candidate = ane_tuning._Candidate("MLP 35%", True, 0.35, False, None)

    result = await ane_tuning._measure_candidate(run, pool, ModelSettings(), candidate)

    assert result["processing_tps"] == 400.0


@pytest.mark.asyncio
async def test_tuner_preserves_partial_matrix_and_failure_reason(monkeypatch):
    async def measure(run, pool, settings, candidate):
        tps = 100.0
        return {
            "label": candidate.label,
            "enabled": candidate.enabled,
            "mlp_fraction": candidate.mlp_fraction,
            "gdn_enabled": candidate.gdn_enabled,
            "gdn_fraction": candidate.gdn_fraction,
            "cpu_enabled": candidate.cpu_enabled,
            "cpu_fraction": candidate.cpu_fraction,
            "cpu_down_fraction": candidate.cpu_down_fraction,
            "processing_tps": tps,
            "samples": [tps],
        }

    async def calibrate(run, engine, settings):
        raise MemoryError("Metal heap exhausted")

    monkeypatch.setattr(ane_tuning, "_measure_candidate", measure)
    monkeypatch.setattr(ane_tuning, "_calibrate_components", calibrate)
    async def get_engine(*args, **kwargs):
        return object()

    pool = SimpleNamespace(
        _settings_manager=SimpleNamespace(
            get_settings=lambda model_id: ModelSettings()
        ),
        get_loaded_model_ids=lambda: [],
        get_engine=get_engine,
    )
    run = ane_tuning.create_run(
        ane_tuning.ANETuningRequest(model_id="qwen", repeats=1)
    )

    await ane_tuning.run_tuning(run, pool)
    snapshot = ane_tuning.run_snapshot(run)

    assert run.status == "error"
    assert run.current == 1
    assert len(snapshot["results"]) == 6
    assert [result["state"] for result in snapshot["results"]] == [
        "completed",
        "failed",
        "pending",
        "pending",
        "pending",
        "pending",
    ]
    assert [result["processing_tps"] for result in snapshot["results"]] == [
        100.0,
        None,
        None,
        None,
        None,
        None,
    ]
    assert snapshot["results"][0]["speedup_percent"] == 0.0
    assert snapshot["results"][1]["error"] == "MemoryError: Metal heap exhausted"
    assert snapshot["termination_reason"] == (
        f"Stopped after 1 of {run.total} tests: MemoryError: Metal heap exhausted"
    )
    # A completed GPU-only baseline survives a later failure as the
    # recommendation: keep ANE off.
    assert snapshot["recommendation"] == {
        "enabled": False,
        "mlp_fraction": None,
        "gdn_enabled": False,
        "gdn_fraction": None,
        "fused_down": False,
        "processing_tps": 100.0,
        "speedup_percent": 0.0,
        "sequence_length": run.request.sequence_length,
        "tail_padding_min_tokens": 0,
    }


@pytest.mark.asyncio
async def test_failed_refinement_keeps_the_verified_prediction(monkeypatch):
    monkeypatch.setattr(
        ane_tuning, "_fraction_grid", lambda: [0.4, 0.45, 0.5, 0.53, 0.6]
    )
    operations = 192

    async def measure(run, pool, settings, candidate):
        if candidate.label == "Profile-refined optimum":
            raise RuntimeError("A required ANE branch never executed")
        tps = 125.0 if candidate.enabled else 100.0
        return {
            **ane_tuning._empty_result(candidate),
            "processing_tps": tps,
            "samples": [tps],
            # Rebalances the 0.5 prediction to 0.35, so the refine slot runs.
            "_profile": {
                "mlp": {
                    "operations": operations,
                    "ane0_eval_ns": 19.0e6 * operations,
                    "ane1_eval_ns": 19.0e6 * operations,
                    "gpu_completion_ns": 10.0e6 * operations,
                }
            },
        }

    async def calibrate(run, engine, settings):
        return ane_tuning._CalibrationChoice(
            mlp_fraction=0.5,
            cpu_fraction=0.0,
            cpu_down_fraction=0.0,
            gdn_enabled=False,
            gdn_fraction=None,
            cpu_enabled=False,
            cpu_threads=8,
            cpu_shared_resource=False,
        )

    monkeypatch.setattr(ane_tuning, "_measure_candidate", measure)
    monkeypatch.setattr(ane_tuning, "_calibrate_components", calibrate)

    async def get_engine(*args, **kwargs):
        return object()

    pool = SimpleNamespace(
        _settings_manager=SimpleNamespace(
            get_settings=lambda model_id: ModelSettings()
        ),
        get_loaded_model_ids=lambda: [],
        get_engine=get_engine,
    )
    run = ane_tuning.create_run(
        ane_tuning.ANETuningRequest(model_id="qwen", repeats=1)
    )

    await ane_tuning.run_tuning(run, pool)
    snapshot = ane_tuning.run_snapshot(run)

    assert run.status == "completed"
    assert snapshot["results"][ane_tuning._REFINE_SLOT]["state"] == "failed"
    assert snapshot["recommendation"]["enabled"] is True
    assert snapshot["recommendation"]["mlp_fraction"] == 0.5
    assert snapshot["recommendation"]["processing_tps"] == 125.0
    assert snapshot["termination_reason"].startswith(
        "Skipped Profile-refined optimum after it failed: RuntimeError"
    )


@pytest.mark.parametrize(
    ("gpu_tps", "tuned_tps", "expected"),
    [
        (349.4, 527.4, 1357),
        (100.0, 125.0, 1639),
        (100.0, 100.0, 0),
        (100.0, 99.0, 0),
        (None, 125.0, 0),
    ],
)
def test_tail_padding_threshold_uses_current_tuner_throughput(
    gpu_tps, tuned_tps, expected
):
    assert ane_tuning._tail_padding_min_tokens(2048, gpu_tps, tuned_tps) == expected


def test_profile_refinement_rebalances_mlp_without_cpu_share(monkeypatch):
    """cpu_fraction 0 must keep the plain two-way ANE/GPU rebalance."""
    monkeypatch.setattr(
        ane_tuning, "_fraction_grid", lambda: [0.4, 0.45, 0.5, 0.53, 0.6]
    )
    candidate = ane_tuning._Candidate("predicted", True, 0.5, False, None)
    operations = 192
    result = {
        "_profile": {
            "mlp": {
                "operations": operations,
                "ane0_eval_ns": 19.0e6 * operations,
                "ane1_eval_ns": 19.0e6 * operations,
                "gpu_completion_ns": 10.0e6 * operations,
            }
        }
    }

    refined = ane_tuning._profile_refinement(candidate, result)

    assert refined.mlp_fraction == 0.35
    assert not refined.cpu_fraction


def test_min_viable_gdn_fraction_matches_bank_rule():
    """The floor is the smallest fraction whose aligned slice covers z."""
    from types import SimpleNamespace

    from omlx.patches import qwen35_ane_prefill as patch

    gdn = SimpleNamespace(
        in_proj_z=SimpleNamespace(weight=SimpleNamespace(shape=(512, 1))),
        in_proj_qkv=SimpleNamespace(weight=SimpleNamespace(shape=(1536, 1))),
    )
    floor = ane_tuning._min_viable_gdn_fraction(patch, gdn, 128)
    assert floor == 0.25
    total = 2048
    assert (int(total * floor) // 128) * 128 >= 512
    assert (int(total * 0.15) // 128) * 128 < 512

    # z larger than the whole projection can never engage
    impossible = SimpleNamespace(
        in_proj_z=SimpleNamespace(weight=SimpleNamespace(shape=(2050, 1))),
        in_proj_qkv=SimpleNamespace(weight=SimpleNamespace(shape=(10, 1))),
    )
    assert ane_tuning._min_viable_gdn_fraction(patch, impossible, 128) is None


def test_profile_refinement_locks_gdn_to_the_z_floor(monkeypatch):
    """The refinement must use the sole recurrent-safe ANE width."""
    monkeypatch.setattr(
        ane_tuning, "_fraction_grid", lambda: [0.15, 0.25, 0.35, 0.45, 0.53]
    )
    candidate = ane_tuning._Candidate("predicted", True, 0.5, True, 0.45)
    operations = 144
    result = {
        "_profile": {
            "gdn": {
                "operations": operations,
                # ANE much slower than GPU -> the balancer wants a tiny fraction
                "ane0_eval_ns": 40.0e6 * operations,
                "ane1_eval_ns": 40.0e6 * operations,
                "gpu_completion_ns": 6.0e6 * operations,
            }
        }
    }

    unclamped = ane_tuning._profile_refinement(candidate, result)
    assert unclamped.gdn_fraction < 0.4  # sanity: the pull downward is real

    clamped = ane_tuning._profile_refinement(candidate, result, gdn_floor=0.42)
    assert clamped.gdn_fraction == 0.42


def test_settings_for_candidate_disables_dflash():
    """Tuner staging must load the plain LM engine, never DFlash (#2914)."""
    from omlx.model_settings import ModelSettings

    base = ModelSettings(dflash_enabled=True)
    request = ane_tuning.ANETuningRequest(model_id="m")
    candidate = ane_tuning._Candidate("GPU only", False)

    settings = ane_tuning._settings_for_candidate(base, request, candidate)

    assert settings.dflash_enabled is False
    assert base.dflash_enabled is True


def test_settings_for_candidate_disables_specprefill():
    """Tuner measurement must prefill the full prompt, never sparse.

    SpecPrefill compresses the measurement prompt below the compiled ANE
    tile width, so the ANE never executes and the idle guard aborts the run.
    """
    from omlx.model_settings import ModelSettings

    base = ModelSettings(
        specprefill_enabled=True, specprefill_draft_model="draft-model"
    )
    request = ane_tuning.ANETuningRequest(model_id="m")
    candidate = ane_tuning._Candidate("GPU only", False)

    settings = ane_tuning._settings_for_candidate(base, request, candidate)

    assert settings.specprefill_enabled is False
    assert base.specprefill_enabled is True


def test_unavailable_bank_compiler_yields_gpu_only_verdict(monkeypatch):
    """#3044: a machine without the private ANE runtime/bank compiler must get
    a completed GPU-only verdict up front — not a failed run after the
    bank-split ladder, and with no model loads or unloads along the way."""
    import asyncio
    from unittest.mock import MagicMock

    from omlx.custom_kernels.quant_matmul import ane as fast

    monkeypatch.setattr(fast, "ane_available", lambda: False)
    monkeypatch.setattr(fast, "ane_bank_compiler_available", lambda: False)

    run = ane_tuning.create_run(ane_tuning.ANETuningRequest(model_id="m"))
    pool = MagicMock()
    asyncio.run(ane_tuning.run_tuning(run, pool))

    assert run.status == "completed"
    assert run.phase == "completed"
    assert run.error_message == ""
    assert run.recommendation is not None
    assert run.recommendation["enabled"] is False
    assert run.recommendation["gdn_enabled"] is False
    assert all(result["state"] == "skipped" for result in run.results)
    assert "ANE prefill is not usable here" in run.message
    # The verdict must not have touched the engine pool at all: the model
    # that was serving before the tuner ran stays exactly as it was.
    assert pool.mock_calls == []


def test_bank_compiler_available_matches_serving_probe(monkeypatch):
    """The tuner guard and ane_compile_linear_bank's own gate must
    agree: a False probe is exactly the condition under which the compile
    call raises."""
    monkeypatch.setattr(fast, "ane_available", lambda: False)
    monkeypatch.setattr(
        fast, "ane_bank_compiler_available", _REAL_BANK_COMPILER_AVAILABLE
    )
    assert fast.ane_bank_compiler_available() is False
    with pytest.raises(RuntimeError, match="procedure-bank compiler"):
        fast.ane_compile_linear_bank([], 2048, 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("worker_fails", [False, True])
async def test_calibration_cancellation_drains_worker(monkeypatch, worker_fails):
    import asyncio
    import threading
    from concurrent.futures import ThreadPoolExecutor

    entered = asyncio.Event()
    finish = threading.Event()
    drained = threading.Event()
    loop = asyncio.get_running_loop()
    run = ane_tuning.create_run(ane_tuning.ANETuningRequest(model_id="qwen"))

    def calibrate(run, engine, settings):
        loop.call_soon_threadsafe(entered.set)
        try:
            assert finish.wait(5)
            if worker_fails:
                raise RuntimeError("native dispatch failed")
            ane_tuning._set_phase_running(run, 1, "Next candidate")
        finally:
            drained.set()

    monkeypatch.setattr(ane_tuning, "_calibrate_components_sync", calibrate)
    with ThreadPoolExecutor(max_workers=1) as executor:
        monkeypatch.setattr("omlx.engine_core.get_mlx_executor", lambda: executor)
        task = asyncio.create_task(
            ane_tuning._calibrate_components(run, object(), ModelSettings())
        )
        try:
            await asyncio.wait_for(entered.wait(), 5)
            task.cancel()
            await asyncio.sleep(0)
            assert run.phase == "cleaning_up"
            assert not task.done()
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
            finish.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 5)
            assert drained.is_set()
            assert run.results[1]["state"] == "pending"
        finally:
            finish.set()
            if not task.done():
                with pytest.raises(asyncio.CancelledError):
                    await task


@pytest.mark.asyncio
async def test_cancelled_tuning_stays_active_until_unload_finishes(monkeypatch):
    import asyncio

    unloading = asyncio.Event()
    finish = asyncio.Event()
    loaded = False

    async def get_engine(*args, **kwargs):
        nonlocal loaded
        loaded = True
        return object()

    async def calibrate(*args):
        raise asyncio.CancelledError

    async def measure(run, pool, settings, candidate):
        return {**ane_tuning._empty_result(candidate), "processing_tps": 100.0}

    async def unload(model_id):
        unloading.set()
        await finish.wait()

    monkeypatch.setattr(ane_tuning, "_calibrate_components", calibrate)
    monkeypatch.setattr(ane_tuning, "_measure_candidate", measure)
    pool = SimpleNamespace(
        _settings_manager=SimpleNamespace(get_settings=lambda _: ModelSettings()),
        get_engine=get_engine,
        get_loaded_model_ids=lambda: ["qwen"] if loaded else [],
        _unload_engine=unload,
    )
    run = ane_tuning.create_run(ane_tuning.ANETuningRequest(model_id="qwen"))
    run.task = asyncio.create_task(ane_tuning.run_tuning(run, pool))
    try:
        await asyncio.wait_for(unloading.wait(), 5)
        assert ane_tuning.get_active_run() is run
        assert run.phase == "cleaning_up"
    finally:
        finish.set()
        await asyncio.wait_for(run.task, 5)
    assert run.status == "cancelled"
    assert ane_tuning.get_active_run() is None


def test_causal_pipeline_candidate_settings_and_profile_refinement():
    base = ModelSettings(a8_prefill_enabled=True)
    request = ane_tuning.ANETuningRequest(
        model_id="qwen27b", sequence_length=2048, allow_causal_pipeline=True
    )
    candidate = ane_tuning._Candidate(
        label="Predicted optimum",
        enabled=True,
        mlp_fraction=0.85,
        gdn_enabled=True,
        gdn_fraction=0.50,
        causal_pipeline=True,
        attn_mlp_fraction=1.0,
        attn_q_gate=True,
    )

    tuned = ane_tuning._settings_for_candidate(base, request, candidate)
    assert tuned.qwen35_ane_prefill_enabled is True
    assert tuned.a8_prefill_enabled is False
    assert tuned.qwen35_ane_prefill_causal_pipeline is True
    assert tuned.qwen35_ane_prefill_fraction == 0.85
    assert tuned.qwen35_ane_prefill_attn_mlp_fraction == 1.0
    assert tuned.qwen35_ane_prefill_attn_q_gate is True
    assert tuned.qwen35_ane_prefill_cpu_enabled is False

    # Profile refinement must preserve causal-pipeline high MLP share.
    refined = ane_tuning._profile_refinement(candidate, {"_profile": {}})
    assert refined == candidate


@pytest.mark.asyncio
async def test_run_tuning_emits_causal_pipeline_recommendation(monkeypatch):
    async def calibrate(run, engine, base_settings):
        return ane_tuning._CalibrationChoice(
            mlp_fraction=0.85,
            cpu_fraction=0.0,
            cpu_down_fraction=0.0,
            gdn_enabled=True,
            gdn_fraction=0.50,
            cpu_enabled=False,
            cpu_threads=8,
            cpu_shared_resource=True,
            fused_down=False,
            causal_pipeline=True,
            attn_mlp_fraction=1.0,
            attn_q_gate=True,
            alternate_mlp_fraction=0.85,
            alternate_causal_pipeline=True,
            alternate_attn_mlp_fraction=1.0,
            alternate_attn_q_gate=False,
            alternate_fused_down=False,
            alternate_gdn_fraction=0.50,
            alternate_reason="causal pipeline split",
        )

    async def measure(run, pool, settings, candidate):
        if not candidate.enabled:
            tps = 1000.0
        elif candidate.causal_pipeline and candidate.attn_q_gate:
            tps = 1750.0
        else:
            tps = 1650.0
        return {
            **ane_tuning._empty_result(candidate),
            "processing_tps": tps,
            "_profile": {
                "mlp": {"operations": 64},
                "gdn": {"operations": 48},
            },
        }

    async def get_engine(*args, **kwargs):
        return object()

    async def unload(*args, **kwargs):
        return None

    monkeypatch.setattr(ane_tuning, "_calibrate_components", calibrate)
    monkeypatch.setattr(ane_tuning, "_measure_candidate", measure)
    pool = SimpleNamespace(
        _settings_manager=SimpleNamespace(get_settings=lambda _: ModelSettings()),
        get_engine=get_engine,
        get_loaded_model_ids=lambda: [],
        _unload_engine=unload,
    )
    run = ane_tuning.create_run(ane_tuning.ANETuningRequest(model_id="qwen27b"))
    await ane_tuning.run_tuning(run, pool)

    assert run.status == "completed"
    assert run.recommendation is not None
    assert run.recommendation["causal_pipeline"] is True
    assert run.recommendation["mlp_fraction"] == 0.85
    assert run.recommendation["attn_mlp_fraction"] == 1.0
    assert run.recommendation["attn_q_gate"] is True
    assert run.recommendation["processing_tps"] == 1750.0


def test_causal_chunk_width_guard_blocks_narrow_block_aware_cache():
    narrow_engine = SimpleNamespace(
        scheduler=SimpleNamespace(
            block_aware_cache=object(),
            config=SimpleNamespace(paged_cache_block_size=2048),
        )
    )
    wide_engine = SimpleNamespace(
        scheduler=SimpleNamespace(
            block_aware_cache=object(),
            config=SimpleNamespace(paged_cache_block_size=4096),
        )
    )
    plain_engine = SimpleNamespace(
        scheduler=SimpleNamespace(
            block_aware_cache=None,
            config=SimpleNamespace(paged_cache_block_size=1024),
        )
    )
    assert ane_tuning._causal_chunk_width_supported(narrow_engine, 2048) is False
    assert ane_tuning._causal_chunk_width_supported(wide_engine, 2048) is True
    assert ane_tuning._causal_chunk_width_supported(plain_engine, 2048) is True


def test_causal_chunk_width_allows_arrays_cache_model_that_aligns_on_reload():
    class ArraysCache:
        pass

    class FakeModel:
        def make_cache(self):
            return [ArraysCache()]

    baseline_engine = SimpleNamespace(
        _engine=SimpleNamespace(
            engine=SimpleNamespace(
                scheduler=SimpleNamespace(
                    block_aware_cache=object(),
                    config=SimpleNamespace(
                        paged_cache_block_size=2048,
                        prefill_step_size=2048,
                    ),
                    model=FakeModel(),
                )
            )
        )
    )
    assert ane_tuning._causal_chunk_width_supported(baseline_engine, 2048) is True


def test_scheduler_detects_causal_ane_prefill_floor_for_llm_and_vlm():
    from omlx.scheduler import Scheduler

    pipeline = SimpleNamespace(active=True, sequence_length=2048)
    direct = SimpleNamespace(_omlx_ane_causal_pipeline_config=pipeline)
    vlm_adapter = SimpleNamespace(_vlm_model=direct)
    plain = SimpleNamespace()

    sched = Scheduler.__new__(Scheduler)
    sched.model = direct
    assert sched._detect_qwen35_prefill_floor() == 4096

    sched.model = vlm_adapter
    assert sched._detect_qwen35_prefill_floor() == 4096

    pipeline.active = False
    assert sched._detect_qwen35_ane_causal_prefill_floor() == 0

    sched.model = plain
    assert sched._detect_qwen35_ane_causal_prefill_floor() == 0


def test_cleanup_old_runs_evicts_stale_finished_and_keeps_active_and_recent():
    import time

    now = time.time()
    stale_done = ane_tuning.ANETuningRun(
        tuning_id="stale-done",
        request=ane_tuning.ANETuningRequest(model_id="qwen"),
        status="completed",
        created_at=now - 7200.0,
    )
    stale_err = ane_tuning.ANETuningRun(
        tuning_id="stale-err",
        request=ane_tuning.ANETuningRequest(model_id="qwen"),
        status="error",
        created_at=now - 5000.0,
    )
    stale_running = ane_tuning.ANETuningRun(
        tuning_id="stale-running",
        request=ane_tuning.ANETuningRequest(model_id="qwen"),
        status="running",
        created_at=now - 7200.0,
    )
    recent_done = ane_tuning.ANETuningRun(
        tuning_id="recent-done",
        request=ane_tuning.ANETuningRequest(model_id="qwen"),
        status="cancelled",
        created_at=now - 60.0,
    )
    ane_tuning._runs.clear()
    try:
        for r in (stale_done, stale_err, stale_running, recent_done):
            ane_tuning._runs[r.tuning_id] = r

        ane_tuning.cleanup_old_runs(max_age_seconds=3600.0)

        assert set(ane_tuning._runs) == {"stale-running", "recent-done"}
        assert ane_tuning.get_active_run() is stale_running
    finally:
        ane_tuning._runs.clear()


def test_timed_attr_swap_restores_attrs_on_success_and_error(monkeypatch):
    import mlx.core as mx

    clock = [1.0]
    monkeypatch.setattr(ane_tuning.time, "perf_counter", lambda: clock[0])

    target = SimpleNamespace(existing="orig")
    observed: list[tuple[str, object]] = []

    def ok_fn():
        observed.append((target.existing, target.temporary))
        clock[0] += 0.0025
        return mx.zeros((1,))

    repeated_ms = ane_tuning._timed_attr_swap(
        target,
        {"existing": "swapped", "temporary": 123},
        ok_fn,
        repeats=2,
    )
    assert repeated_ms == pytest.approx(2.5)
    assert observed == [("swapped", 123)] * 3
    assert target.existing == "orig"
    assert not hasattr(target, "temporary")

    single_ms = ane_tuning._timed_attr_swap(
        target,
        {"existing": "once", "temporary": 456},
        ok_fn,
        error_msg="single failed",
    )
    assert single_ms == pytest.approx(2.5)
    assert target.existing == "orig"
    assert not hasattr(target, "temporary")

    with pytest.raises(RuntimeError, match="boom"):
        ane_tuning._timed_attr_swap(
            target,
            {"existing": "err", "temporary": 789},
            lambda: (_ for _ in ()).throw(RuntimeError("boom")),
            repeats=1,
        )
    assert target.existing == "orig"
    assert not hasattr(target, "temporary")

    with pytest.raises(RuntimeError, match="custom dispatch failed"):
        ane_tuning._timed_attr_swap(
            target,
            {"existing": "none", "temporary": 999},
            lambda: None,
            error_msg="custom dispatch failed",
        )
    assert target.existing == "orig"
    assert not hasattr(target, "temporary")


@pytest.mark.parametrize(
    ("kind", "backend_name", "cfg_attr", "state_attr", "failed_attr"),
    [
        (
            "mlp",
            "_backend",
            "_omlx_ane_prefill_config",
            "_omlx_ane_prefill_state",
            "_omlx_ane_prefill_failed",
        ),
        (
            "fused_mlp",
            "_backend",
            "_omlx_ane_prefill_config",
            "_omlx_ane_fused_down_state",
            "_omlx_ane_prefill_failed",
        ),
        (
            "gdn",
            "_gdn_backend",
            "_omlx_ane_gdn_config",
            "_omlx_ane_gdn_state",
            "_omlx_ane_gdn_failed",
        ),
    ],
)
def test_time_module_state_swaps_and_restores_expected_attrs(
    monkeypatch, kind, backend_name, cfg_attr, state_attr, failed_attr
):
    import mlx.core as mx

    clock = [0.0]
    monkeypatch.setattr(ane_tuning.time, "perf_counter", lambda: clock[0])

    seen: list[tuple[object, object, object]] = []
    module = SimpleNamespace(**{failed_attr: True})
    cfg = object()
    state = object()

    def backend(mod, x):
        seen.append(
            (
                getattr(mod, cfg_attr),
                getattr(mod, state_attr),
                getattr(mod, failed_attr),
            )
        )
        clock[0] += 0.001
        return mx.zeros((1,))

    patch = SimpleNamespace(**{backend_name: backend})
    ms = ane_tuning._time_module_state(kind, patch, module, mx.zeros((1,)), cfg, state)
    assert ms == pytest.approx(1.0)
    assert seen == [(cfg, state, False)]
    assert getattr(module, failed_attr) is True
    assert not hasattr(module, cfg_attr)
    assert not hasattr(module, state_attr)


def test_probe_gdn_and_shared_cpu_checks_qkv_dtype_and_flags():
    import mlx.core as mx

    gdn_fp16 = SimpleNamespace(
        in_proj_qkv=SimpleNamespace(scales=SimpleNamespace(dtype=mx.float16))
    )
    gdn_bf16 = SimpleNamespace(
        in_proj_qkv=SimpleNamespace(scales=SimpleNamespace(dtype=mx.bfloat16))
    )
    seen_dual: list[bool] = []
    patch = SimpleNamespace(
        _cpu_gdn_kernel_symbol=lambda *, dual: (
            seen_dual.append(dual) or f"sym_{int(dual)}"
        )
    )
    fast_ok = SimpleNamespace(
        has_symbol=lambda sym: sym in {"sym_0", "sym_1"},
        cpu_shared_resource_available=lambda: True,
    )
    run = ane_tuning.create_run(ane_tuning.ANETuningRequest(model_id="qwen"))
    settings = ModelSettings(qwen35_ane_prefill_cpu_shared_resource=True)

    gdn_ok, shared, fracs = ane_tuning._probe_gdn_and_shared_cpu(
        run, settings, gdn_fp16, fast_ok, patch, dual_ane=False, mlp_cpu=False
    )
    assert gdn_ok is True
    assert shared is True
    assert fracs == ane_tuning._cpu_gdn_fraction_grid()
    assert seen_dual == [False]

    gdn_ok, shared, fracs = ane_tuning._probe_gdn_and_shared_cpu(
        run, settings, gdn_bf16, fast_ok, patch, dual_ane=True, mlp_cpu=False
    )
    assert gdn_ok is False
    assert shared is False
    assert fracs == [0.0]

    settings_no_shared = ModelSettings(qwen35_ane_prefill_cpu_shared_resource=False)
    gdn_ok, shared, fracs = ane_tuning._probe_gdn_and_shared_cpu(
        run, settings_no_shared, gdn_fp16, fast_ok, patch, dual_ane=True, mlp_cpu=True
    )
    assert gdn_ok is True
    assert shared is False
    assert fracs == ane_tuning._cpu_gdn_fraction_grid()


def _make_fake_linear(out_dim: int, in_packed: int, bits: int, group_size: int, dtype):
    return SimpleNamespace(
        weight=SimpleNamespace(shape=(out_dim, in_packed)),
        scales=SimpleNamespace(dtype=dtype),
        bits=bits,
        group_size=group_size,
    )


def _make_fake_calibration_env(
    monkeypatch,
    *,
    mlp_bits: int,
    mlp_group_size: int,
    mlp_dtype,
    gdn_dtype,
    dual_ane: bool,
    mlp_latency_fn,
    gdn_latency_fn,
):
    import mlx.core as mx

    from omlx.patches import qwen35_ane_prefill as real_patch

    clock = [0.0]
    monkeypatch.setattr(ane_tuning.time, "perf_counter", lambda: clock[0])

    mlp = SimpleNamespace(
        kind="mlp",
        gate_proj=_make_fake_linear(256, 8, mlp_bits, mlp_group_size, mlp_dtype),
        up_proj=_make_fake_linear(256, 8, mlp_bits, mlp_group_size, mlp_dtype),
        down_proj=_make_fake_linear(64, 32, mlp_bits, mlp_group_size, mlp_dtype),
    )
    gdn = SimpleNamespace(
        kind="gdn",
        in_proj_qkv=_make_fake_linear(256, 8, 4, 128, gdn_dtype),
        in_proj_z=_make_fake_linear(128, 8, 4, 128, gdn_dtype),
        in_proj_b=_make_fake_linear(64, 8, 4, 128, gdn_dtype),
        in_proj_a=_make_fake_linear(64, 8, 4, 128, gdn_dtype),
    )
    model = SimpleNamespace(modules=lambda: [mlp, gdn])
    engine = SimpleNamespace(_model=model)

    def _ane_prefill_config(
        seq_len,
        fraction,
        variant,
        dual,
        *,
        cpu_fraction=0.0,
        cpu_down_fraction=0.0,
        cpu_threads=8,
        cpu_shared_resource=False,
        ane_down_fraction=0.0,
        fused_down=False,
    ):
        return SimpleNamespace(
            sequence_length=seq_len,
            fraction=fraction,
            variant=variant,
            dual_ane=dual,
            cpu_fraction=cpu_fraction,
            cpu_down_fraction=cpu_down_fraction,
            cpu_threads=cpu_threads,
            cpu_shared_resource=cpu_shared_resource,
            ane_down_fraction=ane_down_fraction,
            fused_down=fused_down,
        )

    def _ane_gdn_config(
        seq_len,
        fraction,
        variant,
        dual,
        *,
        cpu_fraction=0.0,
        cpu_threads=8,
        cpu_shared_resource=False,
    ):
        return SimpleNamespace(
            sequence_length=seq_len,
            fraction=fraction,
            variant=variant,
            dual_ane=dual,
            cpu_fraction=cpu_fraction,
            cpu_threads=cpu_threads,
            cpu_shared_resource=cpu_shared_resource,
        )

    from dataclasses import dataclass

    @dataclass(frozen=True)
    class _FakeState:
        model: object = None
        model1: object = None

    def _backend(mod, x):
        clock[0] += mlp_latency_fn(mod._omlx_ane_prefill_config) / 1000.0
        return mx.zeros((1,))

    def _gdn_backend(mod, x):
        clock[0] += gdn_latency_fn(mod._omlx_ane_gdn_config) / 1000.0
        return mx.zeros((1,))

    monkeypatch.setattr(fast, "ane_swiglu_down_available", lambda: True)
    monkeypatch.setattr(fast, "has_symbol", lambda sym: True)
    monkeypatch.setattr(fast, "cpu_shared_resource_available", lambda: True)
    monkeypatch.setattr(
        fast,
        "ane_compile_swiglu_down_bank",
        lambda g, u, d, seq, idx: [f"m{idx}_{i}" for i in range(len(g))],
    )

    monkeypatch.setattr(
        real_patch, "_eligible_pair", lambda m: getattr(m, "kind", "") == "mlp"
    )
    monkeypatch.setattr(
        real_patch, "_eligible_gdn", lambda m: getattr(m, "kind", "") == "gdn"
    )
    monkeypatch.setattr(
        real_patch,
        "_gdn_linears",
        lambda m: (m.in_proj_qkv, m.in_proj_z, m.in_proj_b, m.in_proj_a),
    )
    monkeypatch.setattr(real_patch, "_AnePrefillConfig", _ane_prefill_config)
    monkeypatch.setattr(real_patch, "_AneGDNConfig", _ane_gdn_config)
    monkeypatch.setattr(
        real_patch,
        "_prepare_pair_for_bank",
        lambda m, cfg: (
            _FakeState(),
            mx.zeros((1,)),
            mx.zeros((1,)) if dual_ane else None,
        ),
    )
    monkeypatch.setattr(
        real_patch,
        "_prepare_fused_down_for_bank",
        lambda m, cfg: (_FakeState(), tuple(mx.zeros((1,)) for _ in range(6))),
    )
    monkeypatch.setattr(
        real_patch,
        "_prepare_gdn_for_bank",
        lambda m, cfg: (
            _FakeState(),
            mx.zeros((1,)),
            mx.zeros((1,)) if dual_ane else None,
        ),
    )
    monkeypatch.setattr(
        real_patch,
        "_compile_dual_banks",
        lambda d0, d1, seq: (
            [f"d0_{i}" for i in range(len(d0))],
            [f"d1_{i}" for i in range(len(d1))],
            None,
        ),
    )
    monkeypatch.setattr(
        real_patch,
        "_compile_single_banks",
        lambda d0, seq: ([f"s0_{i}" for i in range(len(d0))], None),
    )
    monkeypatch.setattr(
        real_patch,
        "_prepare_pair_runtime_state",
        lambda m, cfg, m0, m1: _FakeState(m0, m1),
    )
    monkeypatch.setattr(
        real_patch,
        "_prepare_gdn_runtime_state",
        lambda m, cfg, m0, m1: _FakeState(m0, m1),
    )
    monkeypatch.setattr(real_patch, "_backend", _backend)
    monkeypatch.setattr(real_patch, "_gdn_backend", _gdn_backend)
    return engine


@pytest.mark.parametrize("allow_ane_gdn", [True, False])
def test_calibrate_components_sync_standard_path_and_gdn_capability(
    monkeypatch, allow_ane_gdn
):
    import mlx.core as mx

    monkeypatch.setattr(ane_tuning, "_COARSE_SAMPLES", 1)
    monkeypatch.setattr(ane_tuning, "_cpu_gdn_fraction_grid", lambda: [0.0, 0.15])
    monkeypatch.setattr(ane_tuning, "_min_viable_gdn_fraction", lambda p, g, a: 0.40)

    def mlp_ms(cfg):
        base = 5.0 if cfg.fraction == 0.45 else 9.0
        return base + (0.0 if cfg.cpu_down_fraction == 0.0 else 2.0)

    def gdn_ms(cfg):
        return 3.0 if cfg.cpu_fraction == 0.15 else 7.0

    # Gate scales are bfloat16 while GDN qkv scales are float16: GDN CPU
    # probing must still succeed because it checks qkv.scales.dtype.
    engine = _make_fake_calibration_env(
        monkeypatch,
        mlp_bits=8,
        mlp_group_size=64,
        mlp_dtype=mx.bfloat16,
        gdn_dtype=mx.float16,
        dual_ane=False,
        mlp_latency_fn=mlp_ms,
        gdn_latency_fn=gdn_ms,
    )
    run = ane_tuning.create_run(
        ane_tuning.ANETuningRequest(
            model_id="qwen",
            allow_ane_gdn=allow_ane_gdn,
            allow_causal_pipeline=False,
        )
    )
    run.fractions = [0.35, 0.45]
    settings = ModelSettings(qwen35_ane_prefill_dual_ane=False)

    choice = ane_tuning._calibrate_components_sync(run, engine, settings)

    assert choice.fused_down is False
    assert choice.mlp_fraction == 0.45
    assert choice.cpu_fraction == 0.0
    assert choice.cpu_down_fraction == 0.0
    assert run.results[ane_tuning._GATE_SLOT]["state"] == "completed"
    assert run.results[ane_tuning._DOWN_SLOT]["state"] == "completed"
    gdn_slot = run.results[ane_tuning._GDN_SLOT]
    assert gdn_slot["state"] == "completed"
    assert gdn_slot["fused_down"] is False
    if allow_ane_gdn:
        assert choice.gdn_enabled is True
        assert choice.gdn_fraction == 0.40
        assert choice.cpu_gdn_fraction == 0.15
        assert choice.cpu_enabled is True
        assert choice.cpu_shared_resource is True
        assert gdn_slot["gdn_enabled"] is True
        assert gdn_slot["gdn_fraction"] == 0.40
        assert gdn_slot["cpu_gdn_fraction"] == 0.15
    else:
        assert choice.gdn_enabled is False
        assert choice.gdn_fraction is None
        assert choice.cpu_gdn_fraction == 0.0
        assert choice.cpu_enabled is False
        assert gdn_slot["gdn_enabled"] is False
        assert gdn_slot["detail"] == "Disabled by tuner override"


@pytest.mark.parametrize("allow_ane_gdn", [True, False])
def test_calibrate_components_sync_fused_path_and_gdn_completion(
    monkeypatch, allow_ane_gdn
):
    import mlx.core as mx

    monkeypatch.setattr(ane_tuning, "_COARSE_SAMPLES", 1)
    monkeypatch.setattr(ane_tuning, "_FINALIST_SAMPLES", 2)
    monkeypatch.setattr(ane_tuning, "_fused_fraction_grid", lambda: [0.16, 0.22])
    monkeypatch.setattr(ane_tuning, "_fused_cpu_fraction_grid", lambda: [0.0, 0.14])
    monkeypatch.setattr(ane_tuning, "_cpu_thread_grid", lambda: [8, 12])
    monkeypatch.setattr(ane_tuning, "_cpu_gdn_fraction_grid", lambda: [0.0, 0.10])
    monkeypatch.setattr(ane_tuning, "_min_viable_gdn_fraction", lambda p, g, a: 0.45)

    def mlp_ms(cfg):
        if cfg.fraction == 0.22 and cfg.cpu_fraction == 0.14:
            return 4.0 if cfg.cpu_threads == 12 else 5.5
        return 8.0

    def gdn_ms(cfg):
        return 2.5 if cfg.cpu_fraction == 0.10 else 4.0

    engine = _make_fake_calibration_env(
        monkeypatch,
        mlp_bits=4,
        mlp_group_size=128,
        mlp_dtype=mx.float16,
        gdn_dtype=mx.float16,
        dual_ane=True,
        mlp_latency_fn=mlp_ms,
        gdn_latency_fn=gdn_ms,
    )
    run = ane_tuning.create_run(
        ane_tuning.ANETuningRequest(
            model_id="qwen",
            allow_ane_gdn=allow_ane_gdn,
            allow_causal_pipeline=False,
        )
    )
    settings = ModelSettings(qwen35_ane_prefill_dual_ane=True)

    choice = ane_tuning._calibrate_components_sync(run, engine, settings)

    assert choice.fused_down is True
    assert choice.mlp_fraction == 0.22
    assert choice.cpu_fraction == 0.14
    assert choice.cpu_down_fraction == 0.0
    assert choice.cpu_threads == 12
    assert choice.cpu_enabled is True
    assert choice.cpu_shared_resource is True
    assert choice.alternate_reason == "CPU worker count"
    assert choice.alternate_cpu_threads == 8
    gdn_slot = run.results[ane_tuning._GDN_SLOT]
    assert gdn_slot["state"] == "completed"
    assert gdn_slot["fused_down"] is True
    if allow_ane_gdn:
        assert choice.gdn_enabled is True
        assert choice.gdn_fraction == 0.45
        assert choice.cpu_gdn_fraction == 0.10
        assert gdn_slot["gdn_enabled"] is True
        assert gdn_slot["gdn_fraction"] == 0.45
        assert gdn_slot["cpu_gdn_fraction"] == 0.10
    else:
        assert choice.gdn_enabled is False
        assert choice.gdn_fraction is None
        assert choice.cpu_gdn_fraction == 0.0
        assert gdn_slot["gdn_enabled"] is False
        assert gdn_slot["detail"] == "Disabled by tuner override"
