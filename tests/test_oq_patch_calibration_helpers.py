# SPDX-License-Identifier: Apache-2.0
"""Unit tests for shared patch calibration helpers in omlx.oq."""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from omlx import oq
from omlx.patches.deepseek_v41 import calibration as v41_calibration
from omlx.patches.deepseek_v41 import loading as v41_loading
from omlx.patches.deepseek_v41 import oq as v41_oq
from omlx.patches.ernie5_5 import oq as ernie_oq
from omlx.patches.mistral_large5 import oq as mistral_oq


def _make_entry(counts: list[int]) -> oq.OQImatrixEntry:
    arr = np.asarray(counts, dtype=np.int64)
    return oq.OQImatrixEntry(
        in_sum2=np.ones((len(counts), 4), dtype=np.float64),
        counts=arr,
    )


def test_make_imatrix_progress_cb_interpolates_and_supports_extra_meta():
    events = []

    def cb(phase, pct, detail, meta):
        events.append((phase, pct, detail, meta))

    progress = oq._make_imatrix_progress_cb(cb, 10.0, 20.0, "Model layer")
    progress(1, 4)
    progress(4, 4)
    assert events == [
        ("imatrix", 12.5, "Model layer 1/4", {}),
        ("imatrix", 20.0, "Model layer 4/4", {}),
    ]

    meta_events = []

    def meta_cb(phase, pct, detail, meta):
        meta_events.append((phase, pct, detail, meta))

    v41_progress = oq._make_imatrix_progress_cb(
        meta_cb,
        13.0,
        18.0,
        "V4.1 calibration",
        extra_meta=lambda done, _total, entries: {
            "entry_count": len(entries),
            "processed_samples": done,
        },
    )
    v41_progress(2, 4, {"a": 1, "b": 2})
    assert meta_events == [
        (
            "imatrix",
            15.5,
            "V4.1 calibration 2/4",
            {"entry_count": 2, "processed_samples": 2},
        )
    ]

    called = False

    def should_not_run(*_args):
        nonlocal called
        called = True
        return {}

    noop = oq._make_imatrix_progress_cb(
        None, 0.0, 1.0, "Noop", extra_meta=should_not_run
    )
    noop(1, 2, {})
    assert not called


def test_build_checkpoint_imatrix_metadata_matches_expected_schema():
    entries = {"layer.0.experts": _make_entry([100, 120, 140, 160])}
    base = oq._build_checkpoint_imatrix_metadata(
        entries,
        forward="layerwise_cached_forward",
        processed_samples=16,
    )
    assert set(base) == {
        "forward",
        "processed_samples",
        "coverage",
        "requires_expert_counts",
        "uncalibrated_policy",
    }
    assert base["forward"] == "layerwise_cached_forward"
    assert base["processed_samples"] == 16
    assert base["requires_expert_counts"] is True
    assert base["uncalibrated_policy"] == "preserve_source_precision"
    assert base["coverage"] == oq._imatrix_expert_coverage_stats(entries)

    with_suff = oq._build_checkpoint_imatrix_metadata(
        entries,
        forward="full_model_with_request_local_cache_and_engram",
        processed_samples=32,
        coverage=base["coverage"],
        include_sufficiency=True,
    )
    expected_suff = oq._imatrix_expert_coverage_sufficient(
        base["coverage"], require_expert_counts=True
    )
    assert with_suff["coverage_sufficient"] is expected_suff
    assert with_suff["collection_sufficient"] is expected_suff
    assert with_suff["coverage"] is base["coverage"]


def test_measure_layerwise_sensitivity_float32_error_skip_and_tuple_extractor():
    perturbed_layers: set[int] = set()
    seen_inputs: dict[int, list[list[float]]] = {}

    def forward_layer(index, states):
        seen_inputs.setdefault(index, []).append(states[0][0].tolist())
        delta = 1.0 if index in perturbed_layers else 0.0
        return [(s[0] + (index + 1) + delta, f"aux-{index}") for s in states]

    def perturb_layer(index, _layer):
        if index == 0:
            return False
        perturbed_layers.add(index)
        return True

    initial = [(mx.array([1.0, 2.0], dtype=mx.bfloat16), None)]
    scores = oq._measure_layerwise_sensitivity(
        [(0, "dense"), (1, "moe")],
        initial,
        forward_layer,
        perturb_layer,
        extract_tensor=lambda state: state[0],
    )
    # Layer 0 skipped, layer 1 perturbed with delta = 1.0 on reference [4.0, 5.0]
    assert list(scores.keys()) == [1]
    ref = mx.array([4.0, 5.0], dtype=mx.float32)
    expected = (2.0 * 1.0) / mx.sum(mx.square(ref)).item()
    assert scores[1] == pytest.approx(expected, rel=1e-6)
    # Layer 0 ran once (not perturbed); layer 1 ran twice on the same unperturbed input
    assert len(seen_inputs[0]) == 1
    assert len(seen_inputs[1]) == 2
    assert seen_inputs[1][0] == seen_inputs[1][1]


def test_iter_layerwise_expert_grams_installs_begins_restores_and_clears(monkeypatch):
    events: list[str] = []

    class FakeCollector:
        def __init__(self, skip=frozenset()):
            self.skip = skip
            self.switch_rows = {"k": [1]}
            events.append(f"init:{sorted(skip)}")

        def install(self, module, name_prefix=""):
            events.append(f"install:{module}:{name_prefix}")

        def begin_forward(self):
            events.append("begin_forward")

        def restore(self, module):
            events.append(f"restore:{module}")

    monkeypatch.setattr(oq, "_OQGramCollector", FakeCollector)
    monkeypatch.setattr(oq.mx, "clear_cache", lambda: events.append("clear_cache"))

    def forward_layer(index, states, before_row=None):
        for _ in states:
            if before_row is not None:
                before_row()
            events.append(f"fwd:{index}")
        return states

    def select(index, layer):
        return (
            f"mod-{layer}",
            f"prefix.{index}.",
            {f"prefix.{index}.w": layer},
            frozenset({f"prefix.{index}.skip"}),
        )

    yielded = []
    for index, modules, collector in oq._iter_layerwise_expert_grams(
        [(0, "L0"), (1, "L1")],
        states=["row0", "row1"],
        target_layers={1},
        forward_layer=forward_layer,
        select_layer_targets=select,
    ):
        yielded.append((index, modules, len(collector.switch_rows)))

    assert yielded == [(1, {"prefix.1.w": "L1"}, 1)]
    assert events == [
        "fwd:0",
        "fwd:0",
        "init:['prefix.1.skip']",
        "install:mod-L1:prefix.1.",
        "begin_forward",
        "fwd:1",
        "begin_forward",
        "fwd:1",
        "restore:mod-L1",
        "clear_cache",
    ]


def test_run_affine_expert_refinement_skips_empty_and_delegates(monkeypatch):
    factory_called = False

    def factory(_names):
        nonlocal factory_called
        factory_called = True
        return iter(())

    skipped = oq._run_affine_expert_refinement(
        "out", {}, {}, set(), factory, progress=None
    )
    assert skipped == {"status": "skipped", "reason": "no affine routed experts"}
    assert not factory_called

    captured = {}

    def fake_refine(output, weight_map, quantization, names, grams, progress):
        captured["args"] = (
            output,
            weight_map,
            quantization,
            names,
            list(grams),
            progress,
        )
        return {"status": "done", "tensors": 1}

    monkeypatch.setattr(oq, "_refine_expert_grams", fake_refine)
    result = oq._run_affine_expert_refinement(
        "out",
        {"k": "v"},
        {"q": 1},
        {"a.b"},
        lambda matched: [(0, {"a.b": "m"}, "c")],
        progress="cb",
    )
    assert result == {"status": "done", "tensors": 1}
    assert captured["args"] == (
        "out",
        {"k": "v"},
        {"q": 1},
        {"a.b"},
        [(0, {"a.b": "m"}, "c")],
        "cb",
    )


def test_patch_refine_experts_empty_skip_guard_parity():
    expected = {"status": "skipped", "reason": "no affine routed experts"}
    assert ernie_oq.refine_experts("src", "out", {}, {}, progress=None) == expected
    assert (
        mistral_oq.refine_experts("src", {}, "out", {}, {}, progress=None) == expected
    )
    assert v41_oq.refine_experts("src", "out", {}, {}, progress=None) == expected


def test_deepseek_v41_checkpoint_imatrix_metadata_and_progress(monkeypatch):
    events = []
    progress_calls = []
    model = SimpleNamespace(close=lambda: events.append("close"))
    entries = {"language_model.layers.0.ffn.experts.w1": _make_entry([100, 120])}
    coverage = oq._imatrix_expert_coverage_stats(entries)

    monkeypatch.setattr(
        v41_loading,
        "load",
        lambda path, **kwargs: (model, SimpleNamespace(tokenizer="tok")),
    )

    def fake_collect(m, tok, *, progress, **kwargs):
        progress(1, 2, entries)
        return entries, {
            "model_type": "deepseek_v41",
            "processed_samples": 2,
            "expert_coverage": coverage,
            "forward": "full_model_with_request_local_cache_and_engram",
        }

    monkeypatch.setattr(v41_calibration, "collect_imatrix", fake_collect)
    monkeypatch.setattr(
        v41_calibration.mx, "synchronize", lambda: events.append("sync")
    )
    monkeypatch.setattr(
        v41_calibration.mx, "clear_cache", lambda: events.append("clear")
    )

    got_entries, got_meta = v41_calibration.collect_checkpoint_imatrix(
        "src",
        calib_dataset="ds",
        num_samples=2,
        seq_length=64,
        progress_callback=lambda *args: progress_calls.append(args),
        progress_start=13.0,
        progress_end=18.0,
    )
    assert got_entries is entries
    assert progress_calls == [
        (
            "imatrix",
            15.5,
            "V4.1 calibration 1/2",
            {"entry_count": 1, "processed_samples": 1},
        )
    ]
    assert got_meta["coverage"] == coverage
    assert got_meta["requires_expert_counts"] is True
    assert got_meta["uncalibrated_policy"] == "preserve_source_precision"
    assert got_meta["coverage_sufficient"] is True
    assert got_meta["collection_sufficient"] is True
    assert events == ["close", "sync", "clear"]
