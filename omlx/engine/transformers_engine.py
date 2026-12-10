# SPDX-License-Identifier: Apache-2.0
"""Serve embedding and reranker checkpoints with Hugging Face Transformers on
PyTorch MPS instead of MLX."""

from __future__ import annotations

import importlib
import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

TRANSFORMERS_ENGINE = "transformers"
TRANSFORMERS_ENGINE_TYPES = ("batched", "vlm", "embedding", "reranker")
_SAFETENSORS_FLOAT_DTYPES = {"BF16": "bfloat16", "F16": "float16", "F32": "float32"}

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "TorchEmbeddingModel": ("._transformers_models", "TorchEmbeddingModel"),
    "TorchRerankerModel": ("._transformers_models", "TorchRerankerModel"),
    "_OnMPS": ("._transformers_models", "_OnMPS"),
    "_checkpoint_dtype": ("._transformers_models", "_checkpoint_dtype"),
    "_dense_modules": ("._transformers_models", "_dense_modules"),
    "_load_on_mps": ("._transformers_models", "_load_on_mps"),
    "_pool": ("._transformers_models", "_pool"),
    "record_mps_memory": ("._transformers_models", "record_mps_memory"),
}


def _get_torch() -> Any:
    if "torch" in globals():
        return globals()["torch"]
    try:
        mod = importlib.import_module("torch")
    except ImportError:
        mod = None
    globals()["torch"] = mod
    return mod


def __getattr__(name: str) -> Any:
    if name == "torch":
        return _get_torch()
    target = _LAZY_EXPORTS.get(name)
    if target is not None:
        mod_name, attr_name = target
        val = getattr(importlib.import_module(mod_name, __package__), attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def pytorch_version() -> str | None:
    """The PyTorch version this process runs the engine with, else None."""
    torch_mod = _get_torch()
    if torch_mod is None or torch_mod.__version__.endswith("+omlx-stub"):
        return None
    return torch_mod.__version__


def transformers_engine_problem(
    engine_type: str,
    enabled: bool,
    model_path: str,
    *,
    parsed_config: dict | None = None,
) -> str:
    """Why the Transformers engine cannot serve the model of ``engine_type`` at
    ``model_path``.

    Empty when it can.
    """
    if engine_type not in TRANSFORMERS_ENGINE_TYPES:
        return (
            "The Transformers engine serves language, embedding and reranker "
            "models only"
        )
    path = Path(model_path)
    if not any(path.glob("*.safetensors")) and not any(path.glob("pytorch_model*.bin")):
        return "The Transformers engine needs safetensors or PyTorch weight files"
    config = (
        parsed_config
        if parsed_config is not None
        else json.loads((path / "config.json").read_text())
    )
    quantization = config.get("quantization_config") or config.get("quantization")
    if quantization and "quant_method" not in quantization:
        return (
            "The Transformers engine loads Hugging Face weights, and this "
            "checkpoint is quantized for MLX"
        )
    from ..cache.transformers_cache import _REFUSED_MODEL_TYPES

    for model_type in _config_model_types(config) & _REFUSED_MODEL_TYPES.keys():
        return f"{model_type}: {_REFUSED_MODEL_TYPES[model_type]}"
    if not enabled:
        return "The Transformers engine is turned off in Settings > Integrations"
    if pytorch_version() is None:
        return (
            "The Transformers engine needs the PyTorch runtime. Download it in "
            "Settings > Integrations, then restart the server"
        )
    return ""


def transformers_engine_note(
    model_path: str, *, parsed_config: dict | None = None
) -> str:
    """A caveat to show next to the Transformers engine for the model at
    ``model_path``; empty when there is none."""
    config = (
        parsed_config
        if parsed_config is not None
        else json.loads((Path(model_path) / "config.json").read_text())
    )
    if "minimax" in _config_model_types(config):
        return (
            "Transformers serves this model, but continuing a cached prompt runs "
            "token by token and can be slow."
        )
    return ""


def _config_model_types(config: dict) -> set[str]:
    return {
        config.get("model_type"),
        (config.get("text_config") or {}).get("model_type"),
    }
