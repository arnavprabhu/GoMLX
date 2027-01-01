# SPDX-License-Identifier: Apache-2.0
"""
Shared base class for MLX encoder models (embedding and reranker wrappers).

Consolidates common model state, mlx-embeddings loading, native safetensors
loading and weight validation, mx.compile warmup and runtime eager fallback,
idempotent Metal resource teardown, and model metadata assembly.
"""

from __future__ import annotations

import gc
import logging
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

import mlx.core as mx
from mlx.utils import tree_flatten

from ..patches.modernbert_attention import patch_modernbert_attention
from .mlx_embeddings_compat import (
    patch_qwen3_vl_position_ids_recompute,
    patch_qwen3_vl_processor_for_torch_free_image_loading,
)

logger = logging.getLogger(__name__)

_T = TypeVar("_T")


class BaseMLXEncoderModel:
    """Shared lifecycle base class for MLX encoder model wrappers."""

    _MODEL_ROLE: str = "encoder"
    _IMPORT_ERROR_MESSAGE: str = (
        "mlx-embeddings is required for encoder inference. "
        "Install with: pip install mlx-embeddings"
    )

    def __init__(self, model_name: str, trust_remote_code: bool = False):
        self.model_name = model_name
        self.trust_remote_code = trust_remote_code
        self.model: Any = None
        self.processor: Any = None
        self._loaded: bool = False
        self._is_compiled: bool = False
        self._compiled_fn: Any = None

    def _resolve_module_attr(self, name: str, default: Any) -> Any:
        """Resolve a module-level symbol from the subclass module when present."""
        module = sys.modules.get(type(self).__module__)
        if module is not None and hasattr(module, name):
            return getattr(module, name)
        return default

    def _run_with_load_error_handling(self, fn: Callable[[], _T]) -> _T:
        """Run a model loader with consistent ImportError/FileNotFoundError messages."""
        try:
            return fn()
        except ImportError as e:
            raise ImportError(self._IMPORT_ERROR_MESSAGE) from e
        except FileNotFoundError as e:
            role_title = self._MODEL_ROLE.capitalize()
            raise FileNotFoundError(
                f"No safetensors weight files found for '{self.model_name}'. "
                f"{role_title} models require weights in safetensors format. "
                f"If this is a PyTorch model, use an MLX-converted version "
                f"(e.g., from mlx-community on HuggingFace)."
            ) from e
        except Exception as e:
            logger.error(f"Failed to load {self._MODEL_ROLE} model: {e}")
            raise

    def _load_mlx_embeddings(
        self,
        *,
        pre_load: Callable[[], None] | None = None,
        post_load: Callable[[Any, Any], tuple[Any, Any] | None] | None = None,
    ) -> tuple[Any, Any]:
        """Load a model via mlx-embeddings with shared compatibility patches."""

        def _do_load() -> tuple[Any, Any]:
            patch_qwen3_vl_processor_for_torch_free_image_loading()
            patch_qwen3_vl_position_ids_recompute()
            if pre_load is not None:
                pre_load()

            from mlx_embeddings import load

            model, processor = load(
                self.model_name,
                tokenizer_config={"trust_remote_code": self.trust_remote_code},
            )
            modernbert_patch = self._resolve_module_attr(
                "patch_modernbert_attention", patch_modernbert_attention
            )
            modernbert_patch(model)

            if post_load is not None:
                updated = post_load(model, processor)
                if updated is not None:
                    model, processor = updated

            return model, processor

        return self._run_with_load_error_handling(_do_load)

    def _validate_native_weights(
        self, model_instance: Any, weights: dict[str, Any]
    ) -> None:
        """Reject native checkpoints with missing or shape-incompatible core weights."""
        expected_weights = dict(tree_flatten(model_instance.parameters()))
        expected_weight_names = set(expected_weights.keys())
        provided_weight_names = set(weights.keys())
        missing_weight_names = expected_weight_names - provided_weight_names

        optional_missing_prefixes = ("pooler.",)
        required_missing = sorted(
            name
            for name in missing_weight_names
            if not name.startswith(optional_missing_prefixes)
        )
        if required_missing:
            preview = ", ".join(required_missing[:10])
            suffix = "..." if len(required_missing) > 10 else ""
            raise ValueError(
                f"Native {self._MODEL_ROLE} checkpoint is missing required weights: "
                f"{preview}{suffix}"
            )

        shape_mismatches = []
        for name in expected_weight_names & provided_weight_names:
            expected_shape = tuple(expected_weights[name].shape)
            provided_shape = tuple(weights[name].shape)
            if expected_shape != provided_shape:
                shape_mismatches.append((name, expected_shape, provided_shape))

        if shape_mismatches:
            preview = ", ".join(
                f"{name}: expected {expected_shape}, got {provided_shape}"
                for name, expected_shape, provided_shape in shape_mismatches[:5]
            )
            suffix = "..." if len(shape_mismatches) > 5 else ""
            raise ValueError(
                f"Native {self._MODEL_ROLE} checkpoint has incompatible weight shapes: "
                f"{preview}{suffix}"
            )

    def _load_native_safetensors(
        self,
        model_cls: type[Any],
        args_cls: type[Any],
        config_dict: dict[str, Any],
        *,
        strict: bool = True,
        prefer_slow_tokenizer: bool = False,
    ) -> tuple[Any, Any, Any]:
        """Load a native MLX encoder model from config.json and *.safetensors."""
        from transformers import AutoTokenizer

        model_path = Path(self.model_name)
        known_fields = args_cls.__dataclass_fields__
        config = args_cls(**{k: v for k, v in config_dict.items() if k in known_fields})
        model_instance = model_cls(config)

        weight_files = list(model_path.glob("*.safetensors"))
        if not weight_files:
            raise FileNotFoundError(
                f"No safetensors weight files found in {model_path}"
            )

        # Use mx.load (not safetensors.safe_open + get_tensor), which reads
        # safetensors directly into MLX arrays and supports bfloat16.
        weights: dict[str, Any] = {}
        for wf in weight_files:
            weights.update(mx.load(str(wf)))

        weights = model_instance.sanitize(weights)
        self._validate_native_weights(model_instance, weights)
        model_instance.load_weights(list(weights.items()), strict=strict)
        mx.eval(model_instance.parameters())
        # Encoder inference must be deterministic: disable dropout.
        model_instance.train(False)

        if prefer_slow_tokenizer:
            try:
                tokenizer = AutoTokenizer.from_pretrained(
                    str(model_path),
                    use_fast=False,
                    trust_remote_code=self.trust_remote_code,
                )
            except Exception:
                tokenizer = AutoTokenizer.from_pretrained(
                    str(model_path),
                    trust_remote_code=self.trust_remote_code,
                )
        else:
            tokenizer = AutoTokenizer.from_pretrained(
                str(model_path), trust_remote_code=self.trust_remote_code
            )

        return model_instance, tokenizer, config

    def _compile_forward(
        self,
        forward_fn: Callable[[dict[str, Any]], Any],
        *,
        path_label: str,
    ) -> bool:
        """Compile a primitive-output forward closure and warm it up with a mask probe."""
        if not callable(self.model):
            self._compiled_fn = None
            return False

        mx_mod = self._resolve_module_attr("mx", mx)
        try:
            # NOTE: use default compile mode. shapeless=True can fail shape
            # inference for some linear ops in embedding/reranker stacks.
            self._compiled_fn = mx_mod.compile(forward_fn)

            # Real requests arrive with a traced attention_mask. Warm up with
            # both input_ids and attention_mask so mask-branching forwards fail
            # here rather than on the first live request (issue #2447).
            test_inputs = {
                "input_ids": mx_mod.zeros((1, 4), dtype=mx_mod.int32),
                "attention_mask": mx_mod.ones((1, 4), dtype=mx_mod.int32),
            }
            _ = self._compiled_fn(test_inputs)

            logger.info(f"mx.compile enabled for {self.model_name} ({path_label})")
            return True
        except Exception as e:
            logger.info(f"mx.compile unavailable for {self.model_name}: {e}")
            self._compiled_fn = None
            return False

    def _run_compiled_or_eager(
        self,
        compiled_call: Callable[[], _T],
        eager_call: Callable[[], _T],
        *,
        allow_compiled: bool = True,
        path_label: str = "encoder",
    ) -> _T:
        """Run compiled path when enabled, falling back to eager on failure."""
        if allow_compiled and self._is_compiled and self._compiled_fn is not None:
            try:
                return compiled_call()
            except Exception as e:
                logger.warning(
                    f"compiled {path_label} path failed for {self.model_name}: {e}; "
                    f"disabling compile and falling back to eager"
                )
                self._is_compiled = False
                self._compiled_fn = None

        return eager_call()

    def _log_close(self) -> None:
        """Optional subclass hook for logging before resource release."""

    def _reset_subclass_state(self) -> None:
        """Subclass hook to reset model-specific attributes during close()."""

    def close(self) -> None:
        """Idempotently release model, processor, and compiled MLX resources."""
        if not self._loaded and self.model is None and self.processor is None:
            self._compiled_fn = None
            self._is_compiled = False
            return

        self._log_close()

        self._compiled_fn = None
        self._is_compiled = False
        self.model = None
        self.processor = None
        self._loaded = False
        self._reset_subclass_state()

        gc_mod = self._resolve_module_attr("gc", gc)
        mx_mod = self._resolve_module_attr("mx", mx)
        gc_mod.collect()
        mx_mod.synchronize()
        mx_mod.clear_cache()
        gc_mod.collect()

    def _extra_model_info(self) -> dict[str, Any]:
        """Subclass hook for model-specific fields in get_model_info()."""
        return {}

    def _config_model_info(self, config: Any) -> dict[str, Any]:
        """Extract shared config metadata for get_model_info()."""
        return {
            "model_type": getattr(config, "model_type", None),
            "max_position_embeddings": getattr(config, "max_position_embeddings", None),
        }

    def get_model_info(self) -> dict[str, Any]:
        """Get information about the loaded model."""
        if not self._loaded:
            return {"loaded": False, "model_name": self.model_name}

        info: dict[str, Any] = {
            "loaded": True,
            "model_name": self.model_name,
            "compiled": self._is_compiled,
        }
        info.update(self._extra_model_info())

        if hasattr(self.model, "config"):
            info.update(self._config_model_info(self.model.config))

        return info
