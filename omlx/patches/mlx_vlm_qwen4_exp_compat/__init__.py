# SPDX-License-Identifier: Apache-2.0
"""Register the vendored Qwen4-Exp implementation with mlx-vlm."""

from __future__ import annotations

import logging
from functools import wraps
from pathlib import Path

import mlx.core as mx

from ..._torch_stub import install as install_torch_stub
from ...model_settings import QWEN4_EXP_MODEL_TYPES, is_qwen4_exp_model_type
from .._shared_layers import (
    patch_prompt_utils_get_message_json,
    register_vendored_package,
)

logger = logging.getLogger(__name__)

_VENDOR_MLX_VLM = Path(__file__).resolve().parent / "vendor" / "mlx_vlm"
_GOMLX_SUBMODULES = {
    f"mlx_vlm.models.qwen4_exp.{name}": f"omlx.patches.mlx_vlm_qwen4_exp_compat.{name}"
    for name in (
        "attn_fused",
        "cache",
        "hc_fused",
        "hc_prefill_nax",
        "hc_projection",
        "qsa_batch_rows",
        "qsa_fast",
        "qsa_nax",
        "qsa_prefill_select",
        "qsa_rows",
        "qsa_verify",
    )
}
_APPLIED = False


def apply_mlx_vlm_qwen4_exp_compat_patch() -> bool:
    """Expose ``mlx_vlm.models.qwen4_exp`` from oMLX's vendor tree."""
    global _APPLIED
    if _APPLIED:
        return False

    try:
        # transformers: import-checks remote tokenizer code; xgrammar imports torch.
        install_torch_stub()
        import mlx_vlm
        import mlx_vlm.models

        register_vendored_package(
            "mlx_vlm.models.qwen4_exp",
            _VENDOR_MLX_VLM,
            mlx_vlm_pkg=mlx_vlm,
            mlx_vlm_models_pkg=mlx_vlm.models,
            verify_submodule="mlx_vlm.models.qwen4_exp.language",
            submodule_aliases=_GOMLX_SUBMODULES,
        )
        _patch_qwen4_exp_config()
        for model_type in QWEN4_EXP_MODEL_TYPES:
            mlx_vlm.utils.MODEL_REMAPPING.setdefault(model_type, "qwen4_exp")
        from mlx_vlm.models.qwen3_5 import language as qwen35_language

        from ..mlx_vlm_mtp import (
            qwen35_verify_attention,
            qwen35_verify_linear,
        )

        # Reuse the shared primitives without replacing Qwen4's HC trunk.
        qwen35_verify_linear.apply()
        qwen35_verify_attention.apply(qwen35_language)
        _patch_prompt_utils()
        _patch_prompt_loop()
        _patch_model_file_bypass()
    except Exception as exc:  # noqa: BLE001
        logger.debug("Qwen4-Exp mlx-vlm registration failed: %s", exc)
        return False

    _APPLIED = True
    logger.info("Qwen4-Exp mlx-vlm compatibility patch applied")
    return True


def _patch_qwen4_exp_config() -> None:
    from mlx_vlm.models.qwen4_exp.config import TextConfig

    if getattr(TextConfig, "_omlx_mtp_experts_patched", False):
        return

    orig_init = TextConfig.__init__
    orig_post_init = TextConfig.__post_init__
    orig_from_dict = TextConfig.from_dict.__func__

    @wraps(orig_init)
    def patched_init(
        self,
        *args,
        mtp_num_experts=None,
        mtp_num_experts_per_tok=None,
        **kwargs,
    ):
        orig_init(self, *args, **kwargs)
        self.mtp_num_experts = mtp_num_experts
        self.mtp_num_experts_per_tok = mtp_num_experts_per_tok

    @wraps(orig_post_init)
    def patched_post_init(self):
        if self.layer_types is not None:
            self.layer_types = [
                "qwen_sparse_attention" if kind == "indexed_attention" else kind
                for kind in self.layer_types
            ]
        orig_post_init(self)

    @classmethod
    def patched_from_dict(cls, params):
        raw = dict(params) if isinstance(params, dict) else {}
        mtp_num_experts = raw.pop("mtp_num_experts", None)
        mtp_num_experts_per_tok = raw.pop("mtp_num_experts_per_tok", None)
        inst = orig_from_dict(cls, raw)
        inst.mtp_num_experts = mtp_num_experts
        inst.mtp_num_experts_per_tok = mtp_num_experts_per_tok
        return inst

    TextConfig.mtp_num_experts = None
    TextConfig.mtp_num_experts_per_tok = None
    TextConfig.__init__ = patched_init
    TextConfig.__post_init__ = patched_post_init
    TextConfig.from_dict = patched_from_dict
    TextConfig._omlx_mtp_experts_patched = True


def _patch_model_file_bypass() -> None:
    """Route qwen4_exp checkpoints to the exposed built-in module.

    mlx-vlm >=0.7.1 gives ``config.model_file`` top priority: it imports the
    bundled architecture file as ``custom_model`` and ``load_model`` then
    requires ``custom_model.ModelConfig``. Published qwen4_exp checkpoints ship
    ``model_file=qwen4_exp.py`` exporting only ``ModelArgs``-style classes, so
    the load dies with ``module 'custom_model' has no attribute
    'ModelConfig'``. This patch's whole purpose is exposing
    ``mlx_vlm.models.qwen4_exp``, so for that model type drop ``model_file``
    and keep the registry resolution mlx-vlm 0.6.x used.
    """
    import mlx_vlm.utils as utils

    if getattr(utils.get_model_and_args, "_omlx_qwen4_exp_bypass", False):
        return

    original = utils.get_model_and_args

    def get_model_and_args(config, model_path=None):
        if str(config.get("model_type", "")).lower() == "qwen4_exp":
            config = {k: v for k, v in config.items() if k != "model_file"}
            return original(config, model_path=None)
        return original(config, model_path=model_path)

    get_model_and_args._omlx_qwen4_exp_bypass = True
    utils.get_model_and_args = get_model_and_args


def _patch_prompt_utils() -> None:
    """Teach the pinned formatter Qwen4's Qwen3.5-compatible media layout."""
    import mlx_vlm.prompt_utils as prompt_utils

    patch_prompt_utils_get_message_json(
        prompt_utils,
        "_omlx_qwen4_exp",
        rewrite_model_name=lambda model_name: (
            "qwen3_5_moe" if is_qwen4_exp_model_type(model_name) else model_name
        ),
    )


def _ple_prefetch_hook(model):
    hook = getattr(model, "prefetch_ple", None)
    if hook is None:
        hook = getattr(getattr(model, "language_model", None), "prefetch_ple", None)
    return hook


def _prompt_with_ple_lookahead(self, tokens):
    """mlx_lm's PromptProcessingBatch.prompt, telling the model the next chunk before each one."""
    from mlx_lm.generate import _right_pad_prompts

    if len(self.uids) != len(tokens):
        raise ValueError("The batch length doesn't match the number of inputs")
    if not tokens:
        return
    for sti, ti in zip(self.tokens, tokens):
        sti += ti
    lengths = [len(p) for p in tokens]
    max_length = max(lengths)
    padding = [max_length - length for length in lengths]
    max_padding = max(padding)
    if max_padding > 0:
        tokens = _right_pad_prompts(tokens, max_length=max_length)
        for c in self.prompt_cache:
            c.prepare(lengths=lengths, right_padding=padding)
    else:
        tokens = mx.array(tokens)
    hook = _ple_prefetch_hook(self.model)
    while tokens.shape[1] > 0:
        n_to_process = min(self.prefill_step_size, tokens.shape[1])
        if hook is not None and tokens.shape[1] > n_to_process:
            hook(tokens[:, n_to_process : 2 * n_to_process], tokens[:, :n_to_process])
        self.model(tokens[:, :n_to_process], cache=self.prompt_cache)
        mx.eval([c.state for c in self.prompt_cache])
        mx.clear_cache()
        tokens = tokens[:, n_to_process:]
    if max_padding > 0:
        for c in self.prompt_cache:
            c.finalize()
        mx.eval([c.state for c in self.prompt_cache])
        mx.clear_cache()


def _patch_prompt_loop() -> None:
    """Install the lookahead loop as the base of the scheduler's prompt wrapper, or as prompt() itself."""
    from mlx_lm.generate import PromptProcessingBatch

    _prompt_with_ple_lookahead._omlx_ple_lookahead = True
    if hasattr(PromptProcessingBatch, "_omlx_base_prompt"):
        PromptProcessingBatch._omlx_base_prompt = _prompt_with_ple_lookahead
    elif not getattr(PromptProcessingBatch.prompt, "_omlx_ple_lookahead", False):
        PromptProcessingBatch.prompt = _prompt_with_ple_lookahead


def is_applied() -> bool:
    return _APPLIED


def configure_qwen4_exp_runtime(
    model_path: str | Path,
    mode: str | None = None,
    *,
    mtp_enabled: bool = False,
    mtp_head_kv_bits: int | None = None,
) -> str:
    """Select PLE storage and optional Lightning MTP before construction."""
    apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp.language import (
        configure_mtp_runtime,
        configure_ple_runtime,
    )

    resolved = configure_ple_runtime(model_path, mode=mode)
    mtp_runtime = configure_mtp_runtime(
        model_path, enabled=mtp_enabled, head_kv_bits=mtp_head_kv_bits
    )
    logger.info("Qwen4-Exp PLE mode for %s: %s", model_path, resolved)
    if mtp_enabled and not mtp_runtime.enabled:
        logger.warning(
            "Qwen4-Exp Lightning MTP was requested for %s, but no embedded "
            "MTP tensors were found",
            model_path,
        )
    elif mtp_runtime.enabled:
        logger.info(
            "Qwen4-Exp Lightning MTP enabled for %s (checkpoint layout: %s)",
            model_path,
            mtp_runtime.checkpoint_prefix,
        )
    return resolved
