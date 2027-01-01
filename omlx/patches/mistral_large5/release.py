# SPDX-License-Identifier: Apache-2.0
"""Mistral Large 5 (NemoChonk) release weight rename and fusion tables.

Kept lightweight (pure Python / regex, no MLX or transformers imports) so
LoRA adapter loading can import it lazily without startup overhead.
"""

from __future__ import annotations

import re

SUBLAYER = re.compile(r"layers\.(\d+)\.(.+)")
MTP_LAYER = re.compile(r"mtp_layers\.(\d+)\.(.+)")
FUSED_PART = re.compile(
    r"attention\.(wq|wk|wv|wo_gate|w_decay|w_beta|[qkv]_conv1d)\.weight"
)
FUSED_LINEAR_PART = re.compile(
    r"attention\.(wq|wk|wv|wo_gate|w_decay|w_beta)$"
)
CONNECTION = re.compile(
    r"(attention|ffn|shortcut_moe)"
    r"(?:_connection\.(?:reader|writer|writer\.discount)|_reader)\."
    r"(read|write|retention)_logit"
)
WIDE_RESIDUALS = {
    "attention": "attention_wide_residual",
    "ffn": "ffn_wide_residual",
    "shortcut_moe": "mlp.shortcut_wide_residual",
}
RENAMES = (
    ("attention_norm.", "input_layernorm."),
    ("ffn_norm.", "post_attention_layernorm."),
    ("shortcut_moe_pre_norm.", "mlp.shortcut_norm."),
    ("attention.decay.", "self_attn."),
    ("attention.wo.", "self_attn.o_proj."),
    ("attention.", "self_attn."),
    ("ffn.ffn.", "mlp."),
    ("gate.", "mlp.gate."),
    ("routed_expert_", "mlp.routed_expert_"),
    ("shared_experts.", "mlp.shared_experts."),
    ("router_biases", "mlp.router_biases"),
)
GDP_FUSIONS = (
    ("wqkv_gate", ("wq", "wk", "wv", "wo_gate")),
    ("w_decay_beta", ("w_decay", "w_beta")),
    ("conv1d", ("q_conv1d", "k_conv1d", "v_conv1d")),
)
MQA_FUSIONS = (("qkv_proj", ("wq", "wk", "wv")),)
GDP_LINEAR_FUSIONS = (
    ("wqkv_gate", ("wq", "wk", "wv", "wo_gate")),
    ("w_decay_beta", ("w_decay", "w_beta")),
)
MQA_LINEAR_FUSIONS = MQA_FUSIONS


def rename_sublayer(rest: str) -> str:
    """Translate a Mistral Large 5 release sublayer relative path to runtime."""
    match = CONNECTION.fullmatch(rest)
    if match:
        return f"{WIDE_RESIDUALS[match[1]]}.{match[2]}_logit"
    for old, new in RENAMES:
        if rest.startswith(old):
            return new + rest[len(old) :]
    raise ValueError(f"Unmapped Mistral Large 5 tensor: {rest}")


def rename_module(rest: str) -> str | None:
    """Translate a release module path (without trailing .weight) to runtime."""
    for old, new in RENAMES:
        prefix = old.rstrip(".")
        if rest == prefix:
            return new.rstrip(".")
        if rest.startswith(old):
            return new + rest[len(old) :]
    return None
