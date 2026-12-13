# SPDX-License-Identifier: Apache-2.0
"""Sandbox Jinja2 chat template rendering for mlx-vlm processors."""

from __future__ import annotations

import importlib
import logging
from collections.abc import Callable

from jinja2.sandbox import ImmutableSandboxedEnvironment

logger = logging.getLogger(__name__)

_PROCESSORS: dict[str, tuple[str, str]] = {
    "phi3_v": ("mlx_vlm.models.phi3_v.processing_phi3_v", "Phi3VProcessor"),
    "kimi_vl": ("mlx_vlm.models.kimi_vl.processing_kimi_vl", "KimiVLProcessor"),
    "ernie4_5_moe_vl": (
        "mlx_vlm.models.ernie4_5_moe_vl.processing_ernie4_5_moe_vl",
        "Ernie4_5_VLProcessor",
    ),
    "molmo": ("mlx_vlm.models.molmo.processing_molmo", "MolmoProcessor"),
    "molmo2": ("mlx_vlm.models.molmo2.processing", "Molmo2Processor"),
    "locateanything": (
        "mlx_vlm.models.locateanything.processing_locateanything",
        "LocateAnythingProcessor",
    ),
}

_DEFAULT_MOLMO_TEMPLATE = (
    "{% for message in messages %}"
    "{% if message['role'] == 'user' %}"
    "User: {{ message['content'] }}\n"
    "{% elif message['role'] == 'assistant' %}"
    "Assistant: {{ message['content'] }}\n"
    "{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}Assistant: {% endif %}"
)

_DEFAULT_TEMPLATES: dict[str, str] = {
    "molmo": _DEFAULT_MOLMO_TEMPLATE,
    "molmo2": _DEFAULT_MOLMO_TEMPLATE,
}

_SANDBOX_ENV = ImmutableSandboxedEnvironment(extensions=["jinja2.ext.loopcontrols"])
_MARKER = "_omlx_sandboxed"


def _make_sandboxed_apply_chat_template(
    default_template: str | None = None,
) -> Callable[..., object]:
    def apply_chat_template(
        self: object,
        conversation: object,
        chat_template: str | None = None,
        add_generation_prompt: bool = False,
        tokenize: bool = False,
        **kwargs: object,
    ) -> object:
        template_str = chat_template
        if template_str is None:
            proc_tpl = getattr(self, "chat_template", None)
            if isinstance(proc_tpl, str):
                template_str = proc_tpl
        if template_str is None:
            tok = getattr(self, "tokenizer", None)
            tok_tpl = getattr(tok, "chat_template", None)
            if isinstance(tok_tpl, str):
                template_str = tok_tpl
        if template_str is None:
            template_str = default_template
        if template_str is None:
            raise ValueError(
                "No chat template found. Please provide a chat_template argument "
                "or ensure the tokenizer has a chat_template attribute."
            )

        template = _SANDBOX_ENV.from_string(template_str)
        rendered = template.render(
            messages=conversation,
            add_generation_prompt=add_generation_prompt,
            **kwargs,
        )
        if tokenize:
            tokenizer = getattr(self, "tokenizer", None)
            encode = getattr(tokenizer, "encode", None)
            if not callable(encode):
                raise AttributeError("Processor tokenizer does not implement encode()")
            return encode(rendered)
        return rendered

    setattr(apply_chat_template, _MARKER, True)
    return apply_chat_template


def apply_chat_template_sandbox_patch(model_type: str | None) -> bool:
    """Replace unsandboxed Jinja2 rendering on affected mlx-vlm processors."""
    if not isinstance(model_type, str) or model_type not in _PROCESSORS:
        return False

    module_name, class_name = _PROCESSORS[model_type]
    try:
        module = importlib.import_module(module_name)
    except ImportError:
        logger.debug(
            "Skipping chat template sandbox patch for %s: %s unavailable",
            model_type,
            module_name,
        )
        return False

    processor_cls = getattr(module, class_name, None)
    if processor_cls is None:
        return False

    current = getattr(processor_cls, "apply_chat_template", None)
    if getattr(current, _MARKER, False):
        return False

    patched = _make_sandboxed_apply_chat_template(_DEFAULT_TEMPLATES.get(model_type))
    processor_cls.apply_chat_template = patched
    return True
