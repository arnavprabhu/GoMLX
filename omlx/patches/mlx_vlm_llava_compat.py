# SPDX-License-Identifier: Apache-2.0
"""Keep the tokenizer's padding option out of the LLaVA image processor."""

from functools import wraps

from mlx_vlm.models.llava.processing_llava import LlavaProcessor

_PATCHED_ATTR = "_omlx_llava_compat"


def apply_mlx_vlm_llava_compat_patch() -> bool:
    """Drop padding from mlx-vlm LLaVA processor calls; True on install."""
    original = LlavaProcessor.__call__
    if getattr(original, _PATCHED_ATTR, False):
        return False

    @wraps(original)
    def call(self, images=None, text=None, **kwargs):
        # transformers: image processors reject padding.
        kwargs.pop("padding", None)
        return original(self, images, text, **kwargs)

    setattr(call, _PATCHED_ATTR, True)
    call_attr = "__call__"
    setattr(LlavaProcessor, call_attr, call)
    return True
