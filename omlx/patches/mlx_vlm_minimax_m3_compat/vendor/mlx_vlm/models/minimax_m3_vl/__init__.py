from pathlib import Path

import mlx_vlm.models as _mlx_vlm_models

_UPSTREAM_DIR = str(Path(_mlx_vlm_models.__file__).resolve().parent / "minimax_m3_vl")
if _UPSTREAM_DIR not in __path__:
    __path__.append(_UPSTREAM_DIR)

from . import processing_minimax_m3_vl  # noqa: E402, F401
from .config import ModelConfig, TextConfig, VisionConfig  # noqa: E402
from .language import LanguageModel  # noqa: E402
from .minimax_m3_vl import Model  # noqa: E402
from .processing_minimax_m3_vl import MiniMaxM3VLProcessor  # noqa: E402
from .vision import VisionModel  # noqa: E402

__all__ = [
    "LanguageModel",
    "MiniMaxM3VLProcessor",
    "Model",
    "ModelConfig",
    "TextConfig",
    "VisionConfig",
    "VisionModel",
]
