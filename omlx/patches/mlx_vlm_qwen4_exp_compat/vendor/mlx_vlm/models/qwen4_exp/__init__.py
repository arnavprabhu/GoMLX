from pathlib import Path

import mlx_vlm.models as _mlx_vlm_models

_UPSTREAM_DIR = str(Path(_mlx_vlm_models.__file__).resolve().parent / "qwen4_exp")
if _UPSTREAM_DIR not in __path__:
    __path__.append(_UPSTREAM_DIR)

from omlx.model_settings import QWEN4_EXP_MODEL_TYPES

from ..base import install_auto_processor_patch
from ..qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor
from .config import ModelConfig, TextConfig, VisionConfig
from .language import LanguageModel
from .qwen4_exp import Model
from .vision import VisionModel

install_auto_processor_patch(QWEN4_EXP_MODEL_TYPES, Qwen3VLProcessor)

__all__ = [
    "LanguageModel",
    "Model",
    "ModelConfig",
    "TextConfig",
    "VisionConfig",
    "VisionModel",
]
