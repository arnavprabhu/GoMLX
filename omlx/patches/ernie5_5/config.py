# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Neywa Labs Inc.
# mlx-vlm: adapted from mlx_vlm/models/ernie5_5_moe/config.py at commit 36494b42.

from dataclasses import dataclass, field

from mlx_vlm.models.ernie5_5_moe.config import ModelConfig as _UpModelConfig


@dataclass
class ModelConfig(_UpModelConfig):
    dspark_block_size: int = 0
    dspark_target_layer_ids: list[int] = field(default_factory=list)
    dspark_noise_token_id: int = 1024
    dspark_markov_rank: int = 256

    def __post_init__(self):
        raw_ratios = list(self.compress_ratios) if self.compress_ratios else None
        super().__post_init__()
        if raw_ratios is not None and len(raw_ratios) != self.num_hidden_layers:
            raise ValueError("compress_ratios must cover every decoder layer")
