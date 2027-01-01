# SPDX-License-Identifier: Apache-2.0
"""Top-level Mistral Large 5 VLM/LLM Model class for oMLX."""

from typing import TYPE_CHECKING

import mlx.core as mx
import mlx.nn as nn

from .config import ModelConfig
from .language import LanguageModel
from .vision import MistralLarge5MultiModalProjector, build_vision_tower

if TYPE_CHECKING:
    from mlx_vlm.models.base import InputEmbeddingsFeatures


def _make_input_embeddings_features(
    inputs_embeds: mx.array,
) -> "InputEmbeddingsFeatures":
    from mlx_vlm.models.base import InputEmbeddingsFeatures

    return InputEmbeddingsFeatures(inputs_embeds=inputs_embeds)


class Model(nn.Module):
    """Mistral Large 5 multimodal (Pixtral + hybrid GDP/DSA MoE) model."""

    bf16_only_prefixes = ("vision_tower.", "multi_modal_projector.")

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.model_type = config.model_type
        self.language_model = LanguageModel(config.text_config)
        if config.vision_config is not None:
            self.vision_tower: nn.Module | None = build_vision_tower(
                config.vision_config
            )
            self.multi_modal_projector: MistralLarge5MultiModalProjector | None = (
                MistralLarge5MultiModalProjector(config)
            )
        else:
            self.vision_tower = None
            self.multi_modal_projector = None

    @staticmethod
    def _merge_image_features(
        image_token_index: int,
        image_features: mx.array,
        inputs_embeds: mx.array,
        input_ids: mx.array,
    ) -> mx.array:
        if image_features.ndim == 3 and image_features.shape[0] == 1:
            image_features = image_features.squeeze(0)
        image_features = image_features.astype(inputs_embeds.dtype)
        if image_features.shape[0] == 0:
            return inputs_embeds

        mask = input_ids == image_token_index
        flat_mask = mask.reshape(-1)
        feat_indices = mx.clip(
            mx.cumsum(flat_mask.astype(mx.int32)) - 1,
            0,
            image_features.shape[0] - 1,
        )
        gathered = image_features[feat_indices].reshape(inputs_embeds.shape)
        return mx.where(mask[..., None], gathered, inputs_embeds)

    def encode_images(
        self,
        pixel_values: mx.array | list[mx.array],
        image_sizes: mx.array | None,
    ) -> list[mx.array]:
        assert self.vision_tower is not None and self.multi_modal_projector is not None
        if not isinstance(pixel_values, list) and pixel_values.ndim == 3:
            pixel_values = pixel_values[None, ...]
        feats_list: list[mx.array] = []
        if image_sizes is not None:
            for pv, size in zip(pixel_values, image_sizes, strict=True):
                pv_arr = mx.array(pv)
                if pv_arr.ndim == 3:
                    pv_arr = pv_arr[None, ...]
                selected, _ = self.vision_tower(
                    pv_arr.transpose(0, 2, 3, 1), image_sizes=[size]
                )
                feats_list.append(self.multi_modal_projector(selected, [size]))
        else:
            for pv in pixel_values:
                pv_arr = mx.array(pv)
                if pv_arr.ndim == 3:
                    pv_arr = pv_arr[None, ...]
                selected, _ = self.vision_tower(
                    pv_arr.transpose(0, 2, 3, 1), image_sizes=None
                )
                feats_list.append(self.multi_modal_projector(selected, None))
        return feats_list

    def get_input_embeddings(
        self,
        input_ids: mx.array | None = None,
        pixel_values: mx.array | None = None,
        **kwargs,
    ) -> "InputEmbeddingsFeatures":
        assert input_ids is not None
        inputs_embeds = self.language_model.model.embed_tokens(input_ids)
        if (
            pixel_values is None
            or self.vision_tower is None
            or self.multi_modal_projector is None
        ):
            return _make_input_embeddings_features(inputs_embeds)

        image_sizes = kwargs.get("image_sizes")
        cached = kwargs.get("cached_image_features")
        if cached is not None:
            image_features = cached
        else:
            image_features = mx.concatenate(
                self.encode_images(pixel_values, image_sizes), axis=0
            )

        merged = self._merge_image_features(
            self.config.image_token_index,
            image_features,
            inputs_embeds,
            input_ids,
        )
        return _make_input_embeddings_features(merged)

    def __call__(
        self,
        input_ids: mx.array,
        pixel_values: mx.array | None = None,
        cache: list | None = None,
        **kwargs,
    ):
        emb = self.get_input_embeddings(input_ids, pixel_values, **kwargs)
        return self.language_model(
            inputs=None,
            inputs_embeds=emb.inputs_embeds,
            cache=cache,
            skip_logits=kwargs.get("skip_logits", False),
            return_hidden=kwargs.get("return_hidden", False),
        )

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        cleaned: dict[str, mx.array] = {}
        for k, v in weights.items():
            if k.endswith((".qscale_weight", ".qscale_act")):
                continue
            if k.startswith("language_model.mtp.") and "mtp" not in self.language_model:
                continue
            if (
                k == "vision_tower.patch_conv.weight"
                and v.ndim == 4
                and v.shape[1] == 3
                and v.shape[-1] != 3
            ):
                v = v.transpose(0, 2, 3, 1)
            cleaned[k] = v
        return cleaned
