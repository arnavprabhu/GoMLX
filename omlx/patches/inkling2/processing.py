# SPDX-License-Identifier: Apache-2.0
"""Torch-free port of transformers' Inkling 2 image processor and processor.

Images are not resized: they are padded right and bottom to 40 px blocks (fill
-1 on the 0-255 scale, before normalization), normalized to [-1, 1] and cut
into one block per image token. Transparent images are composited over a
checkerboard first.
"""

from __future__ import annotations

import contextlib
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image
from transformers import PreTrainedTokenizerFast


class Inkling2ImageProcessor:
    model_input_names = ["pixel_values", "image_grid_thw"]

    def __init__(
        self,
        size=None,
        image_mean=(0.5, 0.5, 0.5),
        image_std=(0.5, 0.5, 0.5),
        rescale_factor=1 / 255,
        **kwargs,
    ):
        size = size or {"height": 40, "width": 40}
        self.block_h = int(size["height"])
        self.block_w = int(size["width"])
        self.mean = np.asarray(image_mean, dtype=np.float32)
        self.std = np.asarray(image_std, dtype=np.float32)
        self.rescale_factor = float(rescale_factor)

    @staticmethod
    def _rgb(image) -> np.ndarray:
        """HWC float32 RGB on the 0-255 scale."""
        if isinstance(image, np.ndarray):
            array = image
            if array.ndim == 2:
                array = np.repeat(array[..., None], 3, axis=-1)
            return array[..., :3].astype(np.float32)
        if image.has_transparency_data:
            rgba = np.asarray(image.convert("RGBA"), dtype=np.int32)
            rows = np.arange(rgba.shape[0])[:, None] // 8
            cols = np.arange(rgba.shape[1])[None, :] // 8
            background = np.where((rows + cols) % 2 == 0, 204, 153)[..., None]
            alpha = rgba[..., 3:4]
            rgb = (rgba[..., :3] * alpha + background * (255 - alpha) + 127) // 255
            return rgb.astype(np.float32)
        return np.asarray(image.convert("RGB"), dtype=np.float32)

    def preprocess(self, images):
        if isinstance(images, (Image.Image, np.ndarray)):
            images = [images]
        blocks, grids = [], []
        for image in images:
            x = self._rgb(image)
            height, width, channels = x.shape
            rows = math.ceil(height / self.block_h)
            cols = math.ceil(width / self.block_w)
            padded = np.full(
                (rows * self.block_h, cols * self.block_w, channels), -1.0, np.float32
            )
            padded[:height, :width] = x
            x = (padded * self.rescale_factor - self.mean) / self.std
            x = x.reshape(rows, self.block_h, cols, self.block_w, channels)
            blocks.append(
                x.transpose(0, 2, 1, 3, 4).reshape(
                    -1, self.block_h, self.block_w, channels
                )
            )
            grids.append([1, rows, cols])
        return {
            "pixel_values": np.concatenate(blocks, axis=0),
            "image_grid_thw": np.asarray(grids, dtype=np.int64),
        }

    def __call__(self, images, **kwargs):
        return self.preprocess(images)


class Inkling2Processor:
    """Tokenizer plus image processor; expands each image placeholder."""

    def __init__(
        self, tokenizer, image_processor=None, image_token="<|unused_200054|>"
    ):
        self.tokenizer = tokenizer
        self.image_processor = image_processor or Inkling2ImageProcessor()
        self.image_token = image_token
        self.image_token_id = tokenizer.convert_tokens_to_ids(image_token)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        path = Path(pretrained_model_name_or_path)
        config = {}
        if (path / "processor_config.json").exists():
            config = json.loads((path / "processor_config.json").read_text())
        tokenizer = PreTrainedTokenizerFast.from_pretrained(path)
        _ensure_pad_token(tokenizer, path)
        image_processor = Inkling2ImageProcessor(**config.get("image_processor", {}))
        image_token = config.get("image_token", "<|unused_200054|>")
        return cls(tokenizer, image_processor, image_token=image_token)

    def apply_chat_template(self, *args, **kwargs):
        return self.tokenizer.apply_chat_template(*args, **kwargs)

    def batch_decode(self, *args, **kwargs):
        return self.tokenizer.batch_decode(*args, **kwargs)

    def decode(self, *args, **kwargs):
        return self.tokenizer.decode(*args, **kwargs)

    @property
    def model_input_names(self):
        names = self.image_processor.model_input_names + list(
            self.tokenizer.model_input_names
        )
        return list(dict.fromkeys(names))

    def __call__(
        self,
        text=None,
        images=None,
        padding=True,
        padding_side="left",
        add_special_tokens=False,
        **kwargs,
    ):
        if kwargs.get("videos") is not None or kwargs.get("audio") is not None:
            raise ValueError("Inkling 2 takes text and images only.")
        if text is None:
            raise ValueError("text is required")
        texts = [text] if isinstance(text, str) else list(text)
        outputs = {}
        if images is not None and (not hasattr(images, "__len__") or len(images)):
            processed = self.image_processor.preprocess(images)
            outputs.update(processed)
            counts = [int(r * c) for _, r, c in processed["image_grid_thw"].tolist()]
            cursor = 0
            expanded = []
            for prompt in texts:
                pieces = prompt.split(self.image_token)
                if cursor + len(pieces) - 1 > len(counts):
                    raise ValueError(
                        f"The prompts hold more image placeholders than the "
                        f"{len(counts)} images given."
                    )
                rebuilt = pieces[0]
                for piece in pieces[1:]:
                    rebuilt += self.image_token * counts[cursor] + piece
                    cursor += 1
                expanded.append(rebuilt)
            if cursor != len(counts):
                raise ValueError(
                    f"{len(counts)} images were given for {cursor} image placeholders."
                )
            texts = expanded
        encoded = self.tokenizer(
            texts,
            padding=padding,
            padding_side=padding_side,
            add_special_tokens=add_special_tokens,
            return_tensors="np",
        )
        outputs["input_ids"] = encoded["input_ids"]
        outputs["attention_mask"] = encoded["attention_mask"]
        return outputs


_DEFAULT_IMAGE_TOKEN = "<|unused_200054|>"
_UNUSED_TOKEN_PREFIX = "<|unused"


def _value_contains_token(value: object, token: str) -> bool:
    if isinstance(value, str):
        return token in value
    if isinstance(value, (list, tuple)):
        return any(_value_contains_token(item, token) for item in value)
    if isinstance(value, dict):
        return any(
            (isinstance(k, str) and token in k) or _value_contains_token(v, token)
            for k, v in value.items()
        )
    return False


def _replace_token_in_value(value: object, old: str, new: str) -> object:
    if isinstance(value, str):
        return value.replace(old, new) if old in value else value
    if isinstance(value, list):
        return [_replace_token_in_value(item, old, new) for item in value]
    if isinstance(value, tuple):
        return tuple(_replace_token_in_value(item, old, new) for item in value)
    if isinstance(value, dict):
        return {
            (k.replace(old, new) if isinstance(k, str) and old in k else k): (
                _replace_token_in_value(v, old, new)
            )
            for k, v in value.items()
        }
    return value


_VOCAB_CACHE_ATTR = "_omlx_inkling_vocab_cache"


class _CachedVocab(NamedTuple):
    tokenizer_size: int | None
    vocab: dict[str, int]
    unused_candidates: list[str]


def _tokenizer_size(tokenizer: object) -> int | None:
    """Return the tokenizer's current vocab size when it exposes one."""
    try:
        return len(tokenizer)
    except (TypeError, NotImplementedError):
        return None


def _extract_vocab(tokenizer: object) -> tuple[dict[str, int], list[str]]:
    """Return the vocab and its sorted unused-token names, cached per tokenizer size."""
    size = _tokenizer_size(tokenizer)
    cached = getattr(tokenizer, _VOCAB_CACHE_ATTR, None)
    if (
        size is not None
        and isinstance(cached, _CachedVocab)
        and cached.tokenizer_size == size
    ):
        return cached.vocab, cached.unused_candidates
    get_vocab = getattr(tokenizer, "get_vocab", None)
    vocab: dict[str, int] | None = None
    if callable(get_vocab):
        raw_vocab = get_vocab()
        if isinstance(raw_vocab, dict):
            vocab = {
                k: v
                for k, v in raw_vocab.items()
                if isinstance(k, str) and isinstance(v, int) and not isinstance(v, bool)
            }
    if vocab is None:
        added = getattr(tokenizer, "added_tokens_encoder", None)
        if isinstance(added, dict):
            vocab = {
                k: v
                for k, v in added.items()
                if isinstance(k, str) and isinstance(v, int) and not isinstance(v, bool)
            }
    if vocab is None:
        vocab = {}
    entry = _CachedVocab(
        size,
        vocab,
        sorted(k for k in vocab if k.startswith(_UNUSED_TOKEN_PREFIX)),
    )
    if size is not None:
        setattr(tokenizer, _VOCAB_CACHE_ATTR, entry)
    return entry.vocab, entry.unused_candidates


class Inkling2LiteralImageTokenGuard:
    """Isolate literal Inkling 2 image tokens from real image placeholders."""

    def __init__(
        self,
        image_token: str,
        image_token_id: int,
        sentinel_token: str,
        sentinel_token_id: int,
    ) -> None:
        self.image_token = image_token
        self.image_token_id = image_token_id
        self.sentinel_token = sentinel_token
        self.sentinel_token_id = sentinel_token_id

    @classmethod
    def build(
        cls,
        processor: object,
        *payloads: object,
        tokenizer: object = None,
    ) -> Inkling2LiteralImageTokenGuard | None:
        """Build a guard when request payloads contain literal ``image_token``."""
        raw_image_token = getattr(processor, "image_token", None)
        image_token = (
            raw_image_token
            if isinstance(raw_image_token, str) and raw_image_token
            else _DEFAULT_IMAGE_TOKEN
        )
        if not any(_value_contains_token(payload, image_token) for payload in payloads):
            return None

        tok = getattr(processor, "tokenizer", None)
        if tok is None:
            tok = tokenizer
        if tok is None:
            raise ValueError(
                "Inkling 2 tokenizer is unavailable to guard literal image tokens."
            )

        vocab, unused_candidates = _extract_vocab(tok)
        raw_image_id = getattr(processor, "image_token_id", None)
        if isinstance(raw_image_id, int) and not isinstance(raw_image_id, bool):
            image_token_id: int | None = raw_image_id
        else:
            image_token_id = vocab.get(image_token)
            if image_token_id is None:
                convert = getattr(tok, "convert_tokens_to_ids", None)
                if callable(convert):
                    converted = convert(image_token)
                    if isinstance(converted, int) and not isinstance(converted, bool):
                        image_token_id = converted
        if image_token_id is None or image_token_id < 0:
            raise ValueError(
                f"Inkling 2 tokenizer does not define image token {image_token!r}."
            )

        template_sources = (
            getattr(processor, "chat_template", None),
            getattr(tok, "chat_template", None),
        )
        convert_ids = getattr(tok, "convert_tokens_to_ids", None)

        for candidate in unused_candidates:
            if candidate == image_token:
                continue
            cand_id = vocab[candidate]
            if cand_id < 0 or cand_id == image_token_id:
                continue
            if callable(convert_ids):
                resolved = convert_ids(candidate)
                if (
                    isinstance(resolved, int)
                    and not isinstance(resolved, bool)
                    and resolved != cand_id
                ):
                    continue
            if any(_value_contains_token(payload, candidate) for payload in payloads):
                continue
            if any(_value_contains_token(tpl, candidate) for tpl in template_sources):
                continue
            return cls(
                image_token=image_token,
                image_token_id=image_token_id,
                sentinel_token=candidate,
                sentinel_token_id=cand_id,
            )

        raise ValueError(
            "No unused sentinel token available to guard literal Inkling 2 image tokens."
        )

    def replace_in_value(self, value: object) -> object:
        """Substitute literal ``image_token`` with ``sentinel_token`` recursively."""
        return _replace_token_in_value(value, self.image_token, self.sentinel_token)

    def restore_token_ids(self, token_ids: Sequence[int]) -> list[int]:
        """Restore ``sentinel_token_id`` back to ``image_token_id``."""
        return [
            self.image_token_id if tok == self.sentinel_token_id else tok
            for tok in token_ids
        ]

    def restore_text(self, text: str) -> str:
        """Restore ``sentinel_token`` back to ``image_token`` in rendered text."""
        return text.replace(self.sentinel_token, self.image_token)


def _ensure_pad_token(tokenizer, path: Path) -> None:
    """The checkpoint names no pad or eos token string; use the config's eos."""
    if tokenizer.pad_token is not None:
        return
    eos = None
    with contextlib.suppress(OSError, ValueError):
        eos = json.loads((path / "config.json").read_text()).get("eos_token_id")
    if eos is None:
        return
    eos = eos[0] if isinstance(eos, (list, tuple)) else eos
    token = tokenizer.convert_ids_to_tokens(int(eos))
    if tokenizer.eos_token is None:
        tokenizer.eos_token = token
    tokenizer.pad_token = token
