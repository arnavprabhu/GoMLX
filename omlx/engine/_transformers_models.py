# SPDX-License-Identifier: Apache-2.0
"""Lazy Hugging Face Transformers / PyTorch MPS embedding and reranker models."""

from __future__ import annotations

import gc
import logging
from pathlib import Path

import numpy as np
from safetensors import safe_open
import torch
from transformers import (
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DynamicCache,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from ..model_discovery import (
    CAUSAL_LM_RERANKER_ARCHITECTURES,
    MULTIMODAL_RERANKER_ARCHITECTURES,
)
from ..models.embedding import MLXEmbeddingModel, sentence_transformers_dense_modules
from ..models.reranker import MLXRerankerModel
from ..utils.metal_sync import record_torch_mps_bytes

logger = logging.getLogger(__name__)

_SAFETENSORS_FLOAT_DTYPES = {"BF16": "bfloat16", "F16": "float16", "F32": "float32"}


def record_mps_memory() -> None:
    """Record the PyTorch MPS tensor bytes for the memory accounting; call it
    on the PyTorch thread."""
    record_torch_mps_bytes(torch.mps.current_allocated_memory())


def _checkpoint_dtype(model_path: Path) -> "torch.dtype | str":
    dtypes = set()
    for shard in model_path.glob("*.safetensors"):
        with safe_open(str(shard), framework="pt") as fh:
            names = fh.keys()
            dtypes.update(fh.get_slice(name).get_dtype() for name in names)
    floats = dtypes & _SAFETENSORS_FLOAT_DTYPES.keys()
    if len(floats) != 1:
        return "auto"
    return getattr(torch, _SAFETENSORS_FLOAT_DTYPES[floats.pop()])


def _load_on_mps(
    auto_class: type, model_name: str, trust_remote_code: bool
) -> PreTrainedModel:
    model = auto_class.from_pretrained(
        model_name,
        dtype=_checkpoint_dtype(Path(model_name)),
        use_kernels=False,
        trust_remote_code=trust_remote_code,
    ).to("mps")
    torch.mps.synchronize()
    record_mps_memory()
    return model


def _dense_modules(model_path: Path) -> list["torch.nn.Module"]:
    layers = []
    for path, config, activation in sentence_transformers_dense_modules(model_path):
        if not hasattr(torch.nn, activation):
            raise ValueError(
                f"The Transformers engine does not run the Dense activation {activation}"
            )
        linear = torch.nn.Linear(
            config["in_features"], config["out_features"], bias=config.get("bias", True)
        )
        with safe_open(str(path / "model.safetensors"), framework="pt") as fh:
            linear.load_state_dict(
                {key: fh.get_tensor(f"linear.{key}") for key in linear.state_dict()}
            )
        layers += [linear, getattr(torch.nn, activation)()]
    return layers


def _pool(hidden: "torch.Tensor", mask: "torch.Tensor", mode: str | None):
    if mode == "cls":
        return hidden[:, 0]
    if mode == "lasttoken":
        last = mask.shape[1] - 1 - mask.flip(1).argmax(dim=1)
        return hidden[torch.arange(hidden.shape[0], device=hidden.device), last]
    weights = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1e-9)


class _OnMPS:
    def close(self) -> None:
        self.model = None
        self.processor = None
        self._head = None
        self._loaded = False
        gc.collect()
        torch.mps.empty_cache()
        record_mps_memory()


class TorchEmbeddingModel(_OnMPS, MLXEmbeddingModel):
    """Embedding model served by Hugging Face Transformers on PyTorch MPS.

    Pools the last hidden state with the checkpoint's declared mode (mean when
    none is declared), runs the sentence-transformers Dense modules listed in
    ``modules.json`` and L2-normalizes the result. Text inputs only.
    """

    def load(self) -> None:
        if self._loaded:
            return
        self._pooling_mode, self._pooling_source = self._resolve_pooling_mode()
        self.processor = AutoTokenizer.from_pretrained(
            self.model_name, trust_remote_code=self.trust_remote_code
        )
        head = torch.nn.Sequential(*_dense_modules(Path(self.model_name)))
        self.model = _load_on_mps(AutoModel, self.model_name, self.trust_remote_code)
        self._head = head.to("mps")
        self._hidden_size = self.model.config.hidden_size
        self._loaded = True
        logger.info(
            "Embedding model loaded via Transformers: %s (dtype=%s, pooling=%s, "
            "source: %s)",
            self.model_name,
            self.model.dtype,
            self._pooling_mode or "mean",
            self._pooling_source,
        )

    def effective_max_length(self, max_length: int | None = None) -> int:
        limit = self._positive_context_length(
            getattr(self.processor, "model_max_length", None)
        )
        resolved = super().effective_max_length(max_length)
        return min(resolved, limit) if limit else resolved

    def _embed_batch(
        self,
        processor: PreTrainedTokenizerBase,
        normalized_inputs: list[dict[str, str]],
        max_length: int,
        padding: bool,
        truncation: bool,
        uses_custom_embedding_inputs: bool,
    ) -> tuple[list[list[float]], int]:
        encoded = processor(
            [item["text"] for item in normalized_inputs if "text" in item],
            padding=padding,
            truncation=truncation,
            max_length=max_length,
            return_tensors="pt",
        ).to("mps")
        mask = encoded["attention_mask"]
        with torch.inference_mode():
            hidden = self.model(**encoded).last_hidden_state
            pooled = self._head(_pool(hidden, mask, self._pooling_mode).float())
            rows = torch.nn.functional.normalize(pooled, dim=-1).tolist()
            tokens = int(mask.sum())
        torch.mps.synchronize()
        return rows, tokens


class TorchRerankerModel(_OnMPS, MLXRerankerModel):
    """Reranker served by Hugging Face Transformers on PyTorch MPS.

    Serves sequence-classification heads and yes/no CausalLM rerankers.
    """

    def load(self) -> None:
        if self._loaded:
            return
        self._validate_architecture()
        arch = self._get_architecture()
        if arch in MULTIMODAL_RERANKER_ARCHITECTURES or arch == "JinaForRanking":
            raise ValueError(f"The Transformers engine does not serve {arch} rerankers")
        self.processor = AutoTokenizer.from_pretrained(
            self.model_name, trust_remote_code=self.trust_remote_code
        )
        self._is_causal_lm = arch in CAUSAL_LM_RERANKER_ARCHITECTURES
        if self._is_causal_lm:
            self._init_causal_lm_prompt(self.processor)
            self.model = _load_on_mps(
                AutoModelForCausalLM, self.model_name, self.trust_remote_code
            )
            self._num_labels = 2
        else:
            self.model = _load_on_mps(
                AutoModelForSequenceClassification,
                self.model_name,
                self.trust_remote_code,
            )
            self._num_labels = self.model.config.num_labels
        self._loaded = True
        logger.info(
            "Reranker model loaded via Transformers: %s (arch=%s, dtype=%s)",
            self.model_name,
            arch,
            self.model.dtype,
        )

    def _causal_lm_scores(
        self, all_input_ids: list[list[int]], shared_len: int
    ) -> list[float]:
        scores = []
        cache = DynamicCache(config=self.model.config)
        with torch.inference_mode():
            for index, ids in enumerate(all_input_ids):
                tail = ids if index == 0 else ids[shared_len:]
                logits = self.model(
                    input_ids=torch.tensor([tail], device="mps"),
                    cache=cache,
                    logits_to_keep=1,
                ).logits[0, -1]
                cache.crop(shared_len - len(ids))
                scores.append(
                    self._yes_probability(
                        logits[self._token_true_id].item(),
                        logits[self._token_false_id].item(),
                    )
                )
        torch.mps.synchronize()
        return scores

    def _seq_classification_scores(
        self, input_ids: np.ndarray, attention_mask: np.ndarray
    ) -> list[float]:
        with torch.inference_mode():
            logits = self.model(
                input_ids=torch.from_numpy(input_ids).to("mps"),
                attention_mask=torch.from_numpy(attention_mask).to("mps"),
            ).logits.float()
            probs = logits.sigmoid() if logits.shape[-1] == 1 else logits.softmax(-1)
            scores = probs[:, -1].tolist()
        torch.mps.synchronize()
        return scores
