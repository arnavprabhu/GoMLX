# SPDX-License-Identifier: Apache-2.0
"""Pydantic request and response models for the native Ollama HTTP API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..residency import ResidencyValue, parse_keep_alive


class OllamaOptions(BaseModel):
    """Subset of Ollama runtime sampling options mapped to GoMLX primitives."""

    model_config = ConfigDict(extra="allow")

    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    num_predict: int | None = None
    repeat_penalty: float | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    seed: int | None = None
    stop: str | list[str] | None = None
    num_ctx: int | None = None


class OllamaToolCallFunction(BaseModel):
    """Function invocation payload inside an Ollama tool call."""

    model_config = ConfigDict(extra="allow")

    index: int | None = None
    name: str
    arguments: dict[str, Any] | str = Field(default_factory=dict)


class OllamaToolCall(BaseModel):
    """Ollama tool call object attached to an assistant message."""

    model_config = ConfigDict(extra="allow")

    id: str | None = None
    type: str | None = None
    function: OllamaToolCallFunction


class OllamaMessage(BaseModel):
    """Message object used in Ollama ``/api/chat`` requests and responses."""

    model_config = ConfigDict(extra="allow")

    role: str
    content: str = ""
    thinking: str | None = None
    images: list[str] | None = None
    tool_calls: list[OllamaToolCall] | None = None
    tool_name: str | None = None
    tool_call_id: str | None = None


class OllamaChatRequest(BaseModel):
    """Request body for ``POST /api/chat``."""

    model_config = ConfigDict(extra="allow")

    model: str
    messages: list[OllamaMessage] = Field(default_factory=list)
    tools: list[dict[str, Any]] | None = None
    think: bool | str | None = None
    format: str | dict[str, Any] | None = None
    options: OllamaOptions | None = None
    stream: bool = True
    keep_alive: ResidencyValue | None = None

    @field_validator("keep_alive")
    @classmethod
    def _validate_keep_alive(
        cls, value: ResidencyValue | None
    ) -> ResidencyValue | None:
        if value is not None:
            parse_keep_alive(value, field_name="keep_alive")
        return value

    def resolved_residency_seconds(self) -> int | None:
        if self.keep_alive is None:
            return None
        return parse_keep_alive(self.keep_alive, field_name="keep_alive")


class OllamaGenerateRequest(BaseModel):
    """Request body for ``POST /api/generate``."""

    model_config = ConfigDict(extra="allow")

    model: str
    prompt: str = ""
    suffix: str | None = None
    images: list[str] | None = None
    think: bool | str | None = None
    format: str | dict[str, Any] | None = None
    options: OllamaOptions | None = None
    system: str | None = None
    template: str | None = None
    context: list[int] | None = None
    stream: bool = True
    raw: bool = False
    keep_alive: ResidencyValue | None = None

    @field_validator("keep_alive")
    @classmethod
    def _validate_keep_alive(
        cls, value: ResidencyValue | None
    ) -> ResidencyValue | None:
        if value is not None:
            parse_keep_alive(value, field_name="keep_alive")
        return value

    def resolved_residency_seconds(self) -> int | None:
        if self.keep_alive is None:
            return None
        return parse_keep_alive(self.keep_alive, field_name="keep_alive")


class OllamaShowRequest(BaseModel):
    """Request body for ``POST /api/show``."""

    model_config = ConfigDict(extra="allow")

    model: str | None = None
    name: str | None = None
    verbose: bool = False

    def target_model(self) -> str:
        target = (self.model or self.name or "").strip()
        return target


class OllamaEmbedRequest(BaseModel):
    """Request body for ``POST /api/embed``."""

    model_config = ConfigDict(extra="allow")

    model: str
    input: str | list[str] = ""
    truncate: bool = True
    dimensions: int | None = None
    keep_alive: ResidencyValue | None = None
    options: OllamaOptions | None = None

    @field_validator("keep_alive")
    @classmethod
    def _validate_keep_alive(
        cls, value: ResidencyValue | None
    ) -> ResidencyValue | None:
        if value is not None:
            parse_keep_alive(value, field_name="keep_alive")
        return value

    def resolved_residency_seconds(self) -> int | None:
        if self.keep_alive is None:
            return None
        return parse_keep_alive(self.keep_alive, field_name="keep_alive")


class OllamaEmbeddingsRequest(BaseModel):
    """Request body for legacy ``POST /api/embeddings``."""

    model_config = ConfigDict(extra="allow")

    model: str
    prompt: str = ""
    keep_alive: ResidencyValue | None = None
    options: OllamaOptions | None = None

    @field_validator("keep_alive")
    @classmethod
    def _validate_keep_alive(
        cls, value: ResidencyValue | None
    ) -> ResidencyValue | None:
        if value is not None:
            parse_keep_alive(value, field_name="keep_alive")
        return value

    def resolved_residency_seconds(self) -> int | None:
        if self.keep_alive is None:
            return None
        return parse_keep_alive(self.keep_alive, field_name="keep_alive")


class OllamaVersionResponse(BaseModel):
    """Response body for ``GET /api/version``."""

    version: str


class OllamaModelDetails(BaseModel):
    """Model metadata details block shared by ``/api/tags``, ``/api/ps``, and ``/api/show``."""

    parent_model: str = ""
    format: str = "mlx"
    family: str = "mlx"
    families: list[str] = Field(default_factory=list)
    parameter_size: str = ""
    quantization_level: str = ""


class OllamaTagModel(BaseModel):
    """Single model entry in ``GET /api/tags``."""

    name: str
    model: str
    modified_at: str
    size: int
    digest: str
    details: OllamaModelDetails


class OllamaTagsResponse(BaseModel):
    """Response body for ``GET /api/tags``."""

    models: list[OllamaTagModel] = Field(default_factory=list)


class OllamaRunningModel(BaseModel):
    """Single loaded model entry in ``GET /api/ps``."""

    name: str
    model: str
    size: int
    digest: str
    details: OllamaModelDetails
    expires_at: str
    size_vram: int
    context_length: int | None = None


class OllamaPsResponse(BaseModel):
    """Response body for ``GET /api/ps``."""

    models: list[OllamaRunningModel] = Field(default_factory=list)


class OllamaShowResponse(BaseModel):
    """Response body for ``POST /api/show``."""

    modelfile: str = ""
    parameters: str = ""
    template: str = ""
    details: OllamaModelDetails
    model_info: dict[str, Any] = Field(default_factory=dict)
    capabilities: list[str] = Field(default_factory=list)
    modified_at: str


class OllamaChatResponse(BaseModel):
    """Response payload for ``POST /api/chat`` (non-streaming or final chunk)."""

    model: str
    created_at: str
    message: OllamaMessage
    done: bool
    done_reason: str | None = None
    total_duration: int | None = None
    load_duration: int | None = None
    prompt_eval_count: int | None = None
    prompt_eval_duration: int | None = None
    eval_count: int | None = None
    eval_duration: int | None = None


class OllamaGenerateResponse(BaseModel):
    """Response payload for ``POST /api/generate`` (non-streaming or final chunk)."""

    model: str
    created_at: str
    response: str
    thinking: str | None = None
    done: bool
    done_reason: str | None = None
    context: list[int] | None = None
    total_duration: int | None = None
    load_duration: int | None = None
    prompt_eval_count: int | None = None
    prompt_eval_duration: int | None = None
    eval_count: int | None = None
    eval_duration: int | None = None


class OllamaEmbedResponse(BaseModel):
    """Response payload for ``POST /api/embed``."""

    model: str
    embeddings: list[list[float]]
    total_duration: int | None = None
    load_duration: int | None = None
    prompt_eval_count: int | None = None


class OllamaEmbeddingsResponse(BaseModel):
    """Response payload for legacy ``POST /api/embeddings``."""

    embedding: list[float]
