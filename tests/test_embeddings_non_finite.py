"""/v1/embeddings must not answer 200 with null-filled vectors (#3507)."""

from __future__ import annotations

import asyncio
import base64
import json
import math
import struct
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from omlx.api.embedding_models import (
    EmbeddingData,
    EmbeddingResponse,
    EmbeddingUsage,
)
from omlx.api.embedding_utils import (
    encode_embedding_base64,
    find_non_finite_embeddings,
    truncate_embedding,
)
from omlx.models.embedding import EmbeddingOutput
from omlx.server import (
    ServerState,
    _prepare_embeddings_payload,
    _serialize_embeddings_response_json,
    app,
)
from omlx.settings import GlobalSettings


def test_find_non_finite_embeddings_reports_bad_items_only():
    embeddings = [
        [0.1, 0.2],
        [math.nan, 0.3],
        [0.4, math.inf],
        [-math.inf, 0.0],
        [0.5, 0.6],
    ]
    assert find_non_finite_embeddings(embeddings) == [1, 2, 3]
    assert find_non_finite_embeddings([[0.1], [0.2]]) == []
    assert find_non_finite_embeddings([]) == []


def test_find_non_finite_embeddings_accepts_array_like_rows():
    class _Row:
        def __init__(self, values):
            self._values = values

        def __iter__(self):
            return iter(self._values)

    assert find_non_finite_embeddings([_Row([1.0, 2.0]), _Row([math.nan])]) == [1]


def _post_embeddings(
    embeddings: list[list[float]],
    *,
    keepalive=False,
    slow=False,
    encoding_format="float",
    dimensions: int | None = None,
    inputs: list[str] | None = None,
):
    engine = MagicMock()

    async def _embed(*args, **kwargs):
        if keepalive or slow:
            await asyncio.sleep(0.01)
        return EmbeddingOutput(
            embeddings=embeddings,
            total_tokens=len(embeddings) * 2,
            dimensions=len(embeddings[0]) if embeddings else 0,
        )

    engine.embed = _embed

    @asynccontextmanager
    async def _acquire(_model, _http_request):
        yield engine

    state = ServerState()
    if keepalive:
        state.global_settings = GlobalSettings()
        state.global_settings.server.json_keepalive_mode = "space"
    payload: dict[str, object] = {
        "model": "emb",
        "input": inputs if inputs is not None else ["short", "a much longer input"],
        "encoding_format": encoding_format,
    }
    if dimensions is not None:
        payload["dimensions"] = dimensions
    with (
        patch("omlx.server._JSON_KEEPALIVE_GRACE_S", 0 if (keepalive or slow) else 2),
        patch("omlx.server._server_state", state),
        patch("omlx.server.get_embedding_engine", AsyncMock(return_value=engine)),
        patch("omlx.server.acquire_embedding_engine", _acquire),
        patch("omlx.server.get_embedding_max_length", return_value=512),
        patch("omlx.server.resolve_model_id", return_value="emb"),
        patch("omlx.server.get_server_metrics", return_value=MagicMock()),
    ):
        client = TestClient(app)
        return client.post("/v1/embeddings", json=payload)


def test_embeddings_endpoint_rejects_non_finite_vectors():
    response = _post_embeddings([[0.1, 0.2], [math.nan, math.nan]])

    assert response.status_code == 500
    body = response.json()
    # API routes answer with the OpenAI-style error envelope.
    message = body["error"]["message"] if "error" in body else body["detail"]
    assert "non-finite" in message
    assert "[1]" in message


def test_embeddings_endpoint_returns_finite_vectors():
    response = _post_embeddings([[0.1, 0.2], [0.3, 0.4]])

    assert response.status_code == 200
    data = response.json()["data"]
    assert [item["embedding"] for item in data] == [[0.1, 0.2], [0.3, 0.4]]


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("encoding_format", ["float", "base64"])
@pytest.mark.parametrize("keepalive", [False, True])
def test_non_finite_error_survives_keepalive(value, encoding_format, keepalive):
    response = _post_embeddings(
        [[0.1, 0.2], [value, value]],
        keepalive=keepalive,
        slow=not keepalive,
        encoding_format=encoding_format,
    )

    assert response.status_code == (200 if keepalive else 500)
    body = response.json()
    assert body["error"]["type"] == "server_error"
    assert "non-finite" in body["error"]["message"]
    assert "[1]" in body["error"]["message"]
    assert "data" not in body


@pytest.mark.parametrize("encoding_format", ["float", "base64"])
def test_finite_keepalive_matches_fast_response(encoding_format):
    embeddings = [[0.1, 0.2], [0.3, 0.4]]
    fast = _post_embeddings(embeddings, encoding_format=encoding_format)
    slow = _post_embeddings(embeddings, keepalive=True, encoding_format=encoding_format)

    assert slow.status_code == fast.status_code == 200
    assert slow.json() == fast.json()


def test_find_non_finite_embeddings_fallback_and_edge_cases():
    # Ragged rows
    assert find_non_finite_embeddings([[0.1, 0.2], [0.3]]) == []
    assert find_non_finite_embeddings([[0.1, 0.2], [math.nan]]) == [1]

    # Non-numeric values (TypeError / ValueError fallback)
    mixed: Any = [[0.1, "not-a-float"], [0.2, 0.3], [None, 0.4]]
    assert find_non_finite_embeddings(mixed) == [0, 2]

    # Empty inner rows and numpy 2D array inputs
    assert find_non_finite_embeddings([[], []]) == []
    arr_ok: Any = np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32)
    assert find_non_finite_embeddings(arr_ok) == []
    arr_bad: Any = np.array(
        [[0.1, np.nan], [0.3, np.inf], [0.5, 0.6]], dtype=np.float64
    )
    assert find_non_finite_embeddings(arr_bad) == [0, 1]


def test_vectorized_truncate_and_base64_edge_cases():
    assert encode_embedding_base64([]) == ""
    vec = [0.5, -1.25, 2.0, 0.0]
    expected_b64 = base64.b64encode(struct.pack("<4f", *vec)).decode("ascii")
    assert encode_embedding_base64(vec) == expected_b64

    # Zero-norm vector stays zero without NaN
    assert truncate_embedding([0.0, 0.0, 0.0], 2) == [0.0, 0.0]
    # Exact/larger dimensions return unchanged
    assert truncate_embedding([0.1, 0.2], 2) == [0.1, 0.2]
    assert truncate_embedding([0.1, 0.2], 5) == [0.1, 0.2]
    # Renormalized truncated vector has unit L2 norm
    truncated = truncate_embedding([3.0, 4.0, 5.0], 2)
    assert math.isclose(truncated[0], 0.6, rel_tol=1e-12)
    assert math.isclose(truncated[1], 0.8, rel_tol=1e-12)


@pytest.mark.parametrize(
    ("encoding_format", "dimensions"),
    [
        ("float", None),
        ("base64", None),
        ("float", 3),
        ("base64", 3),
    ],
)
def test_embeddings_endpoint_json_matches_pydantic_byte_for_byte(
    encoding_format: str,
    dimensions: int | None,
):
    embeddings = [
        [0.1, -0.2, 0.3, 0.4, -0.5],
        [0.6, 0.8, 0.0, -0.1, 0.2],
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [-0.25, 0.5, -0.75, 1.0, -1.25],
    ]
    # Force multi-chunk serialization across the 4 items.
    with patch("omlx.server._EMBEDDING_JSON_FLOAT_CHUNK_BUDGET", 6):
        response = _post_embeddings(
            embeddings,
            encoding_format=encoding_format,
            dimensions=dimensions,
            inputs=[f"item-{i}" for i in range(len(embeddings))],
        )

    assert response.status_code == 200

    expected_data = []
    for idx, emb in enumerate(embeddings):
        if dimensions is not None and dimensions < len(emb):
            emb = truncate_embedding(emb, dimensions)
        formatted = encode_embedding_base64(emb) if encoding_format == "base64" else emb
        expected_data.append(EmbeddingData(index=idx, embedding=formatted))

    expected_bytes = (
        EmbeddingResponse(
            data=expected_data,
            model="emb",
            usage=EmbeddingUsage(
                prompt_tokens=len(embeddings) * 2,
                total_tokens=len(embeddings) * 2,
            ),
        )
        .model_dump_json()
        .encode("utf-8")
    )
    assert response.content == expected_bytes


@pytest.mark.asyncio
async def test_embeddings_postprocessing_keeps_event_loop_responsive():
    n_items = 512
    dims = 1536
    rng = np.random.default_rng(7)
    embeddings = rng.uniform(-1.0, 1.0, size=(n_items, dims)).tolist()

    ticks = 0
    stop = False

    async def heartbeat() -> None:
        nonlocal ticks
        while not stop:
            await asyncio.sleep(0.01)
            ticks += 1

    hb_task = asyncio.create_task(heartbeat())
    try:
        non_finite, formatted = await asyncio.to_thread(
            _prepare_embeddings_payload,
            embeddings,
            None,
            "float",
        )
        assert non_finite == []

        payload = await _serialize_embeddings_response_json(
            formatted,
            model="bench-model",
            total_tokens=n_items * 4,
        )
    finally:
        stop = True
        await hb_task

    assert (
        ticks >= 2
    ), f"Expected concurrent heartbeat ticks during 512x1536 post-processing, got {ticks}"
    parsed = json.loads(payload)
    assert parsed["object"] == "list"
    assert parsed["model"] == "bench-model"
    assert len(parsed["data"]) == n_items
    assert len(parsed["data"][0]["embedding"]) == dims
    assert parsed["usage"] == {
        "prompt_tokens": n_items * 4,
        "total_tokens": n_items * 4,
    }
