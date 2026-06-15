import json
from collections.abc import Callable

import httpx
import pytest

from app.embeddings import EmbeddingClient, EmbeddingUnavailable


DOC_PROMPT = "문서: "
QUERY_PROMPT = "질의: "


def make_client(
    handler: Callable[[httpx.Request], httpx.Response],
    query_prompt: str = "",
    doc_prompt: str = "",
) -> EmbeddingClient:
    transport = httpx.MockTransport(handler)
    http_client = httpx.AsyncClient(transport=transport, base_url="http://embedding.test")
    return EmbeddingClient(
        http_client=http_client,
        model="voyage-4-nano",
        query_prompt=query_prompt,
        doc_prompt=doc_prompt,
    )


def embedding_response(vector: list[float]) -> httpx.Response:
    return httpx.Response(200, json={"data": [{"embedding": vector}]})


async def test_embed_document_prepends_doc_prompt() -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["path"] = request.url.path
        captured["json"] = json.loads(request.content)
        return embedding_response([0.1, 0.2])

    result = await make_client(handler, doc_prompt=DOC_PROMPT).embed_document("전고체 배터리 초록")

    assert result == [0.1, 0.2]
    assert captured["path"] == "/v1/embeddings"
    assert captured["json"]["model"] == "voyage-4-nano"
    assert captured["json"]["input"] == [DOC_PROMPT + "전고체 배터리 초록"]


async def test_embed_query_prepends_query_prompt() -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["json"] = json.loads(request.content)
        return embedding_response([0.3])

    result = await make_client(handler, query_prompt=QUERY_PROMPT).embed_query("고체 전해질 이차전지")

    assert result == [0.3]
    assert captured["json"]["input"] == [QUERY_PROMPT + "고체 전해질 이차전지"]


async def test_empty_prompts_send_raw_text() -> None:
    """기본값(빈 prompt)에서는 prefix 없이 원문을 그대로 임베딩한다."""
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["json"] = json.loads(request.content)
        return embedding_response([0.4])

    await make_client(handler).embed_query("배터리")

    assert captured["json"]["input"] == ["배터리"]


async def test_server_error_raises_embedding_unavailable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500)

    with pytest.raises(EmbeddingUnavailable):
        await make_client(handler).embed_query("아무거나")


async def test_http_error_logs_response_body(caplog: pytest.LogCaptureFixture) -> None:
    """vLLM이 4xx로 거부한 사유(응답 본문)가 서버 로그에 남아야 진단할 수 있다."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": {"message": "Out of range float values are not JSON compliant: nan"}})

    with caplog.at_level("ERROR", logger="app.embeddings"), pytest.raises(EmbeddingUnavailable):
        await make_client(handler).embed_query("아무거나")

    assert "not JSON compliant: nan" in caplog.text


async def test_connection_error_raises_embedding_unavailable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    with pytest.raises(EmbeddingUnavailable):
        await make_client(handler).embed_document("아무거나")


async def test_malformed_response_raises_embedding_unavailable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": []})

    with pytest.raises(EmbeddingUnavailable):
        await make_client(handler).embed_query("아무거나")
