import pytest
from httpx import ASGITransport, AsyncClient
from opensearchpy.exceptions import ConnectionError as OpenSearchConnectionError
from opensearchpy.exceptions import RequestError

from app.embeddings import EmbeddingUnavailable
from app.main import app
from app.papers.dependencies import get_embeddings, get_opensearch
from tests.papers.conftest import EMBEDDING_DIMENSION, SAMPLE_HIT, hits_response


QUERY_VECTOR = [0.2] * EMBEDDING_DIMENSION


# --- 기본값 (field=both, ranking=hybrid) ---------------------------------


async def test_default_search_returns_total_and_papers(client, fake_opensearch, fake_embeddings) -> None:
    fake_opensearch.search_response = hits_response(42, [SAMPLE_HIT])

    response = await client.post("/papers/search", json={"query": "배터리 전해질"})

    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 42
    assert body["papers"] == [
        {
            "id": "paper-1",
            "title": "전고체 배터리 전해질",
            "authors": ["김철수"],
            "abstract": "황화물계 고체 전해질 연구",
            "url": None,  # _source에 url이 없으면 None으로 노출
            "score": 1.5,
            "similarity": None,  # 하이브리드는 코사인이 아니므로 None
        }
    ]


async def test_default_search_builds_hybrid_query_and_pipeline(client, fake_opensearch, fake_embeddings) -> None:
    await client.post("/papers/search", json={"query": "고체 전해질", "limit": 2})

    body = fake_opensearch.last_search["body"]
    assert body["size"] == 2
    assert body["track_total_hits"] is True
    assert body["_source"] == {"excludes": ["title_embedding", "abstract_embedding"]}
    assert body["query"] == {
        "hybrid": {
            "queries": [
                {"multi_match": {"query": "고체 전해질", "fields": ["title^1.0", "abstract^1.0"]}},
                {
                    "bool": {
                        "should": [
                            {"knn": {"title_embedding": {"vector": QUERY_VECTOR, "k": 2, "boost": 1.0}}},
                            {"knn": {"abstract_embedding": {"vector": QUERY_VECTOR, "k": 2, "boost": 1.0}}},
                        ]
                    }
                },
            ]
        }
    }
    assert body["search_pipeline"] == {
        "phase_results_processors": [
            {
                "normalization-processor": {
                    "normalization": {"technique": "min_max"},
                    "combination": {"technique": "arithmetic_mean", "parameters": {"weights": [0.5, 0.5]}},
                }
            }
        ]
    }


async def test_hybrid_method_boost_normalizes_weights(client, fake_opensearch, fake_embeddings) -> None:
    await client.post("/papers/search", json={"query": "배터리", "boost": {"bm25": 3, "vector": 1}})

    weights = fake_opensearch.last_search["body"]["search_pipeline"]["phase_results_processors"][0][
        "normalization-processor"
    ]["combination"]["parameters"]["weights"]
    assert weights == [0.75, 0.25]


# --- BM25 -----------------------------------------------------------------


async def test_bm25_search_builds_multi_match(client, fake_opensearch, fake_embeddings) -> None:
    fake_opensearch.search_response = hits_response(7, [SAMPLE_HIT])

    response = await client.post("/papers/search", json={"query": "배터리", "ranking": "bm25", "limit": 5})

    assert response.status_code == 200
    assert response.json()["total"] == 7
    body = fake_opensearch.last_search["body"]
    assert body["size"] == 5
    assert body["track_total_hits"] is True
    assert body["query"] == {"multi_match": {"query": "배터리", "fields": ["title^1.0", "abstract^1.0"]}}
    assert "search_pipeline" not in body


async def test_bm25_field_selection_and_boost(client, fake_opensearch, fake_embeddings) -> None:
    await client.post(
        "/papers/search",
        json={"query": "배터리", "ranking": "bm25", "field": "title", "boost": {"title": 2}},
    )

    body = fake_opensearch.last_search["body"]
    assert body["query"] == {"multi_match": {"query": "배터리", "fields": ["title^2.0"]}}


async def test_bm25_does_not_call_embeddings(client, fake_opensearch) -> None:
    """BM25는 임베딩이 불필요하므로 임베딩 서비스가 죽어 있어도 동작한다."""

    class DownEmbeddingClient:
        async def embed_query(self, text: str) -> list[float]:
            raise EmbeddingUnavailable()

    fake_opensearch.search_response = hits_response(1, [SAMPLE_HIT])
    app.dependency_overrides[get_embeddings] = DownEmbeddingClient
    try:
        response = await client.post("/papers/search", json={"query": "배터리", "ranking": "bm25"})
    finally:
        app.dependency_overrides.pop(get_embeddings, None)

    assert response.status_code == 200


# --- 벡터 ------------------------------------------------------------------


async def test_vector_search_single_field_uses_field_embedding(client, fake_opensearch, fake_embeddings) -> None:
    fake_opensearch.search_response = hits_response(1, [SAMPLE_HIT])

    response = await client.post(
        "/papers/search", json={"query": "고체 전해질", "ranking": "vector", "field": "title", "limit": 3}
    )

    assert response.status_code == 200
    body = fake_opensearch.last_search["body"]
    assert body["size"] == 3
    assert "track_total_hits" not in body  # 벡터는 상위 k개 기준
    assert body["query"] == {"knn": {"title_embedding": {"vector": QUERY_VECTOR, "k": 3}}}


async def test_vector_search_abstract_field(client, fake_opensearch, fake_embeddings) -> None:
    await client.post("/papers/search", json={"query": "전해질", "ranking": "vector", "field": "abstract"})

    body = fake_opensearch.last_search["body"]
    assert body["query"] == {"knn": {"abstract_embedding": {"vector": QUERY_VECTOR, "k": 10}}}


async def test_vector_search_both_fields_combines_knn(client, fake_opensearch, fake_embeddings) -> None:
    await client.post(
        "/papers/search",
        json={"query": "전해질", "ranking": "vector", "field": "both", "boost": {"title": 2, "abstract": 1}},
    )

    body = fake_opensearch.last_search["body"]
    assert body["query"] == {
        "bool": {
            "should": [
                {"knn": {"title_embedding": {"vector": QUERY_VECTOR, "k": 10, "boost": 2.0}}},
                {"knn": {"abstract_embedding": {"vector": QUERY_VECTOR, "k": 10, "boost": 1.0}}},
            ]
        }
    }


async def test_vector_single_field_includes_cosine_similarity(client, fake_opensearch, fake_embeddings) -> None:
    hit = {**SAMPLE_HIT, "_score": 1.42}  # innerproduct: score-1 = cosine
    fake_opensearch.search_response = hits_response(1, [hit])

    response = await client.post("/papers/search", json={"query": "전해질", "ranking": "vector", "field": "title"})

    paper = response.json()["papers"][0]
    assert paper["score"] == 1.42
    assert paper["similarity"] == pytest.approx(0.42)


async def test_vector_similarity_for_negative_inner_product(client, fake_opensearch, fake_embeddings) -> None:
    hit = {**SAMPLE_HIT, "_score": 0.5}  # score<1 → cos = 1 - 1/score = -1.0
    fake_opensearch.search_response = hits_response(1, [hit])

    response = await client.post("/papers/search", json={"query": "전해질", "ranking": "vector", "field": "abstract"})

    assert response.json()["papers"][0]["similarity"] == pytest.approx(-1.0)


async def test_vector_both_fields_has_null_similarity(client, fake_opensearch, fake_embeddings) -> None:
    fake_opensearch.search_response = hits_response(1, [SAMPLE_HIT])

    response = await client.post("/papers/search", json={"query": "전해질", "ranking": "vector", "field": "both"})

    assert response.json()["papers"][0]["similarity"] is None


# --- 검증/오류 -------------------------------------------------------------


async def test_search_rejects_blank_query(client, fake_opensearch, fake_embeddings) -> None:
    response = await client.post("/papers/search", json={"query": "   "})

    assert response.status_code == 422


async def test_search_rejects_unknown_ranking(client, fake_opensearch, fake_embeddings) -> None:
    response = await client.post("/papers/search", json={"query": "배터리", "ranking": "magic"})

    assert response.status_code == 422


async def test_search_rejects_unknown_field(client, fake_opensearch, fake_embeddings) -> None:
    response = await client.post("/papers/search", json={"query": "배터리", "field": "keywords"})

    assert response.status_code == 422


async def test_search_rejects_limit_over_100(client, fake_opensearch, fake_embeddings) -> None:
    response = await client.post("/papers/search", json={"query": "배터리", "limit": 101})

    assert response.status_code == 422


async def test_removed_endpoints_are_gone(client, fake_opensearch) -> None:
    # 404(경로 없음) 또는 405(메서드 불가 — /papers/{id} 경로와 충돌)면 엔드포인트가 제거된 것.
    for path in ("/papers/search/expression", "/papers/search/semantic", "/papers/search/hybrid", "/papers/count"):
        response = await client.post(path, json={"query": "배터리", "expression": "배터리"})
        assert response.status_code in (404, 405), path


async def test_embedding_down_returns_503(client, fake_opensearch) -> None:
    class DownEmbeddingClient:
        async def embed_query(self, text: str) -> list[float]:
            raise EmbeddingUnavailable()

    app.dependency_overrides[get_embeddings] = DownEmbeddingClient
    try:
        response = await client.post("/papers/search", json={"query": "이차전지", "ranking": "vector"})
    finally:
        app.dependency_overrides.pop(get_embeddings, None)

    assert response.status_code == 503
    assert response.json() == {"detail": "임베딩 서비스를 일시적으로 사용할 수 없습니다"}


async def test_opensearch_down_returns_503(client, fake_embeddings) -> None:
    class DownOpenSearch:
        async def search(self, index: str, body: dict, params: dict | None = None) -> dict:
            raise OpenSearchConnectionError("N/A", "connection refused", Exception("boom"))

    app.dependency_overrides[get_opensearch] = DownOpenSearch
    try:
        response = await client.post("/papers/search", json={"query": "배터리", "ranking": "bm25"})
    finally:
        app.dependency_overrides.pop(get_opensearch, None)

    assert response.status_code == 503
    assert response.json() == {"detail": "검색 서비스를 일시적으로 사용할 수 없습니다"}


async def test_opensearch_request_error_returns_502(client, fake_embeddings) -> None:
    """잘못된 쿼리/매핑 등 OpenSearch 요청 오류는 502 JSON으로 매핑된다."""

    class BadQueryOpenSearch:
        async def search(self, index: str, body: dict, params: dict | None = None) -> dict:
            raise RequestError(400, "search_phase_execution_exception", {"reason": "not knn_vector type"})

    app.dependency_overrides[get_opensearch] = BadQueryOpenSearch
    try:
        response = await client.post("/papers/search", json={"query": "배터리", "ranking": "bm25"})
    finally:
        app.dependency_overrides.pop(get_opensearch, None)

    assert response.status_code == 502
    assert response.json() == {"detail": "검색 엔진이 요청을 처리하지 못했습니다"}


async def test_unexpected_error_returns_json_500(fake_embeddings) -> None:
    """미처리 예외도 plain text가 아닌 일관된 JSON 500으로 반환된다."""

    class BoomOpenSearch:
        async def search(self, index: str, body: dict, params: dict | None = None) -> dict:
            raise RuntimeError("boom")

    app.dependency_overrides[get_opensearch] = BoomOpenSearch
    # raise_app_exceptions=False: 500 핸들러가 응답을 만든 뒤 ServerErrorMiddleware가 재던지는
    # 예외를 테스트로 전파시키지 않고 실제 응답을 받는다.
    transport = ASGITransport(app=app, raise_app_exceptions=False)
    try:
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            response = await ac.post("/papers/search", json={"query": "배터리", "ranking": "bm25"})
    finally:
        app.dependency_overrides.pop(get_opensearch, None)

    assert response.status_code == 500
    assert response.json() == {"detail": "내부 서버 오류가 발생했습니다"}
