import pytest
from opensearchpy.exceptions import ConnectionError as OpenSearchConnectionError

from app.embeddings import EmbeddingUnavailable
from app.main import app
from app.papers.dependencies import get_embeddings, get_opensearch
from tests.papers.conftest import EMBEDDING_DIMENSION, SAMPLE_HIT, hits_response


async def test_expression_search_returns_total_and_papers(client, fake_opensearch) -> None:
    fake_opensearch.search_response = hits_response(42, [SAMPLE_HIT])

    response = await client.post("/papers/search/expression", json={"expression": "배터리*전해질"})

    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 42
    assert body["papers"] == [
        {
            "id": "paper-1",
            "title": "전고체 배터리 전해질",
            "authors": ["김철수"],
            "abstract": "황화물계 고체 전해질 연구",
            "score": 1.5,
            "similarity": None,
        }
    ]


async def test_expression_search_builds_bool_query(client, fake_opensearch) -> None:
    await client.post("/papers/search/expression", json={"expression": "배터리*!엔진", "limit": 5})

    body = fake_opensearch.last_search["body"]
    assert body["size"] == 5
    assert body["track_total_hits"] is True
    assert body["_source"] == {"excludes": ["embedding"]}
    assert body["query"] == {
        "bool": {
            "must": [{"multi_match": {"query": "배터리", "fields": ["title", "abstract"]}}],
            "must_not": [{"multi_match": {"query": "엔진", "fields": ["title", "abstract"]}}],
        }
    }


async def test_expression_search_invalid_expression_returns_400(client, fake_opensearch) -> None:
    response = await client.post("/papers/search/expression", json={"expression": "!엔진"})

    assert response.status_code == 400
    assert "AND(*)와 함께" in response.json()["detail"]


async def test_expression_search_rejects_limit_over_100(client, fake_opensearch) -> None:
    response = await client.post("/papers/search/expression", json={"expression": "배터리", "limit": 101})

    assert response.status_code == 422


async def test_count_returns_total_only(client, fake_opensearch) -> None:
    fake_opensearch.count_response = {"count": 7}

    response = await client.post("/papers/count", json={"expression": "배터리+이차전지"})

    assert response.status_code == 200
    assert response.json() == {"total": 7}
    assert fake_opensearch.last_count_body == {
        "query": {
            "bool": {
                "should": [
                    {"multi_match": {"query": "배터리", "fields": ["title", "abstract"]}},
                    {"multi_match": {"query": "이차전지", "fields": ["title", "abstract"]}},
                ],
                "minimum_should_match": 1,
            }
        }
    }


async def test_count_invalid_expression_returns_400(client, fake_opensearch) -> None:
    response = await client.post("/papers/count", json={"expression": "자동차^2각도"})

    assert response.status_code == 400


async def test_semantic_search_uses_query_embedding(client, fake_opensearch, fake_embeddings) -> None:
    fake_opensearch.search_response = hits_response(1, [SAMPLE_HIT])

    response = await client.post("/papers/search/semantic", json={"query": "고체 전해질 이차전지", "limit": 3})

    assert response.status_code == 200
    assert response.json()["total"] == 1
    body = fake_opensearch.last_search["body"]
    assert body["size"] == 3
    assert body["query"] == {"knn": {"embedding": {"vector": [0.2] * EMBEDDING_DIMENSION, "k": 3}}}


async def test_semantic_search_includes_cosine_similarity(client, fake_opensearch, fake_embeddings) -> None:
    hit = {**SAMPLE_HIT, "_score": 1.42}  # innerproduct: score-1 = cosine
    fake_opensearch.search_response = hits_response(1, [hit])

    response = await client.post("/papers/search/semantic", json={"query": "이차전지"})

    paper = response.json()["papers"][0]
    assert paper["score"] == 1.42
    assert paper["similarity"] == pytest.approx(0.42)


async def test_semantic_similarity_for_negative_inner_product(client, fake_opensearch, fake_embeddings) -> None:
    hit = {**SAMPLE_HIT, "_score": 0.5}  # score<1 → cos = 1 - 1/score = -1.0
    fake_opensearch.search_response = hits_response(1, [hit])

    response = await client.post("/papers/search/semantic", json={"query": "이차전지"})

    assert response.json()["papers"][0]["similarity"] == pytest.approx(-1.0)


async def test_expression_search_has_null_similarity(client, fake_opensearch) -> None:
    fake_opensearch.search_response = hits_response(1, [SAMPLE_HIT])

    response = await client.post("/papers/search/expression", json={"expression": "배터리"})

    assert response.json()["papers"][0]["similarity"] is None


async def test_semantic_search_rejects_blank_query(client, fake_opensearch, fake_embeddings) -> None:
    response = await client.post("/papers/search/semantic", json={"query": "   "})

    assert response.status_code == 422


async def test_semantic_search_embedding_down_returns_503(client, fake_opensearch) -> None:
    class DownEmbeddingClient:
        async def embed_query(self, text: str) -> list[float]:
            raise EmbeddingUnavailable()

    app.dependency_overrides[get_embeddings] = DownEmbeddingClient
    try:
        response = await client.post("/papers/search/semantic", json={"query": "이차전지"})
    finally:
        app.dependency_overrides.pop(get_embeddings, None)

    assert response.status_code == 503
    assert response.json() == {"detail": "임베딩 서비스를 일시적으로 사용할 수 없습니다"}


async def test_hybrid_search_combines_bm25_and_knn(client, fake_opensearch, fake_embeddings) -> None:
    fake_opensearch.search_response = hits_response(3, [SAMPLE_HIT])

    response = await client.post("/papers/search/hybrid", json={"query": "고체 전해질 배터리", "limit": 2})

    assert response.status_code == 200
    assert response.json()["total"] == 3
    search = fake_opensearch.last_search
    assert search["params"] == {"search_pipeline": "papers-hybrid"}
    assert search["body"]["query"] == {
        "hybrid": {
            "queries": [
                {
                    "multi_match": {
                        "query": "고체 전해질 배터리",
                        "fields": ["title", "abstract"],
                    }
                },
                {"knn": {"embedding": {"vector": [0.2] * EMBEDDING_DIMENSION, "k": 2}}},
            ]
        }
    }


async def test_hybrid_search_with_expression_filters_both_subqueries(client, fake_opensearch, fake_embeddings) -> None:
    response = await client.post(
        "/papers/search/hybrid",
        json={"query": "고체 전해질 배터리", "expression": "배터리*!엔진", "limit": 2},
    )

    assert response.status_code == 200
    expected_filter = {
        "bool": {
            "must": [{"multi_match": {"query": "배터리", "fields": ["title", "abstract"]}}],
            "must_not": [{"multi_match": {"query": "엔진", "fields": ["title", "abstract"]}}],
        }
    }
    queries = fake_opensearch.last_search["body"]["query"]["hybrid"]["queries"]
    assert queries[0] == {
        "bool": {
            "must": [
                {
                    "multi_match": {
                        "query": "고체 전해질 배터리",
                        "fields": ["title", "abstract"],
                    }
                }
            ],
            "filter": [expected_filter],
        }
    }
    assert queries[1] == {
        "knn": {
            "embedding": {
                "vector": [0.2] * EMBEDDING_DIMENSION,
                "k": 2,
                "filter": expected_filter,
            }
        }
    }


async def test_hybrid_search_without_expression_keeps_plain_queries(client, fake_opensearch, fake_embeddings) -> None:
    await client.post("/papers/search/hybrid", json={"query": "고체 전해질 배터리", "limit": 2})

    queries = fake_opensearch.last_search["body"]["query"]["hybrid"]["queries"]
    assert queries[0] == {"multi_match": {"query": "고체 전해질 배터리", "fields": ["title", "abstract"]}}
    assert "filter" not in queries[1]["knn"]["embedding"]


async def test_hybrid_search_invalid_expression_returns_400(client, fake_opensearch, fake_embeddings) -> None:
    response = await client.post("/papers/search/hybrid", json={"query": "배터리", "expression": "!엔진"})

    assert response.status_code == 400


async def test_opensearch_down_returns_503(client) -> None:
    class DownOpenSearch:
        async def search(self, index: str, body: dict, params: dict | None = None) -> dict:
            raise OpenSearchConnectionError("N/A", "connection refused", Exception("boom"))

    app.dependency_overrides[get_opensearch] = DownOpenSearch
    try:
        response = await client.post("/papers/search/expression", json={"expression": "배터리"})
    finally:
        app.dependency_overrides.pop(get_opensearch, None)

    assert response.status_code == 503
    assert response.json() == {"detail": "검색 서비스를 일시적으로 사용할 수 없습니다"}
