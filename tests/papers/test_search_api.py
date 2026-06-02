from tests.papers.conftest import SAMPLE_HIT, hits_response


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
