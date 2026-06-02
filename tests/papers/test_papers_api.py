from tests.papers.conftest import EMBEDDING_DIMENSION


PAPER_PAYLOAD = {
    "title": "전고체 배터리 전해질",
    "authors": ["김철수", "이영희"],
    "abstract": "황화물계 고체 전해질의 이온 전도도를 다룬다",
}


async def test_add_paper_returns_201_with_paper(client, fake_opensearch, fake_embeddings) -> None:
    response = await client.post("/papers", json=PAPER_PAYLOAD)

    assert response.status_code == 201
    body = response.json()
    assert body["id"] == "paper-1"
    assert body["title"] == PAPER_PAYLOAD["title"]
    assert body["authors"] == PAPER_PAYLOAD["authors"]
    assert body["abstract"] == PAPER_PAYLOAD["abstract"]


async def test_add_paper_indexes_document_embedding(client, fake_opensearch, fake_embeddings) -> None:
    await client.post("/papers", json=PAPER_PAYLOAD)

    stored = fake_opensearch.documents["paper-1"]
    assert stored["embedding"] == [0.1] * EMBEDDING_DIMENSION
    assert stored["title"] == PAPER_PAYLOAD["title"]


async def test_add_paper_rejects_blank_title(client, fake_opensearch, fake_embeddings) -> None:
    response = await client.post("/papers", json={**PAPER_PAYLOAD, "title": "   "})

    assert response.status_code == 422


async def test_add_paper_rejects_empty_authors(client, fake_opensearch, fake_embeddings) -> None:
    response = await client.post("/papers", json={**PAPER_PAYLOAD, "authors": []})

    assert response.status_code == 422


async def test_get_paper_returns_document(client, fake_opensearch, fake_embeddings) -> None:
    created = await client.post("/papers", json=PAPER_PAYLOAD)
    paper_id = created.json()["id"]

    response = await client.get(f"/papers/{paper_id}")

    assert response.status_code == 200
    assert response.json()["title"] == PAPER_PAYLOAD["title"]


async def test_get_unknown_paper_returns_404(client, fake_opensearch) -> None:
    response = await client.get("/papers/no-such-id")

    assert response.status_code == 404
    assert response.json() == {"detail": "논문을 찾을 수 없습니다"}
