import uuid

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
    assert uuid.UUID(body["id"]).version == 4
    assert body["title"] == PAPER_PAYLOAD["title"]
    assert body["authors"] == PAPER_PAYLOAD["authors"]
    assert body["abstract"] == PAPER_PAYLOAD["abstract"]


async def test_add_paper_indexes_document_embedding(client, fake_opensearch, fake_embeddings) -> None:
    created = await client.post("/papers", json=PAPER_PAYLOAD)

    stored = fake_opensearch.documents[created.json()["id"]]
    assert stored["title_embedding"] == [0.1] * EMBEDDING_DIMENSION
    assert stored["abstract_embedding"] == [0.1] * EMBEDDING_DIMENSION
    assert stored["title"] == PAPER_PAYLOAD["title"]
    assert "id" not in stored  # 문서 본문에 id 필드를 중복 저장하지 않는다


async def test_add_paper_rejects_blank_title(client, fake_opensearch, fake_embeddings) -> None:
    response = await client.post("/papers", json={**PAPER_PAYLOAD, "title": "   "})

    assert response.status_code == 422


async def test_add_paper_omits_url_returns_null(client, fake_opensearch, fake_embeddings) -> None:
    response = await client.post("/papers", json=PAPER_PAYLOAD)

    assert response.status_code == 201
    assert response.json()["url"] is None


async def test_add_paper_stores_url_and_returns_it(client, fake_opensearch, fake_embeddings) -> None:
    url = "https://example.com/papers/original.pdf"

    created = await client.post("/papers", json={**PAPER_PAYLOAD, "url": url})

    assert created.status_code == 201
    assert created.json()["url"] == url
    # url은 색인 문서에 저장되지만 임베딩 대상은 아니다.
    stored = fake_opensearch.documents[created.json()["id"]]
    assert stored["url"] == url


async def test_add_paper_normalizes_blank_url_to_null(client, fake_opensearch, fake_embeddings) -> None:
    response = await client.post("/papers", json={**PAPER_PAYLOAD, "url": "   "})

    assert response.status_code == 201
    assert response.json()["url"] is None


async def test_add_paper_allows_empty_authors(client, fake_opensearch, fake_embeddings) -> None:
    response = await client.post("/papers", json={**PAPER_PAYLOAD, "authors": []})

    assert response.status_code == 201
    assert response.json()["authors"] == []


async def test_get_paper_returns_document(client, fake_opensearch, fake_embeddings) -> None:
    created = await client.post("/papers", json=PAPER_PAYLOAD)
    paper_id = created.json()["id"]

    response = await client.get(f"/papers/{paper_id}")

    assert response.status_code == 200
    assert response.json()["title"] == PAPER_PAYLOAD["title"]


async def test_get_unknown_paper_returns_404(client, fake_opensearch) -> None:
    response = await client.get(f"/papers/{uuid.uuid4()}")

    assert response.status_code == 404
    assert response.json() == {"detail": "논문을 찾을 수 없습니다"}


async def test_add_paper_with_explicit_id(client, fake_opensearch, fake_embeddings) -> None:
    paper_id = str(uuid.uuid4())

    response = await client.post("/papers", json={**PAPER_PAYLOAD, "id": paper_id})

    assert response.status_code == 201
    assert response.json()["id"] == paper_id
    assert paper_id in fake_opensearch.documents


async def test_add_paper_with_duplicate_id_returns_409(client, fake_opensearch, fake_embeddings) -> None:
    paper_id = str(uuid.uuid4())
    await client.post("/papers", json={**PAPER_PAYLOAD, "id": paper_id})

    response = await client.post("/papers", json={**PAPER_PAYLOAD, "id": paper_id})

    assert response.status_code == 409
    assert response.json() == {"detail": "이미 존재하는 논문 ID입니다"}


async def test_add_paper_with_custom_string_id(client, fake_opensearch, fake_embeddings) -> None:
    response = await client.post("/papers", json={**PAPER_PAYLOAD, "id": "KR-2026-001234"})

    assert response.status_code == 201
    assert response.json()["id"] == "KR-2026-001234"
    assert "KR-2026-001234" in fake_opensearch.documents


async def test_add_paper_rejects_blank_id(client, fake_opensearch, fake_embeddings) -> None:
    response = await client.post("/papers", json={**PAPER_PAYLOAD, "id": "   "})

    assert response.status_code == 422


UPDATED_PAYLOAD = {
    "title": "수정된 제목",
    "authors": ["박민수"],
    "abstract": "수정된 초록",
}


async def test_update_paper_replaces_document_and_reembeds(client, fake_opensearch, fake_embeddings) -> None:
    created = await client.post("/papers", json=PAPER_PAYLOAD)
    paper_id = created.json()["id"]

    response = await client.put(f"/papers/{paper_id}", json=UPDATED_PAYLOAD)

    assert response.status_code == 200
    assert response.json() == {"id": paper_id, **UPDATED_PAYLOAD, "url": None}
    stored = fake_opensearch.documents[paper_id]
    assert stored["title"] == UPDATED_PAYLOAD["title"]
    assert stored["title_embedding"] == [0.1] * EMBEDDING_DIMENSION  # 임베딩 재계산됨
    assert stored["abstract_embedding"] == [0.1] * EMBEDDING_DIMENSION


async def test_update_unknown_paper_returns_404(client, fake_opensearch, fake_embeddings) -> None:
    response = await client.put(f"/papers/{uuid.uuid4()}", json=UPDATED_PAYLOAD)

    assert response.status_code == 404


async def test_update_paper_rejects_blank_title(client, fake_opensearch, fake_embeddings) -> None:
    created = await client.post("/papers", json=PAPER_PAYLOAD)

    response = await client.put(f"/papers/{created.json()['id']}", json={**UPDATED_PAYLOAD, "title": "   "})

    assert response.status_code == 422


async def test_delete_paper_returns_204_and_removes_document(client, fake_opensearch, fake_embeddings) -> None:
    created = await client.post("/papers", json=PAPER_PAYLOAD)
    paper_id = created.json()["id"]

    response = await client.delete(f"/papers/{paper_id}")

    assert response.status_code == 204
    assert paper_id not in fake_opensearch.documents
    assert (await client.get(f"/papers/{paper_id}")).status_code == 404


async def test_delete_unknown_paper_returns_404(client, fake_opensearch) -> None:
    response = await client.delete(f"/papers/{uuid.uuid4()}")

    assert response.status_code == 404


async def test_custom_string_id_round_trip(client, fake_opensearch, fake_embeddings) -> None:
    """임의 문자열 id로 생성한 문서를 GET/PUT/DELETE 할 수 있다."""
    paper_id = "my-paper.v2"
    await client.post("/papers", json={**PAPER_PAYLOAD, "id": paper_id})

    assert (await client.get(f"/papers/{paper_id}")).status_code == 200

    updated = await client.put(f"/papers/{paper_id}", json=UPDATED_PAYLOAD)
    assert updated.status_code == 200
    assert updated.json()["id"] == paper_id

    assert (await client.delete(f"/papers/{paper_id}")).status_code == 204
    assert (await client.get(f"/papers/{paper_id}")).status_code == 404
