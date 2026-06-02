import pytest
from opensearchpy.exceptions import ConflictError, NotFoundError

from app.main import app
from app.papers.dependencies import get_embeddings, get_opensearch


EMBEDDING_DIMENSION = 4

SAMPLE_HIT = {
    "_id": "paper-1",
    "_score": 1.5,
    "_source": {
        "title": "전고체 배터리 전해질",
        "authors": ["김철수"],
        "abstract": "황화물계 고체 전해질 연구",
    },
}


def hits_response(total: int, hits: list[dict]) -> dict:
    return {"hits": {"total": {"value": total, "relation": "eq"}, "hits": hits}}


class FakeEmbeddingClient:
    """고정 벡터를 반환하는 임베딩 클라이언트 fake."""

    async def embed_document(self, text: str) -> list[float]:
        return [0.1] * EMBEDDING_DIMENSION

    async def embed_query(self, text: str) -> list[float]:
        return [0.2] * EMBEDDING_DIMENSION


class FakeOpenSearch:
    """service가 사용하는 메서드(index/get/search/count)만 흉내 내는 fake.

    검색/카운트 응답은 테스트가 직접 설정하고, 마지막 요청 본문을 기록해
    쿼리 생성이 올바른지 검증할 수 있게 한다.
    """

    def __init__(self) -> None:
        self.documents: dict[str, dict] = {}
        self.search_response: dict = hits_response(0, [])
        self.count_response: dict = {"count": 0}
        self.last_search: dict | None = None
        self.last_count_body: dict | None = None

    async def create(self, index: str, id: str, body: dict, refresh: bool = False) -> dict:
        if id in self.documents:
            raise ConflictError(409, "version_conflict_engine_exception", {})
        self.documents[id] = body
        return {"_id": id, "result": "created"}

    async def update(self, index: str, id: str, body: dict, refresh: bool = False) -> dict:
        if id not in self.documents:
            raise NotFoundError(404, "document_missing_exception", {})
        self.documents[id] = {**self.documents[id], **body["doc"]}
        return {"_id": id, "result": "updated"}

    async def delete(self, index: str, id: str, refresh: bool = False) -> dict:
        if id not in self.documents:
            raise NotFoundError(404, "not_found", {})
        del self.documents[id]
        return {"_id": id, "result": "deleted"}

    async def get(self, index: str, id: str) -> dict:
        if id not in self.documents:
            raise NotFoundError(404, "not_found", {})
        return {"_id": id, "_source": self.documents[id]}

    async def search(self, index: str, body: dict, params: dict | None = None) -> dict:
        self.last_search = {"index": index, "body": body, "params": params}
        return self.search_response

    async def count(self, index: str, body: dict) -> dict:
        self.last_count_body = body
        return self.count_response


@pytest.fixture
def fake_opensearch():
    fake = FakeOpenSearch()
    app.dependency_overrides[get_opensearch] = lambda: fake
    yield fake
    app.dependency_overrides.pop(get_opensearch, None)


@pytest.fixture
def fake_embeddings():
    fake = FakeEmbeddingClient()
    app.dependency_overrides[get_embeddings] = lambda: fake
    yield fake
    app.dependency_overrides.pop(get_embeddings, None)
