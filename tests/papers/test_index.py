from app.papers.index import build_index_body, ensure_search_resources


def test_index_body_has_nori_analyzer_and_knn_vectors() -> None:
    body = build_index_body(dimension=2048)

    analyzer = body["settings"]["analysis"]["analyzer"]["korean"]
    assert analyzer["tokenizer"] == "nori_tokenizer"
    assert analyzer["filter"] == [
        "nori_part_of_speech",
        "nori_readingform",
        "lowercase",
        "stop",
        "stemmer",
    ]

    expected_knn = {
        "type": "knn_vector",
        "dimension": 2048,
        "method": {"name": "hnsw", "engine": "faiss", "space_type": "innerproduct"},
    }
    properties = body["mappings"]["properties"]
    assert properties["title_embedding"] == expected_knn
    assert properties["abstract_embedding"] == expected_knn
    assert "embedding" not in properties  # 합친 단일 임베딩은 더 이상 색인하지 않는다
    assert body["settings"]["index.knn"] is True
    assert properties["title"]["analyzer"] == "korean"
    assert properties["abstract"]["analyzer"] == "korean"
    assert properties["authors"] == {"type": "keyword"}
    # url은 다운로드 메타데이터로 저장만 하고 검색 인덱싱은 하지 않는다.
    assert properties["url"] == {"type": "keyword", "index": False}


class FakeIndices:
    def __init__(self, exists: bool) -> None:
        self._exists = exists
        self.created: list[tuple[str, dict]] = []

    async def exists(self, index: str) -> bool:
        return self._exists

    async def create(self, index: str, body: dict) -> dict:
        self.created.append((index, body))
        return {"acknowledged": True}


class FakeOpenSearchAdmin:
    def __init__(self, index_exists: bool) -> None:
        self.indices = FakeIndices(index_exists)


async def test_ensure_creates_index_when_missing() -> None:
    client = FakeOpenSearchAdmin(index_exists=False)

    await ensure_search_resources(client, "papers", dimension=2048)

    assert client.indices.created == [("papers", build_index_body(2048))]


async def test_ensure_skips_existing_index() -> None:
    client = FakeOpenSearchAdmin(index_exists=True)

    await ensure_search_resources(client, "papers", dimension=2048)

    assert client.indices.created == []
