from app.papers.index import (
    HYBRID_PIPELINE_BODY,
    HYBRID_PIPELINE_ID,
    build_index_body,
    ensure_search_resources,
)


def test_index_body_has_nori_analyzer_and_knn_vector() -> None:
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

    embedding = body["mappings"]["properties"]["embedding"]
    assert embedding == {
        "type": "knn_vector",
        "dimension": 2048,
        "method": {"name": "hnsw", "engine": "faiss", "space_type": "innerproduct"},
    }
    assert body["settings"]["index.knn"] is True
    assert body["mappings"]["properties"]["title"]["analyzer"] == "korean"
    assert body["mappings"]["properties"]["abstract"]["analyzer"] == "korean"
    assert body["mappings"]["properties"]["authors"] == {"type": "keyword"}


def test_hybrid_pipeline_normalizes_and_averages() -> None:
    processor = HYBRID_PIPELINE_BODY["phase_results_processors"][0]["normalization-processor"]

    assert processor["normalization"] == {"technique": "min_max"}
    assert processor["combination"]["technique"] == "arithmetic_mean"
    assert processor["combination"]["parameters"]["weights"] == [0.5, 0.5]


class FakeIndices:
    def __init__(self, exists: bool) -> None:
        self._exists = exists
        self.created: list[tuple[str, dict]] = []

    async def exists(self, index: str) -> bool:
        return self._exists

    async def create(self, index: str, body: dict) -> dict:
        self.created.append((index, body))
        return {"acknowledged": True}


class FakeSearchPipeline:
    def __init__(self) -> None:
        self.put_calls: list[tuple[str, dict]] = []

    async def put(self, id: str, body: dict) -> dict:
        self.put_calls.append((id, body))
        return {"acknowledged": True}


class FakeOpenSearchAdmin:
    def __init__(self, index_exists: bool) -> None:
        self.indices = FakeIndices(index_exists)
        self.search_pipeline = FakeSearchPipeline()


async def test_ensure_creates_index_when_missing() -> None:
    client = FakeOpenSearchAdmin(index_exists=False)

    await ensure_search_resources(client, "papers", dimension=2048)

    assert client.indices.created == [("papers", build_index_body(2048))]
    assert client.search_pipeline.put_calls == [(HYBRID_PIPELINE_ID, HYBRID_PIPELINE_BODY)]


async def test_ensure_skips_existing_index() -> None:
    client = FakeOpenSearchAdmin(index_exists=True)

    await ensure_search_resources(client, "papers", dimension=2048)

    assert client.indices.created == []
    assert client.search_pipeline.put_calls == [(HYBRID_PIPELINE_ID, HYBRID_PIPELINE_BODY)]
