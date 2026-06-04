"""논문 색인/조회/검색 로직."""

import uuid
from typing import Any

from opensearchpy import AsyncOpenSearch
from opensearchpy.exceptions import ConflictError, NotFoundError

from app.embeddings import EmbeddingClient
from app.papers import kipris, query_builder
from app.papers.exceptions import PaperAlreadyExists, PaperNotFound
from app.papers.index import HYBRID_PIPELINE_ID
from app.papers.schemas import PaperContent, PaperCreate, PaperResponse, PaperSearchResult, PaperUpdate, SearchResponse


_SOURCE_WITHOUT_EMBEDDING = {"excludes": ["embedding"]}


async def add_paper(
    opensearch: AsyncOpenSearch,
    embeddings: EmbeddingClient,
    index: str,
    paper: PaperCreate,
) -> PaperResponse:
    """논문을 임베딩과 함께 색인한다. id가 없으면 UUID v4를 생성하고, 중복이면 409."""
    paper_id = paper.id if paper.id is not None else str(uuid.uuid4())
    document = await _build_document(embeddings, paper)
    try:
        await opensearch.create(index=index, id=paper_id, body=document, refresh=True)
    except ConflictError as exc:
        raise PaperAlreadyExists() from exc
    return PaperResponse(id=paper_id, **paper.model_dump(exclude={"id"}))


async def update_paper(
    opensearch: AsyncOpenSearch,
    embeddings: EmbeddingClient,
    index: str,
    paper_id: str,
    paper: PaperUpdate,
) -> PaperResponse:
    """논문 전체를 교체한다 (제목/초록 변경에 맞춰 임베딩 재계산). 없으면 404."""
    document = await _build_document(embeddings, paper)
    try:
        await opensearch.update(index=index, id=paper_id, body={"doc": document}, refresh=True)
    except NotFoundError as exc:
        raise PaperNotFound() from exc
    return PaperResponse(id=paper_id, **paper.model_dump())


async def delete_paper(opensearch: AsyncOpenSearch, index: str, paper_id: str) -> None:
    """논문을 삭제한다. 없으면 404."""
    try:
        await opensearch.delete(index=index, id=paper_id, refresh=True)
    except NotFoundError as exc:
        raise PaperNotFound() from exc


async def _build_document(embeddings: EmbeddingClient, paper: PaperContent) -> dict[str, Any]:
    """본문 + 문서 임베딩으로 색인 문서를 만든다 (id는 문서 메타데이터라 본문에서 제외)."""
    embedding = await embeddings.embed_document(f"{paper.title}\n{paper.abstract}")
    return {**paper.model_dump(exclude={"id"}), "embedding": embedding}


async def get_paper(opensearch: AsyncOpenSearch, index: str, paper_id: str) -> PaperResponse:
    try:
        response = await opensearch.get(index=index, id=paper_id)
    except NotFoundError as exc:
        raise PaperNotFound() from exc
    # _source의 embedding 필드는 PaperResponse에 없으므로 Pydantic이 무시한다.
    return PaperResponse(id=response["_id"], **response["_source"])


async def search_expression(opensearch: AsyncOpenSearch, index: str, expression: str, limit: int) -> SearchResponse:
    """KIPRIS 검색식으로 제목+초록을 검색한다. total은 정확한 개수다."""
    query = query_builder.build_query(kipris.parse(expression))
    body = {
        "size": limit,
        "_source": _SOURCE_WITHOUT_EMBEDDING,
        "track_total_hits": True,
        "query": query,
    }
    response = await opensearch.search(index=index, body=body)
    return _to_search_response(response)


async def count_papers(opensearch: AsyncOpenSearch, index: str, expression: str) -> int:
    """KIPRIS 검색식 조건을 만족하는 논문 개수를 반환한다."""
    query = query_builder.build_query(kipris.parse(expression))
    response = await opensearch.count(index=index, body={"query": query})
    return response["count"]


async def search_semantic(
    opensearch: AsyncOpenSearch,
    embeddings: EmbeddingClient,
    index: str,
    query: str,
    limit: int,
) -> SearchResponse:
    """발명 내용을 임베딩하여 kNN 벡터 검색한다. total은 상위 k개 기준이다."""
    embedding = await embeddings.embed_query(query)
    body = {
        "size": limit,
        "_source": _SOURCE_WITHOUT_EMBEDDING,
        "query": {"knn": {"embedding": {"vector": embedding, "k": limit}}},
    }
    response = await opensearch.search(index=index, body=body)
    return _to_search_response(response, with_similarity=True)


async def search_hybrid(
    opensearch: AsyncOpenSearch,
    embeddings: EmbeddingClient,
    index: str,
    query: str,
    limit: int,
    expression: str | None = None,
) -> SearchResponse:
    """BM25(multi_match)와 벡터 점수를 정규화 파이프라인으로 융합해 검색한다.

    expression이 주어지면 검색식 조건을 양쪽 서브쿼리의 필터로 적용한다
    (점수 영향 없음 — 스펙 §7.1).
    """
    embedding = await embeddings.embed_query(query)
    bm25_query: dict[str, Any] = {"multi_match": {"query": query, "fields": list(query_builder.SEARCH_FIELDS)}}
    knn_inner: dict[str, Any] = {"vector": embedding, "k": limit}
    if expression is not None:
        filter_query = query_builder.build_query(kipris.parse(expression))
        # OpenSearch DSL: bool.filter는 배열, knn.filter는 단일 쿼리 객체를 받는다 (의도된 비대칭).
        bm25_query = {"bool": {"must": [bm25_query], "filter": [filter_query]}}
        knn_inner = {**knn_inner, "filter": filter_query}
    body = {
        "size": limit,
        "_source": _SOURCE_WITHOUT_EMBEDDING,
        "track_total_hits": True,
        "query": {"hybrid": {"queries": [bm25_query, {"knn": {"embedding": knn_inner}}]}},
    }
    response = await opensearch.search(index=index, body=body, params={"search_pipeline": HYBRID_PIPELINE_ID})
    return _to_search_response(response)


def _cosine_from_score(score: float) -> float:
    """OpenSearch innerproduct knn _score를 코사인 유사도로 역산한다.

    L2 정규화 임베딩이라 내적 = 코사인. OpenSearch 변환:
    내적 ≥ 0 → score = 내적 + 1, 내적 < 0 → score = 1 / (1 - 내적).
    """
    if score >= 1.0:
        return score - 1.0
    return 1.0 - 1.0 / score


def _to_search_response(response: dict, *, with_similarity: bool = False) -> SearchResponse:
    hits = response["hits"]
    papers = [
        PaperSearchResult(
            id=hit["_id"],
            score=hit["_score"],
            similarity=_cosine_from_score(hit["_score"]) if with_similarity else None,
            **hit["_source"],
        )
        for hit in hits["hits"]
    ]
    return SearchResponse(total=hits["total"]["value"], papers=papers)
