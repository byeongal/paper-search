"""논문 색인/조회/검색 로직."""

import uuid
from typing import Any

from opensearchpy import AsyncOpenSearch
from opensearchpy.exceptions import ConflictError, NotFoundError

from app.embeddings import EmbeddingClient
from app.papers.exceptions import PaperAlreadyExists, PaperNotFound
from app.papers.schemas import (
    PaperContent,
    PaperCreate,
    PaperResponse,
    PaperSearchResult,
    PaperUpdate,
    RankingMode,
    SearchBoost,
    SearchFieldOption,
    SearchRequest,
    SearchResponse,
)


_SOURCE_WITHOUT_EMBEDDING = {"excludes": ["title_embedding", "abstract_embedding"]}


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
    """본문 + 제목/초록 임베딩으로 색인 문서를 만든다.

    필드별 가중치/필드 선택을 벡터 검색에도 적용하기 위해 제목·초록을 분리 색인한다
    (id는 문서 메타데이터라 본문에서 제외).
    """
    title_embedding = await embeddings.embed_document(paper.title)
    abstract_embedding = await embeddings.embed_document(paper.abstract)
    return {
        **paper.model_dump(exclude={"id"}),
        "title_embedding": title_embedding,
        "abstract_embedding": abstract_embedding,
    }


async def get_paper(opensearch: AsyncOpenSearch, index: str, paper_id: str) -> PaperResponse:
    try:
        response = await opensearch.get(index=index, id=paper_id)
    except NotFoundError as exc:
        raise PaperNotFound() from exc
    # _source의 임베딩 필드는 PaperResponse에 없으므로 Pydantic이 무시한다.
    return PaperResponse(id=response["_id"], **response["_source"])


async def search(
    opensearch: AsyncOpenSearch,
    embeddings: EmbeddingClient,
    index: str,
    request: SearchRequest,
) -> SearchResponse:
    """필드 선택·랭킹 방식·가중치에 따라 검색한다."""
    if request.ranking is RankingMode.BM25:
        return await _search_bm25(opensearch, index, request)
    if request.ranking is RankingMode.VECTOR:
        return await _search_vector(opensearch, embeddings, index, request)
    return await _search_hybrid(opensearch, embeddings, index, request)


async def _search_bm25(opensearch: AsyncOpenSearch, index: str, request: SearchRequest) -> SearchResponse:
    """BM25(multi_match) 어휘 검색. total은 정확한 개수다."""
    body = {
        "size": request.limit,
        "_source": _SOURCE_WITHOUT_EMBEDDING,
        "track_total_hits": True,
        "query": _build_bm25_query(request),
    }
    response = await opensearch.search(index=index, body=body)
    return _to_search_response(response)


async def _search_vector(
    opensearch: AsyncOpenSearch,
    embeddings: EmbeddingClient,
    index: str,
    request: SearchRequest,
) -> SearchResponse:
    """kNN 벡터 검색. total은 상위 k개 기준이다.

    단일 필드(title/abstract)면 점수가 단일 kNN 코사인이라 similarity를 채운다.
    both는 두 kNN의 가중 합이라 코사인이 아니므로 similarity는 None.
    """
    embedding = await embeddings.embed_query(request.query)
    body = {
        "size": request.limit,
        "_source": _SOURCE_WITHOUT_EMBEDDING,
        "query": _build_vector_query(embedding, request),
    }
    response = await opensearch.search(index=index, body=body)
    with_similarity = request.field is not SearchFieldOption.BOTH
    return _to_search_response(response, with_similarity=with_similarity)


async def _search_hybrid(
    opensearch: AsyncOpenSearch,
    embeddings: EmbeddingClient,
    index: str,
    request: SearchRequest,
) -> SearchResponse:
    """BM25와 벡터 점수를 검색 시점 인라인 파이프라인으로 정규화·융합한다."""
    embedding = await embeddings.embed_query(request.query)
    body = {
        "size": request.limit,
        "_source": _SOURCE_WITHOUT_EMBEDDING,
        "track_total_hits": True,
        "query": {"hybrid": {"queries": [_build_bm25_query(request), _build_vector_query(embedding, request)]}},
        "search_pipeline": _inline_hybrid_pipeline(_normalized_method_weights(request.boost)),
    }
    response = await opensearch.search(index=index, body=body)
    return _to_search_response(response)


def _fields_with_boost(field: SearchFieldOption, boost: SearchBoost) -> list[str]:
    """선택된 BM25 검색 필드에 `^가중치`를 붙여 반환한다."""
    title = f"title^{boost.title}"
    abstract = f"abstract^{boost.abstract}"
    if field is SearchFieldOption.TITLE:
        return [title]
    if field is SearchFieldOption.ABSTRACT:
        return [abstract]
    return [title, abstract]


def _build_bm25_query(request: SearchRequest) -> dict[str, Any]:
    return {"multi_match": {"query": request.query, "fields": _fields_with_boost(request.field, request.boost)}}


def _knn_clause(field_name: str, embedding: list[float], k: int, boost: float | None = None) -> dict[str, Any]:
    inner: dict[str, Any] = {"vector": embedding, "k": k}
    if boost is not None:
        inner = {**inner, "boost": boost}
    return {"knn": {field_name: inner}}


def _build_vector_query(embedding: list[float], request: SearchRequest) -> dict[str, Any]:
    """필드 선택에 따라 kNN 쿼리를 만든다. both는 두 임베딩을 필드 가중치로 합산한다."""
    field, boost, k = request.field, request.boost, request.limit
    if field is SearchFieldOption.BOTH:
        return {
            "bool": {
                "should": [
                    _knn_clause("title_embedding", embedding, k, boost.title),
                    _knn_clause("abstract_embedding", embedding, k, boost.abstract),
                ]
            }
        }
    return _knn_clause(f"{field.value}_embedding", embedding, k)


def _normalized_method_weights(boost: SearchBoost) -> list[float]:
    """[bm25, vector] 가중치를 합=1로 정규화한다 (arithmetic_mean 규약)."""
    total = boost.bm25 + boost.vector
    if total <= 0:
        return [0.5, 0.5]
    return [boost.bm25 / total, boost.vector / total]


def _inline_hybrid_pipeline(weights: list[float]) -> dict[str, Any]:
    """검색 시점 인라인 search pipeline (min_max 정규화 + 가중 산술 평균)."""
    return {
        "phase_results_processors": [
            {
                "normalization-processor": {
                    "normalization": {"technique": "min_max"},
                    "combination": {"technique": "arithmetic_mean", "parameters": {"weights": weights}},
                }
            }
        ]
    }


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
