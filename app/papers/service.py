"""논문 색인/조회/검색 로직."""

from opensearchpy import AsyncOpenSearch
from opensearchpy.exceptions import NotFoundError

from app.embeddings import EmbeddingClient
from app.papers.exceptions import PaperNotFound
from app.papers.schemas import PaperCreate, PaperResponse


async def add_paper(
    opensearch: AsyncOpenSearch,
    embeddings: EmbeddingClient,
    index: str,
    paper: PaperCreate,
) -> PaperResponse:
    """논문을 임베딩과 함께 색인한다. refresh=True로 즉시 검색 가능하게 한다."""
    embedding = await embeddings.embed_document(f"{paper.title}\n{paper.abstract}")
    document = {**paper.model_dump(), "embedding": embedding}
    response = await opensearch.index(index=index, body=document, refresh=True)
    return PaperResponse(id=response["_id"], **paper.model_dump())


async def get_paper(opensearch: AsyncOpenSearch, index: str, paper_id: str) -> PaperResponse:
    try:
        response = await opensearch.get(index=index, id=paper_id)
    except NotFoundError as exc:
        raise PaperNotFound() from exc
    # _source의 embedding 필드는 PaperResponse에 없으므로 Pydantic이 무시한다.
    return PaperResponse(id=response["_id"], **response["_source"])
