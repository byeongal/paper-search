from enum import StrEnum

from pydantic import Field, field_validator

from app.models import CustomModel


DEFAULT_LIMIT = 10
MAX_LIMIT = 100


def _require_text(value: str) -> str:
    """공백을 제거하고, 내용이 없으면 거부한다 (시스템 경계 검증)."""
    stripped = value.strip()
    if not stripped:
        raise ValueError("공백만으로는 입력할 수 없습니다")
    return stripped


class PaperContent(CustomModel):
    """논문 본문 필드 (생성/수정 공용)."""

    title: str
    authors: list[str] = Field(default_factory=list, min_length=0)
    abstract: str
    url: str | None = None  # 검색 미사용, 데모 원본 다운로드 링크

    @field_validator("title", "abstract")
    @classmethod
    def validate_text(cls, value: str) -> str:
        return _require_text(value)

    @field_validator("authors")
    @classmethod
    def validate_authors(cls, value: list[str]) -> list[str]:
        return [_require_text(author) for author in value]

    @field_validator("url")
    @classmethod
    def validate_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return value.strip() or None


class PaperCreate(PaperContent):
    """id는 임의의 비공백 문자열. 생략하면 서버가 UUID v4를 생성한다."""

    id: str | None = None

    @field_validator("id")
    @classmethod
    def validate_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _require_text(value)


class PaperUpdate(PaperContent):
    """PUT 전체 교체 요청 본문 (모든 필드 필수)."""


class PaperResponse(CustomModel):
    id: str
    title: str
    authors: list[str]
    abstract: str
    url: str | None = None


class PaperSearchResult(PaperResponse):
    score: float
    similarity: float | None = None
    """코사인 유사도. semantic 검색에서만 채워지고 그 외에는 None."""


class SearchResponse(CustomModel):
    total: int
    papers: list[PaperSearchResult]


class SearchFieldOption(StrEnum):
    """검색 대상 필드. 기본은 제목+초록(BOTH)."""

    TITLE = "title"
    ABSTRACT = "abstract"
    BOTH = "both"


class RankingMode(StrEnum):
    """검색 랭킹 방식. 기본은 하이브리드(HYBRID)."""

    BM25 = "bm25"
    VECTOR = "vector"
    HYBRID = "hybrid"


class SearchBoost(CustomModel):
    """필드별·랭킹방식별 가중치.

    - title/abstract: BM25 multi_match 및 벡터 kNN의 필드 가중치.
    - bm25/vector: 하이브리드 점수 융합 시 두 성분의 상대 가중치(내부에서 합=1로 정규화).
    """

    title: float = Field(default=1.0, gt=0)
    abstract: float = Field(default=1.0, gt=0)
    bm25: float = Field(default=0.5, ge=0)
    vector: float = Field(default=0.5, ge=0)


class SearchRequest(CustomModel):
    """단일 검색 요청. 필드 선택·랭킹 방식·가중치를 지정한다."""

    query: str
    limit: int = Field(default=DEFAULT_LIMIT, ge=1, le=MAX_LIMIT)
    field: SearchFieldOption = SearchFieldOption.BOTH
    ranking: RankingMode = RankingMode.HYBRID
    boost: SearchBoost = Field(default_factory=SearchBoost)

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        return _require_text(value)
