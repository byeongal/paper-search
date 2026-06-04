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
    authors: list[str] = Field(min_length=1)
    abstract: str

    @field_validator("title", "abstract")
    @classmethod
    def validate_text(cls, value: str) -> str:
        return _require_text(value)

    @field_validator("authors")
    @classmethod
    def validate_authors(cls, value: list[str]) -> list[str]:
        return [_require_text(author) for author in value]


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


class PaperSearchResult(PaperResponse):
    score: float
    similarity: float | None = None
    """코사인 유사도. semantic 검색에서만 채워지고 그 외에는 None."""


class SearchResponse(CustomModel):
    total: int
    papers: list[PaperSearchResult]


class CountResponse(CustomModel):
    total: int


class _TextSearchRequest(CustomModel):
    query: str
    limit: int = Field(default=DEFAULT_LIMIT, ge=1, le=MAX_LIMIT)

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        return _require_text(value)


class SemanticSearchRequest(_TextSearchRequest):
    """발명 내용 기반 벡터 검색 요청."""


class HybridSearchRequest(_TextSearchRequest):
    """BM25 + 벡터 점수 융합 검색 요청.

    expression이 주어지면 검색식 조건을 만족하는 논문만을 대상으로 랭킹한다
    (필터 — 점수에는 영향 없음).
    """

    expression: str | None = None

    @field_validator("expression")
    @classmethod
    def validate_optional_expression(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _require_text(value)


class _ExpressionRequest(CustomModel):
    expression: str

    @field_validator("expression")
    @classmethod
    def validate_expression(cls, value: str) -> str:
        return _require_text(value)


class ExpressionSearchRequest(_ExpressionRequest):
    limit: int = Field(default=DEFAULT_LIMIT, ge=1, le=MAX_LIMIT)


class CountRequest(_ExpressionRequest):
    """검색식 개수 조회 요청."""
