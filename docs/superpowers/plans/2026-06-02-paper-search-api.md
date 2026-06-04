# 논문 검색 API 구현 계획

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 변리사용 특허 선행 기술 조사 API — 논문 추가/조회 + 벡터·KIPRIS 검색식·하이브리드 검색 + 개수 조회.

**Architecture:** OpenSearch 단일 저장소(Nori 분석기 + knn_vector). 직접 작성한 재귀 하강 파서가 KIPRIS 검색식을 불변 AST로 만들고, 순수 함수 빌더가 OpenSearch bool 쿼리로 변환. 임베딩은 vLLM(voyage-4-nano, OpenAI 호환 API)을 httpx로 호출. 하이브리드는 OpenSearch 네이티브 `hybrid` 쿼리 + 정규화 파이프라인.

**Tech Stack:** FastAPI, opensearch-py[async] (AsyncOpenSearch), httpx, Pydantic v2, pytest(+asyncio), Docker Compose.

**스펙:** `docs/superpowers/specs/2026-06-02-paper-search-api-design.md`

**스펙 보충 결정 (구현 디테일):**
- `EmbeddingUnavailable` 예외는 그것을 던지는 `app/embeddings.py`에 정의한다 (스펙 §8은 위치만 papers로 표기 — 동작 동일).
- OpenSearch 연결 오류는 예외 클래스 대신 FastAPI 예외 핸들러(`opensearchpy ConnectionError` → 503 JSON)로 매핑한다. service마다 try/except를 반복하지 않기 위함 (DRY).
- 색인 시 `refresh=True`를 사용해 추가 직후 검색 가능하게 한다 (저빈도 입력 도구라 비용 무시 가능).
- 공백으로만 나열된 두 단어(`자동차 엔진`)는 연산자가 없으므로 검색식 에러다 (명시적 거부).

**컨벤션 주의 (AGENTS.md):** `Annotated[T, Depends(fn)]`만 사용, 도메인 예외만 던지기(맨 `HTTPException` 금지), 테스트는 `client` fixture + `app.dependency_overrides`(monkeypatch 금지), 불변 패턴(frozen dataclass), 함수 50줄 미만, complexipy 임계값 10.

**각 태스크 공통:** 구현 후 `uv run ruff format . && uv run ruff check .` 통과 상태로 커밋한다.

---

### Task 1: 의존성과 설정

**Files:**
- Modify: `pyproject.toml`
- Modify: `app/config.py`
- Test: `tests/test_config.py`

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/test_config.py` 생성:

```python
from app.config import Settings


def test_settings_defaults() -> None:
    settings = Settings(_env_file=None)

    assert settings.opensearch_url == "http://localhost:9200"
    assert settings.embedding_base_url == "http://localhost:8000"
    assert settings.embedding_model == "voyage-4-nano"
    assert settings.embedding_dimension == 2048
    assert settings.papers_index == "papers"
```

- [ ] **Step 2: 테스트 실패 확인**

Run: `uv run pytest tests/test_config.py -v`
Expected: FAIL — `AttributeError` 또는 `ValidationError` (필드 없음)

- [ ] **Step 3: 구현**

`app/config.py`의 `Settings` 클래스에 필드 추가 (`version: str = "0.1.0"` 아래):

```python
    opensearch_url: str = "http://localhost:9200"
    embedding_base_url: str = "http://localhost:8000"
    embedding_model: str = "voyage-4-nano"
    embedding_dimension: int = 2048
    papers_index: str = "papers"
```

`pyproject.toml` 수정 ① 의존성 — `"opensearch-py>=3.2.0"` 을 다음으로 교체 (AsyncOpenSearch는 aiohttp가 필요):

```toml
    "opensearch-py[async]>=3.2.0",
```

② pytest 마커 등록 — `[tool.pytest.ini_options]` 섹션에 추가:

```toml
markers = ["integration: 실제 OpenSearch와 임베딩 서비스가 필요한 테스트"]
```

그 후 실행: `uv sync`

- [ ] **Step 4: 테스트 통과 확인**

Run: `uv run pytest tests/ -v`
Expected: 전체 PASS (기존 health 테스트 포함)

- [ ] **Step 5: 커밋**

```bash
git add pyproject.toml uv.lock app/config.py tests/test_config.py
git commit -m "feat: OpenSearch/임베딩 설정과 async 의존성 추가"
```

---

### Task 2: KIPRIS 토크나이저

**Files:**
- Create: `app/papers/__init__.py` (빈 파일)
- Create: `app/papers/exceptions.py`
- Create: `app/papers/kipris.py`
- Create: `tests/papers/__init__.py` (빈 파일)
- Test: `tests/papers/test_kipris.py`

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/papers/test_kipris.py` 생성:

```python
import pytest

from app.papers import kipris
from app.papers.exceptions import InvalidSearchExpression


class TestTokenize:
    def test_single_word(self) -> None:
        tokens = kipris.tokenize("자동차")

        assert tokens == [kipris.Token(kipris.TokenType.WORD, "자동차", 1)]

    def test_operators_and_words(self) -> None:
        tokens = kipris.tokenize("휴대폰*케이스")

        assert [t.type for t in tokens] == [
            kipris.TokenType.WORD,
            kipris.TokenType.AND,
            kipris.TokenType.WORD,
        ]
        assert tokens[2].position == 5  # '케이스'는 5번째 문자에서 시작

    def test_whitespace_is_skipped(self) -> None:
        tokens = kipris.tokenize("자동차 * 엔진")

        assert [t.value for t in tokens] == ["자동차", "*", "엔진"]

    def test_phrase(self) -> None:
        tokens = kipris.tokenize('"데이터 신호"')

        assert tokens == [kipris.Token(kipris.TokenType.PHRASE, "데이터 신호", 1)]

    def test_parens_or_not(self) -> None:
        tokens = kipris.tokenize("(자동차+차량)*!엔진")

        assert [t.type for t in tokens] == [
            kipris.TokenType.LPAREN,
            kipris.TokenType.WORD,
            kipris.TokenType.OR,
            kipris.TokenType.WORD,
            kipris.TokenType.RPAREN,
            kipris.TokenType.AND,
            kipris.TokenType.NOT,
            kipris.TokenType.WORD,
        ]

    def test_unsupported_near_operator(self) -> None:
        with pytest.raises(InvalidSearchExpression, match="NEAR"):
            kipris.tokenize("자동차^2각도")

    def test_unsupported_truncation_operator(self) -> None:
        with pytest.raises(InvalidSearchExpression, match="절단"):
            kipris.tokenize("?-2012-0001234")

    def test_unclosed_quote(self) -> None:
        with pytest.raises(InvalidSearchExpression, match="닫는 따옴표"):
            kipris.tokenize('"데이터 신호')

    def test_empty_phrase(self) -> None:
        with pytest.raises(InvalidSearchExpression, match="빈 구문"):
            kipris.tokenize('""')
```

- [ ] **Step 2: 테스트 실패 확인**

Run: `uv run pytest tests/papers/test_kipris.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'app.papers'`

- [ ] **Step 3: 구현**

빈 파일 생성: `app/papers/__init__.py`, `tests/papers/__init__.py`

`app/papers/exceptions.py` 생성:

```python
from app.exceptions import BadRequest, NotFound


class InvalidSearchExpression(BadRequest):
    detail = "잘못된 검색식입니다"


class PaperNotFound(NotFound):
    detail = "논문을 찾을 수 없습니다"
```

`app/papers/kipris.py` 생성 (이 태스크에서는 토크나이저까지만):

```python
"""KIPRIS 검색식 토크나이저와 재귀 하강 파서.

지원 문법 (우선순위: 괄호 > NOT > AND(*) > OR(+)):

    expr     := and_expr ( "+" and_expr )*
    and_expr := operand ( "*" operand )*
    operand  := "!" primary | primary
    primary  := "(" expr ")" | '"문구"' | 단어

KIPRIS 공식 규칙에 따라 NOT(!)은 AND(*)와 함께만 사용할 수 있다.
NEAR(^n)와 절단(?) 연산자는 지원하지 않는다.
출처: https://www.kipris.or.kr/khome/board/help/basic.do
"""

from dataclasses import dataclass
from enum import StrEnum

from app.papers.exceptions import InvalidSearchExpression


class TokenType(StrEnum):
    WORD = "word"
    PHRASE = "phrase"
    AND = "and"
    OR = "or"
    NOT = "not"
    LPAREN = "lparen"
    RPAREN = "rparen"


@dataclass(frozen=True)
class Token:
    type: TokenType
    value: str
    position: int
    """1부터 시작하는, 검색식 안에서의 문자 위치 (에러 메시지용)."""


_SYMBOL_TOKENS = {
    "*": TokenType.AND,
    "+": TokenType.OR,
    "!": TokenType.NOT,
    "(": TokenType.LPAREN,
    ")": TokenType.RPAREN,
}
_UNSUPPORTED_OPERATORS = {"^": "NEAR(^)", "?": "절단(?)"}
_WORD_BREAKERS = set('*+!()"^?')


def tokenize(expression: str) -> list[Token]:
    """검색식 문자열을 토큰 목록으로 변환한다. 미지원 연산자는 즉시 거부한다."""
    tokens: list[Token] = []
    i = 0
    while i < len(expression):
        char = expression[i]
        if char.isspace():
            i += 1
        elif char in _SYMBOL_TOKENS:
            tokens.append(Token(_SYMBOL_TOKENS[char], char, i + 1))
            i += 1
        elif char in _UNSUPPORTED_OPERATORS:
            raise InvalidSearchExpression(
                f"{i + 1}번째 문자: {_UNSUPPORTED_OPERATORS[char]} 연산자는 지원하지 않습니다"
            )
        elif char == '"':
            i = _read_phrase(expression, i, tokens)
        else:
            i = _read_word(expression, i, tokens)
    return tokens


def _read_phrase(expression: str, start: int, tokens: list[Token]) -> int:
    end = expression.find('"', start + 1)
    if end == -1:
        raise InvalidSearchExpression(f"{start + 1}번째 문자: 닫는 따옴표가 없습니다")
    text = expression[start + 1 : end].strip()
    if not text:
        raise InvalidSearchExpression(f"{start + 1}번째 문자: 빈 구문은 검색할 수 없습니다")
    tokens.append(Token(TokenType.PHRASE, text, start + 1))
    return end + 1


def _read_word(expression: str, start: int, tokens: list[Token]) -> int:
    end = start
    while end < len(expression) and not expression[end].isspace() and expression[end] not in _WORD_BREAKERS:
        end += 1
    tokens.append(Token(TokenType.WORD, expression[start:end], start + 1))
    return end
```

- [ ] **Step 4: 테스트 통과 확인**

Run: `uv run pytest tests/papers/test_kipris.py -v`
Expected: 전체 PASS

- [ ] **Step 5: 커밋**

```bash
git add app/papers/ tests/papers/
git commit -m "feat: KIPRIS 검색식 토크나이저와 papers 도메인 예외 추가"
```

---

### Task 3: KIPRIS 파서 (AST)

**Files:**
- Modify: `app/papers/kipris.py`
- Test: `tests/papers/test_kipris.py`

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/papers/test_kipris.py`에 클래스 추가:

```python
class TestParse:
    def test_single_word(self) -> None:
        assert kipris.parse("자동차") == kipris.Term("자동차")

    def test_phrase(self) -> None:
        assert kipris.parse('"데이터 신호"') == kipris.Phrase("데이터 신호")

    def test_and(self) -> None:
        assert kipris.parse("휴대폰*케이스") == kipris.And(
            (kipris.Term("휴대폰"), kipris.Term("케이스"))
        )

    def test_or(self) -> None:
        assert kipris.parse("단어검색+검색") == kipris.Or(
            (kipris.Term("단어검색"), kipris.Term("검색"))
        )

    def test_not_with_and(self) -> None:
        assert kipris.parse("자동차*!엔진") == kipris.And(
            (kipris.Term("자동차"), kipris.Not(kipris.Term("엔진")))
        )

    def test_and_binds_tighter_than_or(self) -> None:
        assert kipris.parse("자동차+차량*엔진") == kipris.Or(
            (kipris.Term("자동차"), kipris.And((kipris.Term("차량"), kipris.Term("엔진"))))
        )

    def test_parens_override_precedence(self) -> None:
        assert kipris.parse("(자동차+차량)*엔진") == kipris.And(
            (kipris.Or((kipris.Term("자동차"), kipris.Term("차량"))), kipris.Term("엔진"))
        )

    def test_not_on_parenthesized_group(self) -> None:
        assert kipris.parse("전기*!(엔진+모터)") == kipris.And(
            (kipris.Term("전기"), kipris.Not(kipris.Or((kipris.Term("엔진"), kipris.Term("모터")))))
        )

    def test_empty_expression(self) -> None:
        with pytest.raises(InvalidSearchExpression, match="비어"):
            kipris.parse("   ")

    def test_not_alone_is_rejected(self) -> None:
        with pytest.raises(InvalidSearchExpression, match=r"AND\(\*\)와 함께"):
            kipris.parse("!엔진")

    def test_not_directly_under_or_is_rejected(self) -> None:
        with pytest.raises(InvalidSearchExpression, match=r"AND\(\*\)와 함께"):
            kipris.parse("자동차+!엔진")

    def test_and_of_only_nots_is_rejected(self) -> None:
        with pytest.raises(InvalidSearchExpression, match="포함할 키워드"):
            kipris.parse("!자동차*!엔진")

    def test_trailing_operator(self) -> None:
        with pytest.raises(InvalidSearchExpression, match="키워드가 와야"):
            kipris.parse("자동차*")

    def test_leading_operator(self) -> None:
        with pytest.raises(InvalidSearchExpression, match="예상하지 못한"):
            kipris.parse("*자동차")

    def test_unclosed_paren(self) -> None:
        with pytest.raises(InvalidSearchExpression, match="닫는 괄호"):
            kipris.parse("(자동차+차량")

    def test_words_without_operator_are_rejected(self) -> None:
        with pytest.raises(InvalidSearchExpression, match="예상하지 못한"):
            kipris.parse("자동차 엔진")

    def test_error_message_contains_position(self) -> None:
        with pytest.raises(InvalidSearchExpression, match="5번째 문자"):
            kipris.parse("자동차*(차량")  # 5번째 문자의 여는 괄호가 닫히지 않음
```

- [ ] **Step 2: 테스트 실패 확인**

Run: `uv run pytest tests/papers/test_kipris.py::TestParse -v`
Expected: FAIL — `AttributeError: module 'app.papers.kipris' has no attribute 'parse'`

- [ ] **Step 3: 구현**

`app/papers/kipris.py`의 `Token` 정의 아래에 AST 노드와 파서 추가:

```python
@dataclass(frozen=True)
class Term:
    text: str


@dataclass(frozen=True)
class Phrase:
    text: str


@dataclass(frozen=True)
class Not:
    operand: "Node"


@dataclass(frozen=True)
class And:
    operands: tuple["Node", ...]


@dataclass(frozen=True)
class Or:
    operands: tuple["Node", ...]


Node = Term | Phrase | Not | And | Or
```

파일 끝에 파서 추가:

```python
def parse(expression: str) -> Node:
    """KIPRIS 검색식을 AST로 파싱한다. 잘못된 검색식이면 InvalidSearchExpression을 던진다."""
    tokens = tokenize(expression)
    if not tokens:
        raise InvalidSearchExpression("검색식이 비어 있습니다")
    return _Parser(tokens, end_position=len(expression) + 1).parse()


class _Parser:
    """토큰 목록을 소비하는 재귀 하강 파서."""

    def __init__(self, tokens: list[Token], end_position: int) -> None:
        self._tokens = tokens
        self._index = 0
        self._end_position = end_position

    def parse(self) -> Node:
        node = self._parse_or()
        leftover = self._current()
        if leftover is not None:
            raise InvalidSearchExpression(
                f"{leftover.position}번째 문자: 예상하지 못한 '{leftover.value}' 입니다"
            )
        return node

    def _parse_or(self) -> Node:
        operands = [self._parse_and()]
        while self._match(TokenType.OR):
            operands.append(self._parse_and())
        if len(operands) == 1:
            return operands[0]
        return Or(tuple(operands))

    def _parse_and(self) -> Node:
        start_position = self._next_position()
        operands = [self._parse_operand()]
        while self._match(TokenType.AND):
            operands.append(self._parse_operand())
        if len(operands) == 1:
            if isinstance(operands[0], Not):
                raise InvalidSearchExpression(
                    f"{start_position}번째 문자: NOT(!)은 AND(*)와 함께만 사용할 수 있습니다"
                )
            return operands[0]
        if all(isinstance(operand, Not) for operand in operands):
            raise InvalidSearchExpression(
                f"{start_position}번째 문자: NOT(!)만으로는 검색할 수 없습니다. 포함할 키워드가 필요합니다"
            )
        return And(tuple(operands))

    def _parse_operand(self) -> Node:
        if self._match(TokenType.NOT):
            return Not(self._parse_primary())
        return self._parse_primary()

    def _parse_primary(self) -> Node:
        token = self._current()
        if token is None:
            raise InvalidSearchExpression(f"{self._end_position}번째 문자: 키워드가 와야 합니다")
        if token.type is TokenType.WORD:
            self._advance()
            return Term(token.value)
        if token.type is TokenType.PHRASE:
            self._advance()
            return Phrase(token.value)
        if token.type is TokenType.LPAREN:
            self._advance()
            node = self._parse_or()
            if not self._match(TokenType.RPAREN):
                raise InvalidSearchExpression(f"{token.position}번째 문자: 닫는 괄호가 없습니다")
            return node
        raise InvalidSearchExpression(
            f"{token.position}번째 문자: 예상하지 못한 '{token.value}' 입니다"
        )

    def _current(self) -> Token | None:
        if self._index >= len(self._tokens):
            return None
        return self._tokens[self._index]

    def _advance(self) -> None:
        self._index += 1

    def _match(self, token_type: TokenType) -> bool:
        token = self._current()
        if token is not None and token.type is token_type:
            self._advance()
            return True
        return False

    def _next_position(self) -> int:
        token = self._current()
        return self._end_position if token is None else token.position
```

- [ ] **Step 4: 테스트 통과 확인**

Run: `uv run pytest tests/papers/test_kipris.py -v`
Expected: 전체 PASS

- [ ] **Step 5: 복잡도 확인**

Run: `uv run complexipy app/papers/kipris.py`
Expected: 모든 함수 복잡도 ≤ 10

- [ ] **Step 6: 커밋**

```bash
git add app/papers/kipris.py tests/papers/test_kipris.py
git commit -m "feat: KIPRIS 검색식 재귀 하강 파서 추가"
```

---

### Task 4: 쿼리 빌더 (AST → OpenSearch 쿼리)

**Files:**
- Create: `app/papers/query_builder.py`
- Test: `tests/papers/test_query_builder.py`

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/papers/test_query_builder.py` 생성:

```python
from app.papers import kipris
from app.papers.query_builder import SEARCH_FIELDS, build_query


def test_term_becomes_multi_match() -> None:
    query = build_query(kipris.Term("배터리"))

    assert query == {"multi_match": {"query": "배터리", "fields": SEARCH_FIELDS}}


def test_phrase_becomes_phrase_multi_match() -> None:
    query = build_query(kipris.Phrase("데이터 신호"))

    assert query == {
        "multi_match": {"query": "데이터 신호", "fields": SEARCH_FIELDS, "type": "phrase"}
    }


def test_and_becomes_bool_must() -> None:
    query = build_query(kipris.parse("휴대폰*케이스"))

    assert query == {
        "bool": {
            "must": [
                {"multi_match": {"query": "휴대폰", "fields": SEARCH_FIELDS}},
                {"multi_match": {"query": "케이스", "fields": SEARCH_FIELDS}},
            ]
        }
    }


def test_or_becomes_bool_should() -> None:
    query = build_query(kipris.parse("단어검색+검색"))

    assert query == {
        "bool": {
            "should": [
                {"multi_match": {"query": "단어검색", "fields": SEARCH_FIELDS}},
                {"multi_match": {"query": "검색", "fields": SEARCH_FIELDS}},
            ],
            "minimum_should_match": 1,
        }
    }


def test_not_becomes_bool_must_not() -> None:
    query = build_query(kipris.parse("자동차*!엔진"))

    assert query == {
        "bool": {
            "must": [{"multi_match": {"query": "자동차", "fields": SEARCH_FIELDS}}],
            "must_not": [{"multi_match": {"query": "엔진", "fields": SEARCH_FIELDS}}],
        }
    }


def test_nested_groups() -> None:
    query = build_query(kipris.parse('(자동차+차량)*"전기 모터"'))

    assert query == {
        "bool": {
            "must": [
                {
                    "bool": {
                        "should": [
                            {"multi_match": {"query": "자동차", "fields": SEARCH_FIELDS}},
                            {"multi_match": {"query": "차량", "fields": SEARCH_FIELDS}},
                        ],
                        "minimum_should_match": 1,
                    }
                },
                {"multi_match": {"query": "전기 모터", "fields": SEARCH_FIELDS, "type": "phrase"}},
            ]
        }
    }
```

- [ ] **Step 2: 테스트 실패 확인**

Run: `uv run pytest tests/papers/test_query_builder.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: 구현**

`app/papers/query_builder.py` 생성:

```python
"""KIPRIS 검색식 AST를 OpenSearch 쿼리 dict로 변환한다 (순수 함수)."""

from app.papers import kipris


SEARCH_FIELDS = ["title", "abstract"]
"""FEAT.md 요구사항: 검색은 제목과 초록을 기반으로 한다 (multi_match)."""


def build_query(node: kipris.Node) -> dict:
    """AST 노드를 OpenSearch 쿼리 DSL dict로 변환한다."""
    match node:
        case kipris.Term(text):
            return {"multi_match": {"query": text, "fields": SEARCH_FIELDS}}
        case kipris.Phrase(text):
            return {"multi_match": {"query": text, "fields": SEARCH_FIELDS, "type": "phrase"}}
        case kipris.And(operands):
            return _build_and(operands)
        case kipris.Or(operands):
            return {
                "bool": {
                    "should": [build_query(operand) for operand in operands],
                    "minimum_should_match": 1,
                }
            }
        case _:
            # Not 노드는 파서가 AND 내부에서만 허용하므로 단독으로 도달할 수 없다.
            raise ValueError(f"변환할 수 없는 AST 노드: {node!r}")


def _build_and(operands: tuple[kipris.Node, ...]) -> dict:
    must = [build_query(operand) for operand in operands if not isinstance(operand, kipris.Not)]
    must_not = [
        build_query(operand.operand) for operand in operands if isinstance(operand, kipris.Not)
    ]
    bool_query: dict = {"must": must}
    if must_not:
        bool_query = {**bool_query, "must_not": must_not}
    return {"bool": bool_query}
```

- [ ] **Step 4: 테스트 통과 확인**

Run: `uv run pytest tests/papers/ -v`
Expected: 전체 PASS

- [ ] **Step 5: 커밋**

```bash
git add app/papers/query_builder.py tests/papers/test_query_builder.py
git commit -m "feat: 검색식 AST를 OpenSearch bool 쿼리로 변환하는 빌더 추가"
```

---

### Task 5: 임베딩 클라이언트

**Files:**
- Create: `app/embeddings.py`
- Test: `tests/test_embeddings.py`

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/test_embeddings.py` 생성 (httpx 내장 `MockTransport` 사용 — 실제 네트워크 없음):

```python
import json
from collections.abc import Callable

import httpx
import pytest

from app.embeddings import DOCUMENT_PROMPT, QUERY_PROMPT, EmbeddingClient, EmbeddingUnavailable


def make_client(handler: Callable[[httpx.Request], httpx.Response]) -> EmbeddingClient:
    transport = httpx.MockTransport(handler)
    http_client = httpx.AsyncClient(transport=transport, base_url="http://embedding.test")
    return EmbeddingClient(http_client=http_client, model="voyage-4-nano")


def embedding_response(vector: list[float]) -> httpx.Response:
    return httpx.Response(200, json={"data": [{"embedding": vector}]})


async def test_embed_document_prepends_document_prompt() -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["path"] = request.url.path
        captured["json"] = json.loads(request.content)
        return embedding_response([0.1, 0.2])

    result = await make_client(handler).embed_document("전고체 배터리 초록")

    assert result == [0.1, 0.2]
    assert captured["path"] == "/v1/embeddings"
    assert captured["json"]["model"] == "voyage-4-nano"
    assert captured["json"]["input"] == [DOCUMENT_PROMPT + "전고체 배터리 초록"]


async def test_embed_query_prepends_query_prompt() -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["json"] = json.loads(request.content)
        return embedding_response([0.3])

    result = await make_client(handler).embed_query("고체 전해질 이차전지")

    assert result == [0.3]
    assert captured["json"]["input"] == [QUERY_PROMPT + "고체 전해질 이차전지"]


async def test_server_error_raises_embedding_unavailable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500)

    with pytest.raises(EmbeddingUnavailable):
        await make_client(handler).embed_query("아무거나")


async def test_connection_error_raises_embedding_unavailable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    with pytest.raises(EmbeddingUnavailable):
        await make_client(handler).embed_document("아무거나")
```

- [ ] **Step 2: 테스트 실패 확인**

Run: `uv run pytest tests/test_embeddings.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'app.embeddings'`

- [ ] **Step 3: 구현**

`app/embeddings.py` 생성:

```python
"""vLLM(voyage-4-nano)의 OpenAI 호환 /v1/embeddings 엔드포인트 클라이언트.

voyage-4-nano는 용도별 프롬프트를 요구한다
(models/voyage-4-nano/config_sentence_transformers.json의 prompts 항목).
"""

import logging

import httpx

from app.exceptions import DetailedException


logger = logging.getLogger(__name__)

DOCUMENT_PROMPT = "Represent the document for retrieval: "
QUERY_PROMPT = "Represent the query for retrieving supporting documents: "


class EmbeddingUnavailable(DetailedException):
    status_code = 503
    detail = "임베딩 서비스를 일시적으로 사용할 수 없습니다"


class EmbeddingClient:
    """문서/쿼리 텍스트를 임베딩 벡터로 변환한다."""

    def __init__(self, http_client: httpx.AsyncClient, model: str) -> None:
        self._http_client = http_client
        self._model = model

    async def embed_document(self, text: str) -> list[float]:
        """논문 색인용 임베딩을 생성한다."""
        return await self._embed(DOCUMENT_PROMPT + text)

    async def embed_query(self, text: str) -> list[float]:
        """검색 쿼리용 임베딩을 생성한다."""
        return await self._embed(QUERY_PROMPT + text)

    async def _embed(self, text: str) -> list[float]:
        try:
            response = await self._http_client.post(
                "/v1/embeddings", json={"model": self._model, "input": [text]}
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            logger.error("임베딩 서비스 호출 실패: %s", exc)
            raise EmbeddingUnavailable() from exc
        return response.json()["data"][0]["embedding"]
```

- [ ] **Step 4: 테스트 통과 확인**

Run: `uv run pytest tests/test_embeddings.py -v`
Expected: 전체 PASS

- [ ] **Step 5: 커밋**

```bash
git add app/embeddings.py tests/test_embeddings.py
git commit -m "feat: vLLM 임베딩 클라이언트 추가 (문서/쿼리 프롬프트 구분)"
```

---

### Task 6: OpenSearch 클라이언트와 인덱스/파이프라인 정의

**Files:**
- Create: `app/opensearch.py`
- Create: `app/papers/index.py`
- Test: `tests/papers/test_index.py`

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/papers/test_index.py` 생성:

```python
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
```

- [ ] **Step 2: 테스트 실패 확인**

Run: `uv run pytest tests/papers/test_index.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: 구현**

`app/opensearch.py` 생성:

```python
"""OpenSearch 비동기 클라이언트 생성과 연결 오류의 503 매핑."""

import logging

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse
from opensearchpy import AsyncOpenSearch
from opensearchpy.exceptions import ConnectionError as OpenSearchConnectionError


logger = logging.getLogger(__name__)

SEARCH_UNAVAILABLE_DETAIL = "검색 서비스를 일시적으로 사용할 수 없습니다"


def create_opensearch_client(url: str) -> AsyncOpenSearch:
    return AsyncOpenSearch(hosts=[url])


async def _handle_connection_error(_: Request, exc: Exception) -> JSONResponse:
    logger.error("OpenSearch 연결 실패", exc_info=exc)
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={"detail": SEARCH_UNAVAILABLE_DETAIL},
    )


def register_opensearch_error_handler(app: FastAPI) -> None:
    """service 계층에서 try/except를 반복하지 않도록 연결 오류를 전역에서 503으로 매핑한다."""
    app.add_exception_handler(OpenSearchConnectionError, _handle_connection_error)
```

`app/papers/index.py` 생성 (`AsyncOpenSearch` 대신 덕 타이핑을 허용하기 위해 타입은 `typing.Any`가 아닌 실제 클라이언트로 두되, 테스트는 동일 시그니처의 fake를 전달한다):

```python
"""papers 인덱스(Nori + kNN)와 하이브리드 검색 파이프라인의 정의 및 멱등 생성."""

from typing import Any


HYBRID_PIPELINE_ID = "papers-hybrid"
HYBRID_PIPELINE_BODY = {
    "description": "papers 하이브리드 검색 점수 정규화 (min_max + 가중 산술 평균)",
    "phase_results_processors": [
        {
            "normalization-processor": {
                "normalization": {"technique": "min_max"},
                "combination": {
                    "technique": "arithmetic_mean",
                    "parameters": {"weights": [0.5, 0.5]},
                },
            }
        }
    ],
}


def build_index_body(dimension: int) -> dict:
    """Nori 분석기와 kNN 벡터 필드를 포함한 papers 인덱스 정의를 반환한다.

    - 분석기 구성은 FEAT.md에 제시된 설정을 그대로 따른다.
    - nori_tokenizer의 decompound_mode는 기본값(discard)을 유지한다. mixed는 복합어
      재현율을 높이지만 토큰 위치가 중복되어 구문 검색("...")의 정확성을 해친다.
    - space_type=innerproduct: voyage-4-nano 임베딩은 L2 정규화되어 내적 = 코사인.
    """
    return {
        "settings": {
            "index.knn": True,
            "analysis": {
                "analyzer": {
                    "korean": {
                        "type": "custom",
                        "char_filter": [],
                        "tokenizer": "nori_tokenizer",
                        "filter": [
                            "nori_part_of_speech",
                            "nori_readingform",
                            "lowercase",
                            "stop",
                            "stemmer",
                        ],
                    }
                }
            },
        },
        "mappings": {
            "properties": {
                "title": {"type": "text", "analyzer": "korean"},
                "abstract": {"type": "text", "analyzer": "korean"},
                "authors": {"type": "keyword"},
                "embedding": {
                    "type": "knn_vector",
                    "dimension": dimension,
                    "method": {"name": "hnsw", "engine": "faiss", "space_type": "innerproduct"},
                },
            }
        },
    }


async def ensure_search_resources(client: Any, index_name: str, dimension: int) -> None:
    """인덱스와 하이브리드 파이프라인이 없으면 생성한다 (멱등 — 기동 시 호출)."""
    if not await client.indices.exists(index=index_name):
        await client.indices.create(index=index_name, body=build_index_body(dimension))
    await client.search_pipeline.put(id=HYBRID_PIPELINE_ID, body=HYBRID_PIPELINE_BODY)
```

- [ ] **Step 4: 테스트 통과 확인**

Run: `uv run pytest tests/papers/test_index.py -v`
Expected: 전체 PASS

- [ ] **Step 5: 커밋**

```bash
git add app/opensearch.py app/papers/index.py tests/papers/test_index.py
git commit -m "feat: OpenSearch 클라이언트와 papers 인덱스/하이브리드 파이프라인 정의 추가"
```

---

### Task 7: 스키마, 의존성, 테스트 fake

**Files:**
- Create: `app/papers/schemas.py`
- Create: `app/papers/dependencies.py`
- Create: `tests/papers/conftest.py`

API 엔드포인트(Task 8~12)가 공유하는 기반. 스키마 검증은 Task 8의 API 테스트(422 케이스)로 검증되므로 이 태스크는 테스트 없이 기반 코드만 만든다.

- [ ] **Step 1: 스키마 작성**

`app/papers/schemas.py` 생성:

```python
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


class PaperCreate(CustomModel):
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


class PaperResponse(CustomModel):
    id: str
    title: str
    authors: list[str]
    abstract: str


class PaperSearchResult(PaperResponse):
    score: float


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
    """BM25 + 벡터 점수 융합 검색 요청."""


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
```

- [ ] **Step 2: 의존성 작성**

`app/papers/dependencies.py` 생성 (클라이언트는 lifespan이 `app.state`에 넣는다 — Task 12):

```python
from typing import Annotated

from fastapi import Depends, Request
from opensearchpy import AsyncOpenSearch

from app.config import Settings, get_settings
from app.embeddings import EmbeddingClient


def get_opensearch(request: Request) -> AsyncOpenSearch:
    return request.app.state.opensearch


def get_embeddings(request: Request) -> EmbeddingClient:
    return request.app.state.embeddings


OpenSearchDep = Annotated[AsyncOpenSearch, Depends(get_opensearch)]
EmbeddingsDep = Annotated[EmbeddingClient, Depends(get_embeddings)]
SettingsDep = Annotated[Settings, Depends(get_settings)]
```

- [ ] **Step 3: 테스트 fake와 fixture 작성**

`tests/papers/conftest.py` 생성 (컨벤션: `app.dependency_overrides` 사용, monkeypatch 금지):

```python
import pytest
from opensearchpy.exceptions import NotFoundError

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

    async def index(self, index: str, body: dict, refresh: bool = False) -> dict:
        doc_id = f"paper-{len(self.documents) + 1}"
        self.documents[doc_id] = body
        return {"_id": doc_id, "result": "created"}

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
```

- [ ] **Step 4: 기존 테스트 회귀 확인**

Run: `uv run pytest tests/ -v`
Expected: 전체 PASS (새 코드는 아직 라우터에 연결되지 않음)

- [ ] **Step 5: 커밋**

```bash
git add app/papers/schemas.py app/papers/dependencies.py tests/papers/conftest.py
git commit -m "feat: papers 스키마/의존성과 테스트 fake 추가"
```

---

### Task 8: 논문 추가/조회 API

**Files:**
- Create: `app/papers/service.py`
- Create: `app/papers/router.py`
- Modify: `app/main.py`
- Test: `tests/papers/test_papers_api.py`

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/papers/test_papers_api.py` 생성:

```python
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
```

- [ ] **Step 2: 테스트 실패 확인**

Run: `uv run pytest tests/papers/test_papers_api.py -v`
Expected: FAIL — 404 (라우트 없음) 또는 `ModuleNotFoundError`

- [ ] **Step 3: 구현**

`app/papers/service.py` 생성:

```python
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
```

`app/papers/router.py` 생성:

```python
from fastapi import APIRouter, status

from app.papers import service
from app.papers.dependencies import EmbeddingsDep, OpenSearchDep, SettingsDep
from app.papers.schemas import PaperCreate, PaperResponse


router = APIRouter(prefix="/papers", tags=["papers"])


@router.post("", status_code=status.HTTP_201_CREATED)
async def add_paper(
    payload: PaperCreate,
    opensearch: OpenSearchDep,
    embeddings: EmbeddingsDep,
    settings: SettingsDep,
) -> PaperResponse:
    return await service.add_paper(opensearch, embeddings, settings.papers_index, payload)


@router.get("/{paper_id}")
async def get_paper(
    paper_id: str,
    opensearch: OpenSearchDep,
    settings: SettingsDep,
) -> PaperResponse:
    return await service.get_paper(opensearch, settings.papers_index, paper_id)
```

`app/main.py` 수정 — papers 라우터 등록 (도메인 간 import 컨벤션 준수):

```python
from fastapi import FastAPI

from app.config import get_settings
from app.exceptions import register_exception_handlers
from app.health import router as health_router
from app.papers import router as papers_router


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title=settings.app_name, version=settings.version)

    register_exception_handlers(app)
    app.include_router(health_router.router)
    app.include_router(papers_router.router)

    return app


app = create_app()
```

- [ ] **Step 4: 테스트 통과 확인**

Run: `uv run pytest tests/ -v`
Expected: 전체 PASS

- [ ] **Step 5: 커밋**

```bash
git add app/papers/service.py app/papers/router.py app/main.py tests/papers/test_papers_api.py
git commit -m "feat: 논문 추가/단건 조회 API 추가"
```

---

### Task 9: KIPRIS 검색식 검색 + 개수 조회 API

**Files:**
- Modify: `app/papers/service.py`
- Modify: `app/papers/router.py`
- Test: `tests/papers/test_search_api.py`

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/papers/test_search_api.py` 생성:

```python
from tests.papers.conftest import SAMPLE_HIT, hits_response


async def test_expression_search_returns_total_and_papers(client, fake_opensearch) -> None:
    fake_opensearch.search_response = hits_response(42, [SAMPLE_HIT])

    response = await client.post(
        "/papers/search/expression", json={"expression": "배터리*전해질"}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 42
    assert body["papers"] == [
        {
            "id": "paper-1",
            "title": "전고체 배터리 전해질",
            "authors": ["김철수"],
            "abstract": "황화물계 고체 전해질 연구",
            "score": 1.5,
        }
    ]


async def test_expression_search_builds_bool_query(client, fake_opensearch) -> None:
    await client.post("/papers/search/expression", json={"expression": "배터리*!엔진", "limit": 5})

    body = fake_opensearch.last_search["body"]
    assert body["size"] == 5
    assert body["track_total_hits"] is True
    assert body["_source"] == {"excludes": ["embedding"]}
    assert body["query"] == {
        "bool": {
            "must": [{"multi_match": {"query": "배터리", "fields": ["title", "abstract"]}}],
            "must_not": [{"multi_match": {"query": "엔진", "fields": ["title", "abstract"]}}],
        }
    }


async def test_expression_search_invalid_expression_returns_400(client, fake_opensearch) -> None:
    response = await client.post("/papers/search/expression", json={"expression": "!엔진"})

    assert response.status_code == 400
    assert "AND(*)와 함께" in response.json()["detail"]


async def test_expression_search_rejects_limit_over_100(client, fake_opensearch) -> None:
    response = await client.post(
        "/papers/search/expression", json={"expression": "배터리", "limit": 101}
    )

    assert response.status_code == 422


async def test_count_returns_total_only(client, fake_opensearch) -> None:
    fake_opensearch.count_response = {"count": 7}

    response = await client.post("/papers/count", json={"expression": "배터리+이차전지"})

    assert response.status_code == 200
    assert response.json() == {"total": 7}
    assert fake_opensearch.last_count_body == {
        "query": {
            "bool": {
                "should": [
                    {"multi_match": {"query": "배터리", "fields": ["title", "abstract"]}},
                    {"multi_match": {"query": "이차전지", "fields": ["title", "abstract"]}},
                ],
                "minimum_should_match": 1,
            }
        }
    }


async def test_count_invalid_expression_returns_400(client, fake_opensearch) -> None:
    response = await client.post("/papers/count", json={"expression": "자동차^2각도"})

    assert response.status_code == 400
```

- [ ] **Step 2: 테스트 실패 확인**

Run: `uv run pytest tests/papers/test_search_api.py -v`
Expected: FAIL — 404 (라우트 없음)

- [ ] **Step 3: 구현**

`app/papers/service.py`에 추가 — import 블록을 다음으로 교체:

```python
from opensearchpy import AsyncOpenSearch
from opensearchpy.exceptions import NotFoundError

from app.embeddings import EmbeddingClient
from app.papers import kipris, query_builder
from app.papers.exceptions import PaperNotFound
from app.papers.schemas import PaperCreate, PaperResponse, PaperSearchResult, SearchResponse


_SOURCE_WITHOUT_EMBEDDING = {"excludes": ["embedding"]}
```

파일 끝에 함수 추가:

```python
async def search_expression(
    opensearch: AsyncOpenSearch, index: str, expression: str, limit: int
) -> SearchResponse:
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


def _to_search_response(response: dict) -> SearchResponse:
    hits = response["hits"]
    papers = [
        PaperSearchResult(id=hit["_id"], score=hit["_score"], **hit["_source"])
        for hit in hits["hits"]
    ]
    return SearchResponse(total=hits["total"]["value"], papers=papers)
```

`app/papers/router.py`에 추가 — schemas import를 다음으로 교체:

```python
from app.papers.schemas import (
    CountRequest,
    CountResponse,
    ExpressionSearchRequest,
    PaperCreate,
    PaperResponse,
    SearchResponse,
)
```

파일 끝에 라우트 추가:

```python
@router.post("/search/expression")
async def search_expression(
    payload: ExpressionSearchRequest,
    opensearch: OpenSearchDep,
    settings: SettingsDep,
) -> SearchResponse:
    return await service.search_expression(
        opensearch, settings.papers_index, payload.expression, payload.limit
    )


@router.post("/count")
async def count_papers(
    payload: CountRequest,
    opensearch: OpenSearchDep,
    settings: SettingsDep,
) -> CountResponse:
    total = await service.count_papers(opensearch, settings.papers_index, payload.expression)
    return CountResponse(total=total)
```

- [ ] **Step 4: 테스트 통과 확인**

Run: `uv run pytest tests/ -v`
Expected: 전체 PASS

- [ ] **Step 5: 커밋**

```bash
git add app/papers/service.py app/papers/router.py tests/papers/test_search_api.py
git commit -m "feat: KIPRIS 검색식 검색과 개수 조회 API 추가"
```

---

### Task 10: 시맨틱(벡터) 검색 API

**Files:**
- Modify: `app/papers/service.py`
- Modify: `app/papers/router.py`
- Test: `tests/papers/test_search_api.py`

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/papers/test_search_api.py`에 추가:

```python
from app.embeddings import EmbeddingUnavailable
from app.main import app
from app.papers.dependencies import get_embeddings
from tests.papers.conftest import EMBEDDING_DIMENSION


async def test_semantic_search_uses_query_embedding(client, fake_opensearch, fake_embeddings) -> None:
    fake_opensearch.search_response = hits_response(1, [SAMPLE_HIT])

    response = await client.post(
        "/papers/search/semantic", json={"query": "고체 전해질 이차전지", "limit": 3}
    )

    assert response.status_code == 200
    assert response.json()["total"] == 1
    body = fake_opensearch.last_search["body"]
    assert body["size"] == 3
    assert body["query"] == {
        "knn": {"embedding": {"vector": [0.2] * EMBEDDING_DIMENSION, "k": 3}}
    }


async def test_semantic_search_rejects_blank_query(client, fake_opensearch, fake_embeddings) -> None:
    response = await client.post("/papers/search/semantic", json={"query": "   "})

    assert response.status_code == 422


async def test_semantic_search_embedding_down_returns_503(client, fake_opensearch) -> None:
    class DownEmbeddingClient:
        async def embed_query(self, text: str) -> list[float]:
            raise EmbeddingUnavailable()

    app.dependency_overrides[get_embeddings] = DownEmbeddingClient
    try:
        response = await client.post("/papers/search/semantic", json={"query": "이차전지"})
    finally:
        app.dependency_overrides.pop(get_embeddings, None)

    assert response.status_code == 503
    assert response.json() == {"detail": "임베딩 서비스를 일시적으로 사용할 수 없습니다"}
```

- [ ] **Step 2: 테스트 실패 확인**

Run: `uv run pytest tests/papers/test_search_api.py -v`
Expected: 새 테스트 3개 FAIL (404)

- [ ] **Step 3: 구현**

`app/papers/service.py` 끝에 추가:

```python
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
    return _to_search_response(response)
```

`app/papers/router.py` — schemas import에 `SemanticSearchRequest` 추가 후 라우트 추가:

```python
@router.post("/search/semantic")
async def search_semantic(
    payload: SemanticSearchRequest,
    opensearch: OpenSearchDep,
    embeddings: EmbeddingsDep,
    settings: SettingsDep,
) -> SearchResponse:
    return await service.search_semantic(
        opensearch, embeddings, settings.papers_index, payload.query, payload.limit
    )
```

- [ ] **Step 4: 테스트 통과 확인**

Run: `uv run pytest tests/ -v`
Expected: 전체 PASS

- [ ] **Step 5: 커밋**

```bash
git add app/papers/service.py app/papers/router.py tests/papers/test_search_api.py
git commit -m "feat: 발명 내용 기반 시맨틱 벡터 검색 API 추가"
```

---

### Task 11: 하이브리드 검색 API

**Files:**
- Modify: `app/papers/service.py`
- Modify: `app/papers/router.py`
- Test: `tests/papers/test_search_api.py`

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/papers/test_search_api.py`에 추가:

```python
async def test_hybrid_search_combines_bm25_and_knn(client, fake_opensearch, fake_embeddings) -> None:
    fake_opensearch.search_response = hits_response(3, [SAMPLE_HIT])

    response = await client.post(
        "/papers/search/hybrid", json={"query": "고체 전해질 배터리", "limit": 2}
    )

    assert response.status_code == 200
    assert response.json()["total"] == 3
    search = fake_opensearch.last_search
    assert search["params"] == {"search_pipeline": "papers-hybrid"}
    assert search["body"]["query"] == {
        "hybrid": {
            "queries": [
                {
                    "multi_match": {
                        "query": "고체 전해질 배터리",
                        "fields": ["title", "abstract"],
                    }
                },
                {"knn": {"embedding": {"vector": [0.2] * EMBEDDING_DIMENSION, "k": 2}}},
            ]
        }
    }
```

- [ ] **Step 2: 테스트 실패 확인**

Run: `uv run pytest tests/papers/test_search_api.py -v`
Expected: 새 테스트 FAIL (404)

- [ ] **Step 3: 구현**

`app/papers/service.py` — import에 `from app.papers.index import HYBRID_PIPELINE_ID` 추가 후 파일 끝에:

```python
async def search_hybrid(
    opensearch: AsyncOpenSearch,
    embeddings: EmbeddingClient,
    index: str,
    query: str,
    limit: int,
) -> SearchResponse:
    """BM25(multi_match)와 벡터 점수를 정규화 파이프라인으로 융합해 검색한다."""
    embedding = await embeddings.embed_query(query)
    body = {
        "size": limit,
        "_source": _SOURCE_WITHOUT_EMBEDDING,
        "track_total_hits": True,
        "query": {
            "hybrid": {
                "queries": [
                    {"multi_match": {"query": query, "fields": query_builder.SEARCH_FIELDS}},
                    {"knn": {"embedding": {"vector": embedding, "k": limit}}},
                ]
            }
        },
    }
    response = await opensearch.search(
        index=index, body=body, params={"search_pipeline": HYBRID_PIPELINE_ID}
    )
    return _to_search_response(response)
```

`app/papers/router.py` — schemas import에 `HybridSearchRequest` 추가 후 라우트 추가:

```python
@router.post("/search/hybrid")
async def search_hybrid(
    payload: HybridSearchRequest,
    opensearch: OpenSearchDep,
    embeddings: EmbeddingsDep,
    settings: SettingsDep,
) -> SearchResponse:
    return await service.search_hybrid(
        opensearch, embeddings, settings.papers_index, payload.query, payload.limit
    )
```

- [ ] **Step 4: 테스트 통과 확인**

Run: `uv run pytest tests/ -v`
Expected: 전체 PASS

- [ ] **Step 5: 커밋**

```bash
git add app/papers/service.py app/papers/router.py tests/papers/test_search_api.py
git commit -m "feat: BM25+벡터 점수 융합 하이브리드 검색 API 추가"
```

---

### Task 12: lifespan 통합과 OpenSearch 503 매핑

**Files:**
- Modify: `app/main.py`
- Test: `tests/papers/test_search_api.py`

테스트는 `dependency_overrides`로 클라이언트를 교체하므로 lifespan을 타지 않는다
(httpx `ASGITransport`는 lifespan 이벤트를 실행하지 않음). 이 태스크는 uvicorn으로
실제 기동할 때의 경로를 완성한다. 기동 시 OpenSearch에 연결할 수 없으면 앱은
시작에 실패한다 (fail fast — 의도된 동작).

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/papers/test_search_api.py`에 추가 (스펙 §8: OpenSearch 다운 → 503):

```python
from opensearchpy.exceptions import ConnectionError as OpenSearchConnectionError

from app.papers.dependencies import get_opensearch


async def test_opensearch_down_returns_503(client) -> None:
    class DownOpenSearch:
        async def search(self, index: str, body: dict, params: dict | None = None) -> dict:
            raise OpenSearchConnectionError("N/A", "connection refused", Exception("boom"))

    app.dependency_overrides[get_opensearch] = DownOpenSearch
    try:
        response = await client.post("/papers/search/expression", json={"expression": "배터리"})
    finally:
        app.dependency_overrides.pop(get_opensearch, None)

    assert response.status_code == 503
    assert response.json() == {"detail": "검색 서비스를 일시적으로 사용할 수 없습니다"}
```

- [ ] **Step 2: 테스트 실패 확인**

Run: `uv run pytest tests/papers/test_search_api.py::test_opensearch_down_returns_503 -v`
Expected: FAIL — 핸들러 미등록으로 `ConnectionError`가 그대로 전파됨

- [ ] **Step 3: 구현**

`app/main.py` 전체를 다음으로 교체:

```python
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI

from app.config import get_settings
from app.embeddings import EmbeddingClient
from app.exceptions import register_exception_handlers
from app.health import router as health_router
from app.opensearch import create_opensearch_client, register_opensearch_error_handler
from app.papers import router as papers_router
from app.papers.index import ensure_search_resources


EMBEDDING_TIMEOUT_SECONDS = 30.0


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """기동 시 클라이언트를 만들고 인덱스/파이프라인을 보장하며, 종료 시 정리한다."""
    settings = get_settings()
    opensearch = create_opensearch_client(settings.opensearch_url)
    http_client = httpx.AsyncClient(
        base_url=settings.embedding_base_url, timeout=EMBEDDING_TIMEOUT_SECONDS
    )
    app.state.opensearch = opensearch
    app.state.embeddings = EmbeddingClient(http_client=http_client, model=settings.embedding_model)
    await ensure_search_resources(opensearch, settings.papers_index, settings.embedding_dimension)
    yield
    await opensearch.close()
    await http_client.aclose()


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title=settings.app_name, version=settings.version, lifespan=lifespan)

    register_exception_handlers(app)
    register_opensearch_error_handler(app)
    app.include_router(health_router.router)
    app.include_router(papers_router.router)

    return app


app = create_app()
```

- [ ] **Step 4: 테스트 통과와 전체 회귀 확인**

Run: `uv run pytest tests/ -v`
Expected: 전체 PASS (503 테스트 포함)

- [ ] **Step 5: 커밋**

```bash
git add app/main.py tests/papers/test_search_api.py
git commit -m "feat: lifespan에서 클라이언트 관리, OpenSearch 연결 오류 503 매핑"
```

---

### Task 13: docker-compose에 OpenSearch와 API 추가

**Files:**
- Modify: `docker-compose.yml`

- [ ] **Step 1: 구현**

`docker-compose.yml`의 `services:` 아래에 추가 (기존 `embedding` 서비스 유지):

```yaml
  opensearch:
    build: docker/opensearch
    container_name: opensearch
    restart: unless-stopped
    environment:
      discovery.type: single-node
      DISABLE_SECURITY_PLUGIN: "true"  # 로컬 개발용 — 운영 배포 시 보안 활성화 필요
      OPENSEARCH_JAVA_OPTS: "-Xms512m -Xmx512m"
    ports:
      - "9200:9200"
    volumes:
      - opensearch-data:/usr/share/opensearch/data
    healthcheck:
      test: ["CMD-SHELL", "curl -sf http://localhost:9200/_cluster/health || exit 1"]
      interval: 10s
      timeout: 5s
      retries: 12

  api:
    build: .
    container_name: paper-search-api
    restart: unless-stopped
    environment:
      OPENSEARCH_URL: http://opensearch:9200
      EMBEDDING_BASE_URL: http://embedding:8000
    ports:
      - "8080:8000"  # 호스트 8000은 vLLM이 사용하므로 8080으로 노출
    depends_on:
      opensearch:
        condition: service_healthy
      embedding:
        condition: service_started
```

파일 끝에 추가:

```yaml
volumes:
  opensearch-data:
```

- [ ] **Step 2: 구성 검증**

Run: `docker compose config --quiet && echo OK`
Expected: `OK`

- [ ] **Step 3: 기동 확인 (도커 사용 가능한 환경에서)**

Run: `docker compose up -d --build opensearch && sleep 30 && curl -sf http://localhost:9200/_cluster/health && curl -sf http://localhost:9200/_cat/plugins | grep nori`
Expected: 클러스터 상태 JSON + `analysis-nori` 플러그인 표시

- [ ] **Step 4: 커밋**

```bash
git add docker-compose.yml
git commit -m "chore: docker-compose에 OpenSearch(Nori)와 API 서비스 추가"
```

---

### Task 14: 통합 테스트 (실제 OpenSearch + vLLM)

**Files:**
- Create: `tests/integration/__init__.py` (빈 파일)
- Test: `tests/integration/test_search_integration.py`

service 계층을 실제 클라이언트로 끝까지 검증한다 (Nori 분석, kNN, 하이브리드 파이프라인).
서비스가 떠 있지 않으면 자동 skip 된다.

- [ ] **Step 1: 통합 테스트 작성**

`tests/integration/test_search_integration.py` 생성:

```python
from collections.abc import AsyncIterator

import httpx
import pytest
from opensearchpy import AsyncOpenSearch

from app.config import get_settings
from app.embeddings import EmbeddingClient
from app.papers import service
from app.papers.index import ensure_search_resources
from app.papers.schemas import PaperCreate


pytestmark = pytest.mark.integration

TEST_INDEX = "papers-integration-test"
EMBEDDING_TIMEOUT_SECONDS = 60.0

BATTERY_PAPER = PaperCreate(
    title="전고체 배터리용 황화물계 고체 전해질",
    authors=["김철수"],
    abstract="황화물계 고체 전해질의 이온 전도도와 계면 안정성을 분석한다",
)
NEURAL_PAPER = PaperCreate(
    title="심층 신경망 모델 경량화 기법",
    authors=["이영희"],
    abstract="프루닝과 양자화를 이용한 신경망 압축 방법을 제안한다",
)


@pytest.fixture
async def opensearch() -> AsyncIterator[AsyncOpenSearch]:
    settings = get_settings()
    client = AsyncOpenSearch(hosts=[settings.opensearch_url])
    try:
        await client.info()
    except Exception:  # noqa: BLE001 — 연결 불가 사유와 무관하게 skip
        await client.close()
        pytest.skip("OpenSearch가 실행 중이지 않습니다 (docker compose up opensearch)")
    yield client
    await client.indices.delete(index=TEST_INDEX, ignore=404)
    await client.close()


@pytest.fixture
async def embeddings() -> AsyncIterator[EmbeddingClient]:
    settings = get_settings()
    http_client = httpx.AsyncClient(
        base_url=settings.embedding_base_url, timeout=EMBEDDING_TIMEOUT_SECONDS
    )
    try:
        response = await http_client.get("/v1/models")
        response.raise_for_status()
    except httpx.HTTPError:
        await http_client.aclose()
        pytest.skip("임베딩 서비스가 실행 중이지 않습니다 (docker compose up embedding)")
    yield EmbeddingClient(http_client=http_client, model=settings.embedding_model)
    await http_client.aclose()


async def test_index_search_and_count_end_to_end(
    opensearch: AsyncOpenSearch, embeddings: EmbeddingClient
) -> None:
    settings = get_settings()
    await ensure_search_resources(opensearch, TEST_INDEX, settings.embedding_dimension)

    battery = await service.add_paper(opensearch, embeddings, TEST_INDEX, BATTERY_PAPER)
    await service.add_paper(opensearch, embeddings, TEST_INDEX, NEURAL_PAPER)

    # 검색식: AND + NOT (Nori 형태소 분석 경유)
    expression_result = await service.search_expression(
        opensearch, TEST_INDEX, "전해질*!신경망", limit=10
    )
    assert expression_result.total == 1
    assert expression_result.papers[0].id == battery.id

    # 구문 검색
    phrase_result = await service.search_expression(
        opensearch, TEST_INDEX, '"고체 전해질"', limit=10
    )
    assert phrase_result.total == 1

    # 개수 조회
    count = await service.count_papers(opensearch, TEST_INDEX, "전해질+신경망")
    assert count == 2

    # 벡터 검색: 발명 내용과 의미가 가까운 논문이 1위
    semantic_result = await service.search_semantic(
        opensearch, embeddings, TEST_INDEX, "고체 전해질 기반 이차전지", limit=2
    )
    assert semantic_result.papers[0].id == battery.id

    # 하이브리드 검색: 정규화 파이프라인 경유
    hybrid_result = await service.search_hybrid(
        opensearch, embeddings, TEST_INDEX, "고체 전해질 배터리", limit=2
    )
    assert hybrid_result.papers[0].id == battery.id
```

- [ ] **Step 2: 서비스 없이 skip 확인**

Run: `uv run pytest tests/integration/ -v` (OpenSearch 미기동 상태)
Expected: SKIPPED ("OpenSearch가 실행 중이지 않습니다")

- [ ] **Step 3: 서비스 기동 후 통과 확인**

Run: `docker compose up -d --build opensearch embedding && sleep 60 && uv run pytest tests/integration/ -v -m integration`
Expected: PASS (GPU/vLLM이 없는 환경이면 임베딩 fixture에서 skip — OpenSearch 검색식/count 검증을 위해 최소한 opensearch는 기동할 것)

- [ ] **Step 4: 커밋**

```bash
git add tests/integration/
git commit -m "test: 실제 OpenSearch/vLLM 대상 통합 테스트 추가"
```

---

### Task 15: 품질 게이트

**Files:** (수정 없음 — 검증만. 실패 시 해당 파일 수정)

- [ ] **Step 1: 포맷과 린트**

Run: `uv run ruff format . && uv run ruff check .`
Expected: `All checks passed!`

- [ ] **Step 2: 타입 검사**

Run: `uv run ty check`
Expected: 에러 0건

- [ ] **Step 3: 인지 복잡도**

Run: `uv run complexipy .`
Expected: 임계값(10) 초과 함수 0건

- [ ] **Step 4: 보안 스캔**

Run: `uv run bandit -r app -q`
Expected: 이슈 0건 (ruff S 룰과 중복 확인용)

- [ ] **Step 5: 전체 테스트**

Run: `uv run pytest tests/ -v`
Expected: 전체 PASS (통합 테스트는 서비스 없으면 skip)

- [ ] **Step 6: 수정 사항이 있으면 커밋**

```bash
git add -A
git commit -m "chore: 품질 게이트 통과를 위한 정리"
```

(수정 사항이 없으면 이 커밋은 생략)

---

### Task 16: 하이브리드 검색의 선택적 검색식 필터 (스펙 §7.1, 2026-06-02 추가)

**Files:**
- Modify: `app/papers/schemas.py`
- Modify: `app/papers/service.py`
- Modify: `app/papers/router.py`
- Test: `tests/papers/test_search_api.py`

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/papers/test_search_api.py` 끝에 추가:

```python
async def test_hybrid_search_with_expression_filters_both_subqueries(
    client, fake_opensearch, fake_embeddings
) -> None:
    response = await client.post(
        "/papers/search/hybrid",
        json={"query": "고체 전해질 배터리", "expression": "배터리*!엔진", "limit": 2},
    )

    assert response.status_code == 200
    expected_filter = {
        "bool": {
            "must": [{"multi_match": {"query": "배터리", "fields": ["title", "abstract"]}}],
            "must_not": [{"multi_match": {"query": "엔진", "fields": ["title", "abstract"]}}],
        }
    }
    queries = fake_opensearch.last_search["body"]["query"]["hybrid"]["queries"]
    assert queries[0] == {
        "bool": {
            "must": [
                {
                    "multi_match": {
                        "query": "고체 전해질 배터리",
                        "fields": ["title", "abstract"],
                    }
                }
            ],
            "filter": [expected_filter],
        }
    }
    assert queries[1] == {
        "knn": {
            "embedding": {
                "vector": [0.2] * EMBEDDING_DIMENSION,
                "k": 2,
                "filter": expected_filter,
            }
        }
    }


async def test_hybrid_search_without_expression_keeps_plain_queries(
    client, fake_opensearch, fake_embeddings
) -> None:
    await client.post("/papers/search/hybrid", json={"query": "고체 전해질 배터리", "limit": 2})

    queries = fake_opensearch.last_search["body"]["query"]["hybrid"]["queries"]
    assert queries[0] == {
        "multi_match": {"query": "고체 전해질 배터리", "fields": ["title", "abstract"]}
    }
    assert "filter" not in queries[1]["knn"]["embedding"]


async def test_hybrid_search_invalid_expression_returns_400(
    client, fake_opensearch, fake_embeddings
) -> None:
    response = await client.post(
        "/papers/search/hybrid", json={"query": "배터리", "expression": "!엔진"}
    )

    assert response.status_code == 400
```

- [ ] **Step 2: 테스트 실패 확인**

Run: `uv run pytest tests/papers/test_search_api.py -v`
Expected: 신규 3개 중 expression 관련 2개 FAIL (422 또는 필터 미적용), 기존 PASS 유지

- [ ] **Step 3: 구현**

`app/papers/schemas.py` — `HybridSearchRequest`를 다음으로 교체:

```python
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
```

`app/papers/service.py` — `search_hybrid`를 다음으로 교체:

```python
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
    bm25_query: dict[str, Any] = {
        "multi_match": {"query": query, "fields": list(query_builder.SEARCH_FIELDS)}
    }
    knn_inner: dict[str, Any] = {"vector": embedding, "k": limit}
    if expression is not None:
        filter_query = query_builder.build_query(kipris.parse(expression))
        bm25_query = {"bool": {"must": [bm25_query], "filter": [filter_query]}}
        knn_inner = {**knn_inner, "filter": filter_query}
    body = {
        "size": limit,
        "_source": _SOURCE_WITHOUT_EMBEDDING,
        "track_total_hits": True,
        "query": {"hybrid": {"queries": [bm25_query, {"knn": {"embedding": knn_inner}}]}},
    }
    response = await opensearch.search(
        index=index, body=body, params={"search_pipeline": HYBRID_PIPELINE_ID}
    )
    return _to_search_response(response)
```

(`from typing import Any` import가 service.py에 없으면 추가.)

`app/papers/router.py` — `search_hybrid` 라우트의 service 호출에 `expression` 전달:

```python
    return await service.search_hybrid(
        opensearch,
        embeddings,
        settings.papers_index,
        payload.query,
        payload.limit,
        expression=payload.expression,
    )
```

- [ ] **Step 4: 테스트 통과 확인**

Run: `uv run pytest tests/ -v`
Expected: 전체 PASS (71개)

- [ ] **Step 5: 통합 테스트 보강 (선택 검증)**

`tests/integration/test_search_integration.py`의 `test_index_search_and_count_end_to_end` 끝에 추가:

```python
    # 하이브리드 + 검색식 필터: 전해질 조건으로 모수를 좁히면 배터리 논문만 잡힌다
    filtered_hybrid = await service.search_hybrid(
        opensearch, embeddings, TEST_INDEX, "모델 경량화", limit=2, expression="전해질*!신경망"
    )
    assert filtered_hybrid.total == 1
    assert filtered_hybrid.papers[0].id == battery.id
```

Run: `uv run pytest tests/integration/ -v` (서비스 기동 시)
Expected: PASS

- [ ] **Step 6: 품질 게이트와 커밋**

```bash
uv run ruff format . && uv run ruff check . && uv run ty check && uv run pytest tests/ -q
git add app/papers/schemas.py app/papers/service.py app/papers/router.py tests/papers/test_search_api.py tests/integration/test_search_integration.py
git commit -m "feat: 하이브리드 검색에 선택적 KIPRIS 검색식 필터 추가"
```

---

### Task 17: UUID v4 기반 ID + 수정(PUT)/삭제(DELETE) API (스펙 §4 ID 정책, 2026-06-02 추가)

**Files:**
- Modify: `app/papers/schemas.py`
- Modify: `app/papers/exceptions.py`
- Modify: `app/papers/service.py`
- Modify: `app/papers/router.py`
- Modify: `tests/papers/conftest.py`
- Test: `tests/papers/test_papers_api.py`, `tests/integration/test_search_integration.py`

배경: 문서 ID를 OpenSearch 자동 생성에서 UUID v4로 전환한다. 기존 개발 데이터는
전부 삭제한다(운영 `papers` 인덱스 삭제 — lifespan이 재생성). PUT은 전체 교체
(임베딩 재계산, upsert 아님), DELETE는 204. 중복 id POST는 409.

- [ ] **Step 1: 테스트 fake 갱신** — `tests/papers/conftest.py`의 `FakeOpenSearch`에서
  `index` 메서드를 제거하고 다음 3개 메서드로 교체 (import에 `ConflictError` 추가):

```python
from opensearchpy.exceptions import ConflictError, NotFoundError
```

```python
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
```

- [ ] **Step 2: 실패하는 테스트 작성** — `tests/papers/test_papers_api.py`를 다음 내용으로 갱신:
  - 파일 상단에 `import uuid` 추가
  - 기존 `test_add_paper_returns_201_with_paper`의 `assert body["id"] == "paper-1"` 을
    `assert uuid.UUID(body["id"]).version == 4` 로 교체
  - 기존 `test_add_paper_indexes_document_embedding`에서 `fake_opensearch.documents["paper-1"]` 을
    응답의 id로 조회하도록 교체:

```python
async def test_add_paper_indexes_document_embedding(client, fake_opensearch, fake_embeddings) -> None:
    created = await client.post("/papers", json=PAPER_PAYLOAD)

    stored = fake_opensearch.documents[created.json()["id"]]
    assert stored["embedding"] == [0.1] * EMBEDDING_DIMENSION
    assert stored["title"] == PAPER_PAYLOAD["title"]
    assert "id" not in stored  # 문서 본문에 id 필드를 중복 저장하지 않는다
```

  - 기존 `test_get_unknown_paper_returns_404`의 경로를 `f"/papers/{uuid.uuid4()}"` 로 교체
  - 파일 끝에 신규 테스트 추가:

```python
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


async def test_add_paper_rejects_malformed_id(client, fake_opensearch, fake_embeddings) -> None:
    response = await client.post("/papers", json={**PAPER_PAYLOAD, "id": "not-a-uuid"})

    assert response.status_code == 422


async def test_get_paper_malformed_id_returns_422(client, fake_opensearch) -> None:
    response = await client.get("/papers/not-a-uuid")

    assert response.status_code == 422


UPDATED_PAYLOAD = {
    "title": "수정된 제목",
    "authors": ["박민수"],
    "abstract": "수정된 초록",
}


async def test_update_paper_replaces_document_and_reembeds(
    client, fake_opensearch, fake_embeddings
) -> None:
    created = await client.post("/papers", json=PAPER_PAYLOAD)
    paper_id = created.json()["id"]

    response = await client.put(f"/papers/{paper_id}", json=UPDATED_PAYLOAD)

    assert response.status_code == 200
    assert response.json() == {"id": paper_id, **UPDATED_PAYLOAD}
    stored = fake_opensearch.documents[paper_id]
    assert stored["title"] == UPDATED_PAYLOAD["title"]
    assert stored["embedding"] == [0.1] * EMBEDDING_DIMENSION  # 임베딩 재계산됨


async def test_update_unknown_paper_returns_404(client, fake_opensearch, fake_embeddings) -> None:
    response = await client.put(f"/papers/{uuid.uuid4()}", json=UPDATED_PAYLOAD)

    assert response.status_code == 404


async def test_update_paper_rejects_blank_title(client, fake_opensearch, fake_embeddings) -> None:
    created = await client.post("/papers", json=PAPER_PAYLOAD)

    response = await client.put(
        f"/papers/{created.json()['id']}", json={**UPDATED_PAYLOAD, "title": "   "}
    )

    assert response.status_code == 422


async def test_delete_paper_returns_204_and_removes_document(
    client, fake_opensearch, fake_embeddings
) -> None:
    created = await client.post("/papers", json=PAPER_PAYLOAD)
    paper_id = created.json()["id"]

    response = await client.delete(f"/papers/{paper_id}")

    assert response.status_code == 204
    assert paper_id not in fake_opensearch.documents
    assert (await client.get(f"/papers/{paper_id}")).status_code == 404


async def test_delete_unknown_paper_returns_404(client, fake_opensearch) -> None:
    response = await client.delete(f"/papers/{uuid.uuid4()}")

    assert response.status_code == 404
```

- [ ] **Step 3: 테스트 실패 확인**

Run: `uv run pytest tests/papers/test_papers_api.py -v`
Expected: 신규/수정 테스트 다수 FAIL (405 Method Not Allowed, AttributeError 등)

- [ ] **Step 4: 구현**

`app/papers/schemas.py` — `PaperCreate`를 다음 구조로 교체 (`import uuid` 추가):

```python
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
    """id를 생략하면 서버가 UUID v4를 생성한다."""

    id: uuid.UUID | None = None


class PaperUpdate(PaperContent):
    """PUT 전체 교체 요청 본문 (모든 필드 필수)."""
```

`app/papers/exceptions.py` — 추가:

```python
from app.exceptions import BadRequest, DetailedException, NotFound
```

```python
class PaperAlreadyExists(DetailedException):
    status_code = 409
    detail = "이미 존재하는 논문 ID입니다"
```

`app/papers/service.py` — `add_paper`를 교체하고 `update_paper`/`delete_paper`/`_build_document` 추가
(import에 `import uuid`, `ConflictError`, `PaperAlreadyExists`, `PaperContent`, `PaperUpdate` 추가):

```python
async def add_paper(
    opensearch: AsyncOpenSearch,
    embeddings: EmbeddingClient,
    index: str,
    paper: PaperCreate,
) -> PaperResponse:
    """논문을 임베딩과 함께 색인한다. id가 없으면 UUID v4를 생성하고, 중복이면 409."""
    paper_id = str(paper.id) if paper.id is not None else str(uuid.uuid4())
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
```

`app/papers/router.py` — `import uuid` 추가, `get_paper`의 `paper_id: str`을 `paper_id: uuid.UUID`로
변경하고 service 호출 시 `str(paper_id)` 전달. PUT/DELETE 라우트 추가 (schemas import에 `PaperUpdate` 추가):

```python
@router.put("/{paper_id}")
async def update_paper(
    paper_id: uuid.UUID,
    payload: PaperUpdate,
    opensearch: OpenSearchDep,
    embeddings: EmbeddingsDep,
    settings: SettingsDep,
) -> PaperResponse:
    return await service.update_paper(
        opensearch, embeddings, settings.papers_index, str(paper_id), payload
    )


@router.delete("/{paper_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_paper(
    paper_id: uuid.UUID,
    opensearch: OpenSearchDep,
    settings: SettingsDep,
) -> None:
    await service.delete_paper(opensearch, settings.papers_index, str(paper_id))
```

- [ ] **Step 5: 테스트 통과 확인**

Run: `uv run pytest tests/ -q`
Expected: 전체 PASS

- [ ] **Step 6: 통합 테스트 보강** — `test_index_search_and_count_end_to_end` 끝에 추가:

```python
    # 수정: 임베딩 재계산 후에도 시맨틱 검색이 동작
    await service.update_paper(
        opensearch,
        embeddings,
        TEST_INDEX,
        battery.id,
        PaperUpdate(
            title="전고체 배터리용 산화물계 고체 전해질",
            authors=["김철수"],
            abstract="산화물계 고체 전해질의 이온 전도도를 분석한다",
        ),
    )
    updated = await service.get_paper(opensearch, TEST_INDEX, battery.id)
    assert "산화물계" in updated.title

    # 삭제: 삭제 후 count가 줄어든다
    await service.delete_paper(opensearch, TEST_INDEX, battery.id)
    assert await service.count_papers(opensearch, TEST_INDEX, "전해질+신경망") == 1
```

(import에 `PaperUpdate` 추가. 기존 어서션과의 순서: 이 블록은 함수 맨 끝에 추가 —
앞의 검색 어서션들이 삭제 전 상태를 전제로 하기 때문.)

Run: `uv run pytest tests/integration/ -v` (서비스 기동 시 PASS, 아니면 skip)

- [ ] **Step 7: 기존 개발 데이터 삭제 (스펙 §2 ID 정책)**

```bash
curl -sf -X DELETE http://localhost:9200/papers || echo "papers 인덱스 없음 (OK)"
```

(운영 `papers` 인덱스의 기존 자동 생성 ID 데이터 제거. 앱 재기동 시 lifespan이 재생성.)

- [ ] **Step 8: 품질 게이트와 커밋**

```bash
uv run ruff format . && uv run ruff check . && uv run ty check && uv run pytest tests/ -q
git add app/papers/ tests/papers/ tests/integration/
git commit -m "feat: UUID v4 기반 논문 ID와 수정/삭제 API 추가"
```

---

### Task 18: 임의 문자열 ID 허용 (스펙 §4 ID 정책 완화, 2026-06-02)

**Files:**
- Modify: `app/papers/schemas.py`
- Modify: `app/papers/service.py`
- Modify: `app/papers/router.py`
- Test: `tests/papers/test_papers_api.py`

배경: `id`를 UUID로 강제하지 않는다. 사용자는 임의의 비공백 문자열 id를 쓸 수 있고,
생략하면 기존처럼 서버가 uuid4를 생성한다. 경로 파라미터도 `str`로 되돌린다
(임의 문자열 id로 만든 문서에 GET/PUT/DELETE가 가능해야 함).

- [ ] **Step 1: 실패하는 테스트 작성** — `tests/papers/test_papers_api.py` 수정:

기존 4개 테스트를 교체한다:
- `test_add_paper_rejects_malformed_id` 삭제 → 아래 2개로 교체
- `test_get_paper_malformed_id_returns_422` / `test_update_paper_malformed_id_returns_422` /
  `test_delete_paper_malformed_id_returns_422` 삭제 → 임의 문자열 id 라운드트립 테스트로 교체

```python
async def test_add_paper_with_custom_string_id(client, fake_opensearch, fake_embeddings) -> None:
    response = await client.post("/papers", json={**PAPER_PAYLOAD, "id": "KR-2026-001234"})

    assert response.status_code == 201
    assert response.json()["id"] == "KR-2026-001234"
    assert "KR-2026-001234" in fake_opensearch.documents


async def test_add_paper_rejects_blank_id(client, fake_opensearch, fake_embeddings) -> None:
    response = await client.post("/papers", json={**PAPER_PAYLOAD, "id": "   "})

    assert response.status_code == 422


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
```

기존 `test_add_paper_returns_201_with_paper`의 `uuid.UUID(body["id"]).version == 4`
어서션은 **유지** (id 생략 시 uuid4 생성은 그대로).

- [ ] **Step 2: 테스트 실패 확인**

Run: `uv run pytest tests/papers/test_papers_api.py -v`
Expected: 신규 테스트 FAIL (422 — UUID 검증이 아직 살아 있음)

- [ ] **Step 3: 구현**

`app/papers/schemas.py` — `PaperCreate`를 교체 (`import uuid` 제거):

```python
class PaperCreate(PaperContent):
    """id는 임의의 비공백 문자열. 생략하면 서버가 UUID v4를 생성한다."""

    id: str | None = None

    @field_validator("id")
    @classmethod
    def validate_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _require_text(value)
```

`app/papers/service.py` — `add_paper`의 id 결정 줄을 교체:

```python
    paper_id = paper.id if paper.id is not None else str(uuid.uuid4())
```

(`import uuid`는 uuid4 생성에 여전히 필요 — 유지.)

`app/papers/router.py` — `import uuid` 제거, GET/PUT/DELETE의 `paper_id: uuid.UUID`를
`paper_id: str`로 되돌리고 `str(paper_id)` 변환을 `paper_id` 직접 전달로 단순화.

- [ ] **Step 4: 테스트 통과 확인**

Run: `uv run pytest tests/ -q`
Expected: 전체 PASS

- [ ] **Step 5: 품질 게이트와 커밋**

```bash
uv run ruff format . && uv run ruff check . && uv run ty check && uv run pytest tests/ -q
git add app/papers/schemas.py app/papers/service.py app/papers/router.py tests/papers/test_papers_api.py
git commit -m "feat: 논문 ID에 임의 문자열 허용 (생략 시 UUID4 생성 유지)"
```

---

### Task 19: 벡터 검색에 코사인 유사도(similarity) 노출 (스펙 §4, 2026-06-02)

**Files:**
- Modify: `app/papers/schemas.py`
- Modify: `app/papers/service.py`
- Test: `tests/papers/test_search_api.py`, `tests/integration/test_search_integration.py`

배경: semantic 검색 응답에 OpenSearch `_score`(그대로 유지) 외에 코사인 유사도
`similarity`를 함께 제공한다. innerproduct space + L2 정규화 임베딩이므로 `_score`에서
산술 역산만 한다 (검색 후 재계산 없음). expression/hybrid는 `null`.

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/papers/test_search_api.py`에서 — semantic 응답에 similarity가 채워지고
expression 응답에는 null인지 검증. 기존 `test_semantic_search_uses_query_embedding`
바로 뒤에 추가:

```python
async def test_semantic_search_includes_cosine_similarity(client, fake_opensearch, fake_embeddings) -> None:
    hit = {**SAMPLE_HIT, "_score": 1.42}  # innerproduct: score-1 = cosine
    fake_opensearch.search_response = hits_response(1, [hit])

    response = await client.post("/papers/search/semantic", json={"query": "이차전지"})

    paper = response.json()["papers"][0]
    assert paper["score"] == 1.42
    assert paper["similarity"] == pytest.approx(0.42)


async def test_semantic_similarity_for_negative_inner_product(client, fake_opensearch, fake_embeddings) -> None:
    hit = {**SAMPLE_HIT, "_score": 0.5}  # score<1 → cos = 1 - 1/score = -1.0
    fake_opensearch.search_response = hits_response(1, [hit])

    response = await client.post("/papers/search/semantic", json={"query": "이차전지"})

    assert response.json()["papers"][0]["similarity"] == pytest.approx(-1.0)


async def test_expression_search_has_null_similarity(client, fake_opensearch) -> None:
    fake_opensearch.search_response = hits_response(1, [SAMPLE_HIT])

    response = await client.post("/papers/search/expression", json={"expression": "배터리"})

    assert response.json()["papers"][0]["similarity"] is None
```

(파일 상단에 `import pytest`가 없으면 추가.)

- [ ] **Step 2: 테스트 실패 확인**

Run: `uv run pytest tests/papers/test_search_api.py -v`
Expected: 신규 3개 중 similarity 검증 FAIL (필드 없음 → KeyError 또는 None)

- [ ] **Step 3: 구현**

`app/papers/schemas.py` — `PaperSearchResult`에 필드 추가:

```python
class PaperSearchResult(PaperResponse):
    score: float
    similarity: float | None = None
    """코사인 유사도. semantic 검색에서만 채워지고 그 외에는 None."""
```

`app/papers/service.py` —
① `_score`에서 코사인을 역산하는 순수 헬퍼 추가 (innerproduct 변환의 역):

```python
def _cosine_from_score(score: float) -> float:
    """OpenSearch innerproduct knn _score를 코사인 유사도로 역산한다.

    L2 정규화 임베딩이라 내적 = 코사인. OpenSearch 변환:
    내적 ≥ 0 → score = 내적 + 1, 내적 < 0 → score = 1 / (1 - 내적).
    """
    if score >= 1.0:
        return score - 1.0
    return 1.0 - 1.0 / score
```

② `_to_search_response`가 similarity 채움 여부를 선택하도록 파라미터 추가:

```python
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
```

③ `search_semantic`의 반환만 `with_similarity=True`로 변경:

```python
    return _to_search_response(response, with_similarity=True)
```

(expression/hybrid는 기존 `_to_search_response(response)` 그대로 — similarity None.)

- [ ] **Step 4: 테스트 통과 확인**

Run: `uv run pytest tests/ -q`
Expected: 전체 PASS

- [ ] **Step 5: 통합 테스트 보강** — `test_index_search_and_count_end_to_end`의
  semantic 검색 어서션 블록에 similarity 범위 검증 추가:

```python
    assert semantic_result.papers[0].similarity is not None
    assert -1.0 <= semantic_result.papers[0].similarity <= 1.0
```

(기존 `semantic_result.papers[0].id == battery.id` 어서션 바로 뒤.)

Run: `uv run pytest tests/integration/ -v` (서비스 기동 시 PASS)

- [ ] **Step 6: 품질 게이트와 커밋**

```bash
uv run ruff format . && uv run ruff check . && uv run ty check && uv run pytest tests/ -q
git add app/papers/schemas.py app/papers/service.py tests/papers/test_search_api.py tests/integration/test_search_integration.py
git commit -m "feat: 벡터 검색 응답에 코사인 유사도(similarity) 추가"
```
