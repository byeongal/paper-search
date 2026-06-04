# 특허 선행 기술 조사 논문 검색 API — 설계 스펙

- 날짜: 2026-06-02
- 근거 문서: `FEAT.md`
- 상태: 사용자 승인 완료 (아키텍처/API 1부, 인덱스/파서/인프라 2부 모두 승인)

## 1. 개요

변리사가 특허 선행 기술 조사를 위해 논문을 등록하고 검색하는 FastAPI 기반 API.
저장소는 OpenSearch 단일 저장소이며, 한글 분석(Nori), 벡터 검색(voyage-4-nano 임베딩),
KIPRIS 검색식 기반 검색, 하이브리드 검색을 제공한다.

## 2. 확정된 요구사항 결정

| 결정 항목 | 결정 내용 |
|---|---|
| 검색 API 형태 | 벡터 / 검색식 / 하이브리드 — **엔드포인트 3개 분리** |
| 개수 제공 | 모든 검색 응답에 `total` 포함 + **별도 count 엔드포인트** |
| 저장소 | **OpenSearch 단일 저장소** (RDB 미사용, 기존 `app/database.py`는 변경하지 않음) |
| 데이터 API 범위 | **추가 + 단건 조회 + 수정(PUT) + 삭제(DELETE)** (벌크는 범위 외, 2026-06-02 수정/삭제 편입) |
| ID 정책 (2026-06-02 추가, 같은 날 완화) | 클라이언트는 **임의의 비공백 문자열** `id`를 줄 수 있고, 없으면 서버가 **UUID v4** 생성. 중복 id는 409. 기존 OpenSearch 자동 생성 ID 데이터는 전부 삭제(개발 데이터) |
| KIPRIS 연산자 범위 | `*`(AND), `+`(OR), `!`(NOT), `""`(구문), 괄호 그룹핑. `^n`(NEAR), `?`(절단) 미지원 |
| 검색식 파서 | **직접 작성한 재귀 하강 파서** (라이브러리 미사용) |
| 하이브리드 방식 | **점수 융합** — BM25(multi_match) + 벡터, OpenSearch `hybrid` 쿼리 + 정규화 파이프라인 |
| 페이징 | `limit`만 지원 (기본 10, 최대 100). offset 페이징은 요구사항에 없어 제외 (YAGNI) |

## 3. 아키텍처

### 3.1 모듈 구조

```
app/
├── config.py            # 설정 추가: opensearch_url, embedding_base_url, embedding_model,
│                        #   embedding_dimension(2048), papers_index
├── opensearch.py        # AsyncOpenSearch 클라이언트 생성/종료 (lifespan에서 관리)
├── embeddings.py        # vLLM /v1/embeddings 호출 (httpx.AsyncClient), 쿼리/문서 프롬프트 구분
└── papers/              # 논문 도메인 (도메인별 폴더 컨벤션)
    ├── __init__.py
    ├── router.py        # 엔드포인트 6개
    ├── schemas.py       # 요청/응답 Pydantic 모델 (CustomModel 상속)
    ├── service.py       # 색인/검색 로직
    ├── dependencies.py  # 클라이언트 의존성 (Annotated[T, Depends(...)])
    ├── exceptions.py    # 도메인 예외
    ├── kipris.py        # KIPRIS 검색식 토크나이저 + 재귀 하강 파서 → AST
    ├── query_builder.py # AST → OpenSearch bool 쿼리 변환
    └── index.py         # 인덱스 매핑/분석기/하이브리드 파이프라인 정의 + 기동 시 생성
```

### 3.2 데이터 흐름

- **논문 추가**: `POST /papers` → `제목\n초록`으로 문서 임베딩(2048차원) 생성 →
  OpenSearch에 본문 + 벡터 색인 → 생성된 문서 반환 (201)
- **검색**: 요청 → (semantic/hybrid) 쿼리 임베딩 생성 / (expression) 파서로 AST → bool 쿼리 →
  OpenSearch 검색 → `total` + 결과 목록 반환

### 3.3 임베딩 (voyage-4-nano via vLLM)

- vLLM OpenAI 호환 API: `POST {EMBEDDING_BASE_URL}/v1/embeddings`, 모델명 `voyage-4-nano`
- 모델은 용도별 프롬프트를 요구한다 (`models/voyage-4-nano/config_sentence_transformers.json`에서 확인):
  - 문서 색인: `"Represent the document for retrieval: "` + 텍스트
  - 검색 쿼리: `"Represent the query for retrieving supporting documents: "` + 텍스트
- 출력은 L2 정규화됨(모델의 `Normalize` 모듈) → 내적 = 코사인 유사도
- 기본 차원 2048 (matryoshka: 2048/1024/512/256 지원, 기본값 사용)
- 호출은 `httpx.AsyncClient` 직접 사용 (openai SDK 미도입 — YAGNI)

## 4. API 명세

| 메서드/경로 | 요청 본문 | 동작 | 응답 |
|---|---|---|---|
| `POST /papers` | `{id?, title, authors, abstract}` | 논문 추가 (id는 임의 문자열, 생략 시 UUID4 생성, 중복 시 409) | 201, `{id, title, authors, abstract}` |
| `GET /papers/{paper_id}` | — | 단건 조회 | 200 / 404 |
| `PUT /papers/{paper_id}` | `{title, authors, abstract}` | 전체 교체 (임베딩 재계산, upsert 아님) | 200 / 404 |
| `DELETE /papers/{paper_id}` | — | 삭제 | 204 / 404 |
| `POST /papers/search/semantic` | `{query, limit=10}` | 발명 내용 → kNN 벡터 검색 | `{total, papers: [...]}` |
| `POST /papers/search/expression` | `{expression, limit=10}` | KIPRIS 검색식 → 제목+초록 multi_match | `{total, papers: [...]}` |
| `POST /papers/search/hybrid` | `{query, expression?, limit=10}` | BM25 + 벡터 점수 융합 (선택적 검색식 필터) | `{total, papers: [...]}` |
| `POST /papers/count` | `{expression}` | 검색식에 맞는 논문 개수만 | `{total}` |

- 검색 결과 항목: `{id, title, authors, abstract, score, similarity?}`
- `total`은 `track_total_hits=true`로 정확한 개수를 반환한다.
  단, semantic 검색은 kNN 특성상 상위 k개 기준의 개수이다(전체 모수 개수는
  expression 검색과 `POST /papers/count`가 담당).
- 코사인 유사도 (`similarity`, 2026-06-02 추가):
  - **semantic 검색에서만** 채워진다 (expression/hybrid는 `null`).
  - 인덱스가 `innerproduct` space이고 임베딩이 L2 정규화되어 내적 = 코사인이다.
    OpenSearch knn `_score`에서 산술 역산만 한다 (검색 후 재계산·재임베딩 없음):
    `score ≥ 1 → cos = score − 1`, `score < 1 → cos = 1 − 1/score`.
  - hybrid는 정규화 파이프라인(min_max)이 `_score`를 변형하므로 코사인 복원 불가 → `null`.
- `limit`: 기본 10, 최소 1, 최대 100
- 입력 검증(Pydantic 스키마 경계 검증):
  - `title`, `abstract`, `query`, `expression`: 공백만으로 구성 불가 (strip 후 길이 ≥ 1)
  - `authors`: 최소 1명, 각 항목 공백 불가
- ID 정책 (2026-06-02 추가, 같은 날 완화):
  - `POST /papers` 본문의 `id`는 선택 — **임의의 비공백 문자열 허용** (strip 후 길이 ≥ 1).
    생략하면 서버가 `uuid4()` 문자열을 생성
  - 경로 파라미터 `paper_id`는 평범한 `str` — 형식 제한 없음
    (참고: OpenSearch `_id`는 512바이트 제한이 있고, URL 경로 특성상 `/` 포함 id는
    인코딩 없이 접근 불가 — 별도 검증은 두지 않음, 사용자 결정)
  - OpenSearch `create` API(op_type=create)로 색인해 중복 id를 409로 매핑
  - `PUT`은 전체 교체 — 모든 필드 필수, 제목/초록이 바뀌므로 임베딩 재계산.
    존재하지 않는 id면 404 (upsert 아님 — "수정" 의미론)
  - `DELETE` 성공은 204 No Content

## 5. OpenSearch 인덱스 (`papers`)

### 5.1 settings

```jsonc
{
  "index.knn": true,
  "analysis": {
    "analyzer": {
      "korean": {
        "type": "custom",
        "char_filter": [],
        "tokenizer": "nori_tokenizer",
        "filter": ["nori_part_of_speech", "nori_readingform", "lowercase", "stop", "stemmer"]
      }
    }
  }
}
```

- FEAT.md에 제시된 Nori 설정을 그대로 사용한다.
- `nori_tokenizer`의 `decompound_mode`는 기본값(`discard`)을 유지한다.
  근거: `mixed`는 복합어 재현율을 높이지만 원형 토큰과 분해 토큰의 위치가 중복되어
  구문 검색(`"..."`, match_phrase)의 정확성이 깨질 수 있다. 구문 검색을 지원하므로
  기본값이 안전하다. (FEAT.md의 "더 좋은 설정이 있다면 수정" 단서에 대한 검토 결과)

### 5.2 mappings

```jsonc
{
  "title":     { "type": "text", "analyzer": "korean" },
  "abstract":  { "type": "text", "analyzer": "korean" },
  "authors":   { "type": "keyword" },
  "embedding": {
    "type": "knn_vector",
    "dimension": 2048,
    "method": { "name": "hnsw", "engine": "faiss", "space_type": "innerproduct" }
  }
}
```

- `space_type: innerproduct` 근거: 임베딩이 L2 정규화되어 내적 = 코사인이며,
  faiss 엔진은 2048차원을 안정적으로 지원한다.
- 인덱스와 하이브리드 검색 파이프라인은 앱 기동 시(lifespan) 존재하지 않으면 생성한다
  (idempotent — 이미 있으면 건너뜀).

## 6. KIPRIS 검색식

### 6.1 공식 문법 조사 결과

출처: [KIPRIS 검색도움말 — 검색공통기능](https://www.kipris.or.kr/khome/board/help/basic.do)

| 연산자 | 기호 | 의미 | 예시 | 본 API 지원 |
|---|---|---|---|---|
| AND | `*` | 모든 키워드 포함 | `휴대폰*케이스` | ✅ |
| OR | `+` | 키워드 중 하나라도 포함 | `단어검색+검색` | ✅ |
| NOT | `!` | 뒤의 키워드 제외. **단독 사용 불가, AND와 함께만** | `자동차*!엔진` | ✅ |
| 구문검색 | `"..."` | 검색어가 순서대로 인접 | `"데이터 신호"` | ✅ |
| 괄호 | `(...)` | 그룹핑 / 우선순위 변경 | `(자동차+차량)*엔진` | ✅ |
| NEAR | `^n` | n단어(1~3) 이내 인접, 어순 고려 | `자동차^2각도` | ❌ 미지원 |
| 절단 | `?` | 번호 일부 생략 (특허번호용) | `?-2012-0001234` | ❌ 미지원 |

- 미지원 연산자(`^`, `?`)가 검색식에 나타나면 "지원하지 않는 연산자"라는 400 에러로
  명확히 안내한다 (조용히 무시하지 않는다).

### 6.2 파서 문법 (재귀 하강)

우선순위: 괄호 > NOT > AND(`*`) > OR(`+`)

```
expr     := and_expr ( "+" and_expr )*          # OR
and_expr := operand ( "*" operand )*            # AND
operand  := "!" primary | primary               # NOT — AND 항 안에서만 허용
primary  := "(" expr ")" | '"문구"' | 단어
```

- KIPRIS 규칙 검증: `!`는 단독(`!엔진`)·OR 직속(`자동차+!엔진`) 사용 시 400 에러.
  `자동차*!엔진`처럼 AND와 함께만 허용.
- AST 노드는 frozen dataclass (불변 패턴).
- 토크나이저가 각 토큰의 위치를 유지하여 에러 메시지에 위치를 포함한다.
  예: `7번째 문자: 닫는 괄호가 없습니다`
- 파서(`kipris.py`)와 쿼리 빌더(`query_builder.py`)는 순수 함수
  (문자열 → AST → dict)로, OpenSearch 없이 단위 테스트 가능하다.

### 6.3 AST → OpenSearch 쿼리 매핑

검색 대상 필드는 제목 + 초록 (`multi_match`, FEAT.md 요구사항).

| AST 노드 | OpenSearch 쿼리 |
|---|---|
| 단어 | `multi_match(query=단어, fields=[title, abstract])` |
| `"문구"` | `multi_match(type=phrase)` |
| `A*B` | `bool.must=[A, B]` |
| `A+B` | `bool.should=[A, B], minimum_should_match=1` |
| `A*!B` | `bool.must=[A], must_not=[B]` |

## 7. 하이브리드 검색

- OpenSearch 네이티브 `hybrid` 쿼리: `[multi_match(BM25, title+abstract), knn(쿼리 임베딩)]`
- 점수 정규화: search pipeline `normalization-processor`
  - 정규화: `min_max`, 결합: `arithmetic_mean`, 가중치 0.5 / 0.5
- 파이프라인은 앱 기동 시 생성(idempotent)하고, 하이브리드 검색 요청에서
  `search_pipeline` 파라미터로 지정한다.

### 7.1 선택적 검색식 필터 (2026-06-02 추가 결정)

- `expression`(KIPRIS 검색식)은 선택 필드다. 주어지면 검색식 조건을 만족하는
  논문만을 대상으로 BM25+벡터 점수 융합 랭킹을 수행한다. 없으면 기존 동작 그대로.
- 필터는 점수에 영향을 주지 않으며 두 서브쿼리 모두에 적용한다:
  - BM25 서브쿼리: `bool.must=[multi_match] + bool.filter=[검색식 쿼리]`
  - kNN 서브쿼리: `knn.embedding.filter = 검색식 쿼리` (efficient k-NN filtering)
- 잘못된 검색식은 동일하게 400(`InvalidSearchExpression`)으로 매핑된다.
- 근거: 변리사가 검색식으로 모수를 통제하면서 그 안에서 유사도 순으로 보는
  워크플로우. (기존 §11의 제외 항목을 사용자 요구로 범위에 편입)

## 8. 에러 처리

기존 `app/exceptions.py`의 베이스를 상속한다 (컨벤션: service에서 맨 `HTTPException` 금지).

| 상황 | 예외 (`app/papers/exceptions.py`) | HTTP |
|---|---|---|
| 잘못된 검색식 | `InvalidSearchExpression(BadRequest)` | 400 + 위치/원인 메시지 |
| 논문 없음 (GET/PUT/DELETE) | `PaperNotFound(NotFound)` | 404 |
| 중복 논문 ID (POST) | `PaperAlreadyExists(DetailedException, status 409)` | 409 |
| 임베딩 서비스 다운 | `EmbeddingUnavailable(DetailedException, status 503)` | 503 |
| OpenSearch 다운 | `SearchUnavailable(DetailedException, status 503)` | 503 |

- 503 계열: 원인 예외의 상세 컨텍스트는 서버 로그에 남기고, 클라이언트에는
  사용자 친화적 메시지만 반환한다.
- 존재 검증(`GET /papers/{paper_id}`)은 `dependencies.py`에 모아 재사용한다.

## 9. 테스트 전략

1. **단위 테스트** (외부 의존 없음)
   - 파서: 연산자별 / 중첩 괄호 / 우선순위 / NOT 규칙 위반 / 미지원 연산자 /
     빈 입력 / 닫히지 않은 괄호·따옴표 등 에러 케이스 전수
   - 쿼리 빌더: AST → OpenSearch dict 변환 케이스
2. **API 테스트**
   - 기존 `client` fixture(httpx `AsyncClient` + `ASGITransport`) 사용
   - 가짜 OpenSearch/임베딩 클라이언트를 `app.dependency_overrides`로 주입
     (컨벤션: monkeypatch 금지)
3. **통합 테스트** (`@pytest.mark.integration`)
   - 실제 docker OpenSearch + vLLM 대상 스모크 테스트:
     Nori 분석, kNN, 하이브리드 끝까지 검증
   - 서비스가 떠 있지 않으면 skip

## 10. 인프라

### 10.1 docker-compose.yml 추가 서비스

```yaml
opensearch:
  build: docker/opensearch          # OpenSearch 3.3.2 + analysis-nori (기존 Dockerfile)
  environment:
    discovery.type: single-node
    DISABLE_SECURITY_PLUGIN: "true" # 로컬 개발용 — 운영 배포 시 보안 활성화 필요
  ports: ["9200:9200"]
  healthcheck: curl -f http://localhost:9200/_cluster/health

api:
  build: .                          # 기존 앱 Dockerfile
  ports: ["8080:8000"]
  depends_on: [opensearch, embedding]
```

(기존 `embedding`(vLLM) 서비스는 그대로 유지)

### 10.2 설정 (환경 변수)

| 환경 변수 | 기본값 (로컬) |
|---|---|
| `OPENSEARCH_URL` | `http://localhost:9200` |
| `EMBEDDING_BASE_URL` | `http://localhost:8000` |
| `EMBEDDING_MODEL` | `voyage-4-nano` |
| `EMBEDDING_DIMENSION` | `2048` |
| `PAPERS_INDEX` | `papers` |

### 10.3 의존성 변경 (pyproject.toml)

- `opensearch-py` → `opensearch-py[async]` (AsyncOpenSearch에 aiohttp 필요)
- 임베딩 호출용 `httpx`는 `fastapi[standard]`에 이미 포함 — 추가 의존성 없음

## 11. 범위 외 (명시적 제외)

- 논문 벌크 추가 API (수정/삭제는 2026-06-02 범위 편입 — §4 참고)
- offset 기반 페이징
- NEAR(`^n`), 절단(`?`) 연산자
- RDB 저장 (기존 `app/database.py` 스켈레톤은 변경하지 않고 그대로 둠)
- 인증/권한
