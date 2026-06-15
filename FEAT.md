# 특허 선행 기술 조사를 위한 API 

변리사들이 특허 선행 기술 조사를 위해 관련이 있는 논문을 검색할 수 있도록 API를 제공합니다.

## 요구 사항

### 데이터 추가

- 사용자가 논문을 추가할 수 있어야 하고 논문은 제목(title, str 타입), 저자(authors, list[str] 타입), 초록(abstract, str 타입) 을 추가할 수 있어야 함

### 검색

단일 엔드포인트 `POST /papers/search` 로 검색한다. 요청에서 다음을 지정한다.

- **검색 필드(`field`)**: `title`(제목) / `abstract`(초록) / `both`(제목+초록). 기본 `both`.
- **랭킹 방식(`ranking`)**: `bm25` / `vector` / `hybrid`. 기본 `hybrid`.
  - `bm25`: Nori 분석 기반 어휘 검색(multi_match). `total`은 조건을 만족하는 정확한 개수다.
  - `vector`: kNN 벡터 검색. 단일 필드일 때 코사인 `similarity`를 함께 반환한다.
  - `hybrid`: BM25와 벡터 점수를 검색 시점 인라인 파이프라인으로 정규화·융합한다.
- **가중치(`boost`)**: 중첩 객체 `{ title, abstract, bm25, vector }`.
  - `title`/`abstract`: 필드별 가중치(BM25 multi_match 및 벡터 kNN에 적용).
  - `bm25`/`vector`: 하이브리드 융합 시 두 성분의 상대 가중치(내부에서 합=1로 정규화).

필드별 가중치/필드 선택을 벡터 검색에도 적용하기 위해, 색인 시 임베딩을 제목·초록으로 분리해
`title_embedding` / `abstract_embedding` 두 필드에 저장한다.

> 참고: KIPRIS 검색식과 개수 조회(count)는 추후 재도입 예정이며, 현재 코드에서는 제거되어 있다.

## 기술 스택

- FastAPI 와 OpenSearch 를 사용
  - Nori 분석기를 사용하여 한글 분석을 할 수 있어야 하고 일단은 다음과 같이 설저 한다. ( 만약 더 좋은 설정이 있다면 수정 할 것 )
  ```json
  {
    "char_filter": [],
    "tokenizer": "nori_tokenizer",
    "filter": ["nori_part_of_speech", "nori_readingform", "lowercase", "stop", "stemmer"]
  }
  ```
  - 오픈 서치는 도커로 배포를 하고, docker/opensearch/Dockerfile 파일을 참고

- 임베딩 모델은 vLLM 을 이용하여 배포 하였고, 자세한 내용을 docker-compose.yml 파일에 정의 되어 있음
