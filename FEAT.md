# 특허 선행 기술 조사를 위한 API 

변리사들이 특허 선행 기술 조사를 위해 관련이 있는 논문을 검색할 수 있도록 API를 제공합니다.

## 요구 사항

### 데이터 추가

- 사용자가 논문을 추가할 수 있어야 하고 논문은 제목(title, str 타입), 저자(authors, list[str] 타입), 초록(abstract, str 타입) 을 추가할 수 있어야 함

### 검색

- 발명의 내용을 입력으로 하면 벡터 검색을 이용하여 관련이 있는 논문을 검색할 수 있어야 한다.
- KIPRIS 검색식을 이용하여 특정 조건을 만족하는 검색을 수행할 수 있어야 한다.
  - 검색식은 키워드와 검색 연산자로 구성 되어 있으며, 자세한건 공식 문서를 검색하여 정리 할 것
- 검색은 제목 과 초록을 기반으로 검색을 할 수 있어야 한다.  ( multi_match )
- 검색에서는 조건에 만족하는 논문의 개수를 알 수 있어야 한다.
  - 변리사들에게는 조건에 맞는 논문의 개수가 중요 함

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
