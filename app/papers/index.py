"""papers 인덱스(Nori + 필드별 kNN)의 정의 및 멱등 생성.

하이브리드 점수 융합 가중치는 요청마다 달라질 수 있어 정적 파이프라인 대신 검색 시점
인라인 search pipeline으로 적용한다 (service.search 참고).
"""

from typing import Any


# voyage-4-nano 임베딩은 L2 정규화되어 내적 = 코사인 → space_type=innerproduct.
_KNN_METHOD: dict[str, Any] = {"name": "hnsw", "engine": "faiss", "space_type": "innerproduct"}


def build_index_body(dimension: int) -> dict[str, Any]:
    """Nori 분석기와 제목/초록 kNN 벡터 필드를 포함한 papers 인덱스 정의를 반환한다.

    - 분석기 구성은 FEAT.md에 제시된 설정을 그대로 따른다.
    - nori_tokenizer의 decompound_mode는 기본값(discard)을 유지한다. mixed는 복합어
      재현율을 높이지만 토큰 위치가 중복되어 구문 검색의 정확성을 해친다.
    - 임베딩은 필드별 가중치/필드 선택을 위해 제목·초록을 분리 색인한다.
    """
    knn_field = {"type": "knn_vector", "dimension": dimension, "method": _KNN_METHOD}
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
                "url": {"type": "keyword", "index": False},  # 저장만, 검색 인덱싱 안 함
                "title_embedding": knn_field,
                "abstract_embedding": knn_field,
            }
        },
    }


async def ensure_search_resources(client: Any, index_name: str, dimension: int) -> None:
    """papers 인덱스가 없으면 생성한다 (멱등 — 기동 시 호출).

    client는 AsyncOpenSearch 또는 동일 시그니처의 테스트 fake.
    """
    if not await client.indices.exists(index=index_name):
        await client.indices.create(index=index_name, body=build_index_body(dimension))
