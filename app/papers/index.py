"""papers 인덱스(Nori + kNN)와 하이브리드 검색 파이프라인의 정의 및 멱등 생성."""

from typing import Any


HYBRID_PIPELINE_ID = "papers-hybrid"
HYBRID_PIPELINE_BODY: dict[str, Any] = {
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


def build_index_body(dimension: int) -> dict[str, Any]:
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
    """인덱스와 하이브리드 파이프라인이 없으면 생성한다 (멱등 — 기동 시 호출).

    client는 AsyncOpenSearch 또는 동일 시그니처의 테스트 fake.
    """
    if not await client.indices.exists(index=index_name):
        await client.indices.create(index=index_name, body=build_index_body(dimension))
    await client.search_pipeline.put(id=HYBRID_PIPELINE_ID, body=HYBRID_PIPELINE_BODY)
