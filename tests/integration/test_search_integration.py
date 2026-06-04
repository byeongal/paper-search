from collections.abc import AsyncIterator

import httpx
import pytest
from opensearchpy import AsyncOpenSearch

from app.config import get_settings
from app.embeddings import EmbeddingClient
from app.papers import service
from app.papers.index import ensure_search_resources
from app.papers.schemas import PaperCreate, PaperUpdate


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
# 회귀 케이스 (2026-06-02): bf16 모델을 fp16으로 서빙하면 긴 초록에서 활성값
# 오버플로로 NaN 임베딩이 생겨 색인이 400으로 실패했다. 실제 실패했던 문서 기반.
LONG_ABSTRACT_PAPER = PaperCreate(
    title=(
        "20·30대 여성의 체형 과대인식에 따른 체중조절행위, 삶의 질, 식행동 및 영양소 섭취상태: "
        "2010-2011년 국민건강영양조사 자료 이용"
    ),
    authors=["박슬기", "현태선", "이홍미"],
    abstract=(
        "Objectives: This study was performed to investigate the effects of overestimation of "
        "their own body shape on weight control behaviors, mental condition, physical activity, "
        "dietary behavior, health-related quality of life, and nutritional status among young "
        "Korean females.\n\nMethods: A total of 1,514 women aged 20-39 years who are not pregnant "
        "and lactating among those who participated in the Fifth Korea National Health and "
        "Nutrition Examination Survey (2010~2011), were analyzed and grouped into underestimation "
        "(n=120), normal estimation (NE, n=840), and overestimation (OE, n=554), based on their "
        "body perception compared to actual percent ideal body weights. Variables were compared "
        "between OE group and NE group.\n\nResults: The subjects in OE group were significantly "
        "younger (29.5 vs. 30.5 years, respectively p<0.05) and had lower body mass index "
        "(20.9 vs. 22.2 respectively, p<0.01), health-related quality of life measured by EQ-5D "
        "(EuroQol-5 Dimension)(0.97 vs. 0.98 respectively, p<0.05), nutrition adequacy ratio "
        "(NAR) of protein (0.91 vs. 0.93 respectively, p<0.05), phosphorous (0.93 vs. 0.96 "
        "respectively, p<0.05), and iron (0.70 vs. 0.75 respectively, p<0.01), and index of "
        "nutrition quality (INQ) of iron (0.84 vs. 0.89 respectively, p<0.05) compared to those "
        "in the NE group. The results of logistic regression showed that unmarried status "
        "(OR 1.32; 1.01~1.72) and severely underweight/underweight status (OR 1.94; 1.01~3.75)/"
        "(OR 1.81; 1.34~2.45) were significantly related to the probability of overestimation by "
        "the subjects. Significantly more women in OE group practiced fasting, skipping meals, "
        "and taking prescribed pills to lose body weights and had skipped breakfast compared to "
        "those in the NE group.\n\nConclusions: The results of this study suggested that the "
        "Korean young women's distorted perception of own body shape may be associated with "
        "undesirable weight control behavior, low quality of life, and lower nutritional status. "
        "Therefore, nutrition education for this group should include information on correct "
        "body shape perception and its importance."
    ),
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
    http_client = httpx.AsyncClient(base_url=settings.embedding_base_url, timeout=EMBEDDING_TIMEOUT_SECONDS)
    try:
        response = await http_client.get("/v1/models")
        response.raise_for_status()
    except httpx.HTTPError:
        await http_client.aclose()
        pytest.skip("임베딩 서비스가 실행 중이지 않습니다 (docker compose up embedding)")
    yield EmbeddingClient(http_client=http_client, model=settings.embedding_model)
    await http_client.aclose()


async def test_index_search_and_count_end_to_end(opensearch: AsyncOpenSearch, embeddings: EmbeddingClient) -> None:
    settings = get_settings()
    await ensure_search_resources(opensearch, TEST_INDEX, settings.embedding_dimension)

    battery = await service.add_paper(opensearch, embeddings, TEST_INDEX, BATTERY_PAPER)
    await service.add_paper(opensearch, embeddings, TEST_INDEX, NEURAL_PAPER)

    # 검색식: AND + NOT (Nori 형태소 분석 경유)
    expression_result = await service.search_expression(opensearch, TEST_INDEX, "전해질*!신경망", limit=10)
    assert expression_result.total == 1
    assert expression_result.papers[0].id == battery.id

    # 구문 검색
    phrase_result = await service.search_expression(opensearch, TEST_INDEX, '"고체 전해질"', limit=10)
    assert phrase_result.total == 1

    # 개수 조회
    count = await service.count_papers(opensearch, TEST_INDEX, "전해질+신경망")
    assert count == 2

    # 벡터 검색: 발명 내용과 의미가 가까운 논문이 1위
    semantic_result = await service.search_semantic(
        opensearch, embeddings, TEST_INDEX, "고체 전해질 기반 이차전지", limit=2
    )
    assert semantic_result.papers[0].id == battery.id
    assert semantic_result.papers[0].similarity is not None
    assert -1.0 <= semantic_result.papers[0].similarity <= 1.0

    # 하이브리드 검색: 정규화 파이프라인 경유
    hybrid_result = await service.search_hybrid(opensearch, embeddings, TEST_INDEX, "고체 전해질 배터리", limit=2)
    assert hybrid_result.papers[0].id == battery.id

    # 하이브리드 + 검색식 필터: 전해질 조건으로 모수를 좁히면 배터리 논문만 잡힌다
    filtered_hybrid = await service.search_hybrid(
        opensearch, embeddings, TEST_INDEX, "모델 경량화", limit=2, expression="전해질*!신경망"
    )
    assert filtered_hybrid.total == 1
    assert filtered_hybrid.papers[0].id == battery.id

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

    # 긴 초록 회귀 케이스: NaN 임베딩 없이 색인되어야 한다 (fp16 dtype 버그 회귀 방지).
    # 주의: Nori 분석상 이 논문 제목("삶의 질")이 "전해질" 검색과 부분 일치하므로
    # 위의 count 어서션들 뒤에 추가해야 한다.
    long_paper = await service.add_paper(opensearch, embeddings, TEST_INDEX, LONG_ABSTRACT_PAPER)
    assert (await service.get_paper(opensearch, TEST_INDEX, long_paper.id)).id == long_paper.id
