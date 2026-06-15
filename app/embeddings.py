"""vLLM(OpenAI 호환) /v1/embeddings 엔드포인트 클라이언트.

일부 모델(예: voyage-4-nano)은 용도별 프롬프트를 prefix로 요구한다. 프롬프트는
환경 변수(QUERY_PROMPT / DOC_PROMPT)로 주입하며, 기본은 빈 문자열이다.
"""

import logging

import httpx

from app.exceptions import DetailedException


logger = logging.getLogger(__name__)


class EmbeddingUnavailable(DetailedException):
    status_code = 503
    detail = "임베딩 서비스를 일시적으로 사용할 수 없습니다"


class EmbeddingClient:
    """문서/쿼리 텍스트를 임베딩 벡터로 변환한다.

    query_prompt / doc_prompt를 각각 쿼리/문서 입력의 prefix로 사용한다.
    """

    def __init__(
        self,
        http_client: httpx.AsyncClient,
        model: str,
        query_prompt: str = "",
        doc_prompt: str = "",
    ) -> None:
        self._http_client = http_client
        self._model = model
        self._query_prompt = query_prompt
        self._doc_prompt = doc_prompt

    async def embed_document(self, text: str) -> list[float]:
        """논문 색인용 임베딩을 생성한다 ('{DOC_PROMPT}{text}')."""
        return await self._embed(self._doc_prompt + text)

    async def embed_query(self, text: str) -> list[float]:
        """검색 쿼리용 임베딩을 생성한다 ('{QUERY_PROMPT}{text}')."""
        return await self._embed(self._query_prompt + text)

    async def _embed(self, text: str) -> list[float]:
        try:
            response = await self._http_client.post("/v1/embeddings", json={"model": self._model, "input": [text]})
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            # 거부 사유(예: NaN 임베딩)는 응답 본문에만 있으므로 함께 남긴다.
            logger.error("임베딩 서비스 호출 실패: %s — 응답: %s", exc, exc.response.text[:500])
            raise EmbeddingUnavailable() from exc
        except httpx.HTTPError as exc:
            logger.error("임베딩 서비스 호출 실패: %s", exc)
            raise EmbeddingUnavailable() from exc
        try:
            return response.json()["data"][0]["embedding"]
        except (KeyError, IndexError, ValueError) as exc:
            logger.error("임베딩 응답 파싱 실패: %s", exc)
            raise EmbeddingUnavailable() from exc
