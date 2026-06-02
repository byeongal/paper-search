"""KIPRIS 검색식 AST를 OpenSearch 쿼리 dict로 변환한다 (순수 함수)."""

from typing import Any

from app.papers import kipris


SEARCH_FIELDS: tuple[str, ...] = ("title", "abstract")
"""FEAT.md 요구사항: 검색은 제목과 초록을 기반으로 한다 (multi_match)."""


def build_query(node: kipris.Node) -> dict[str, Any]:
    """AST 노드를 OpenSearch 쿼리 DSL dict로 변환한다."""
    match node:
        case kipris.Term(text):
            return {"multi_match": {"query": text, "fields": list(SEARCH_FIELDS)}}
        case kipris.Phrase(text):
            return {"multi_match": {"query": text, "fields": list(SEARCH_FIELDS), "type": "phrase"}}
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


def _build_and(operands: tuple[kipris.Node, ...]) -> dict[str, Any]:
    must = [build_query(operand) for operand in operands if not isinstance(operand, kipris.Not)]
    must_not = [build_query(operand.operand) for operand in operands if isinstance(operand, kipris.Not)]
    bool_query: dict[str, Any] = {"must": must}
    if must_not:
        bool_query = {**bool_query, "must_not": must_not}
    return {"bool": bool_query}
