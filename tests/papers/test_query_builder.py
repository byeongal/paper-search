from app.papers import kipris
from app.papers.query_builder import SEARCH_FIELDS, build_query


def test_term_becomes_multi_match() -> None:
    query = build_query(kipris.Term("배터리"))

    assert query == {"multi_match": {"query": "배터리", "fields": list(SEARCH_FIELDS)}}


def test_phrase_becomes_phrase_multi_match() -> None:
    query = build_query(kipris.Phrase("데이터 신호"))

    assert query == {"multi_match": {"query": "데이터 신호", "fields": list(SEARCH_FIELDS), "type": "phrase"}}


def test_and_becomes_bool_must() -> None:
    query = build_query(kipris.parse("휴대폰*케이스"))

    assert query == {
        "bool": {
            "must": [
                {"multi_match": {"query": "휴대폰", "fields": list(SEARCH_FIELDS)}},
                {"multi_match": {"query": "케이스", "fields": list(SEARCH_FIELDS)}},
            ]
        }
    }


def test_or_becomes_bool_should() -> None:
    query = build_query(kipris.parse("단어검색+검색"))

    assert query == {
        "bool": {
            "should": [
                {"multi_match": {"query": "단어검색", "fields": list(SEARCH_FIELDS)}},
                {"multi_match": {"query": "검색", "fields": list(SEARCH_FIELDS)}},
            ],
            "minimum_should_match": 1,
        }
    }


def test_not_becomes_bool_must_not() -> None:
    query = build_query(kipris.parse("자동차*!엔진"))

    assert query == {
        "bool": {
            "must": [{"multi_match": {"query": "자동차", "fields": list(SEARCH_FIELDS)}}],
            "must_not": [{"multi_match": {"query": "엔진", "fields": list(SEARCH_FIELDS)}}],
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
                            {"multi_match": {"query": "자동차", "fields": list(SEARCH_FIELDS)}},
                            {"multi_match": {"query": "차량", "fields": list(SEARCH_FIELDS)}},
                        ],
                        "minimum_should_match": 1,
                    }
                },
                {"multi_match": {"query": "전기 모터", "fields": list(SEARCH_FIELDS), "type": "phrase"}},
            ]
        }
    }


def test_returned_query_fields_are_independent_copies() -> None:
    first = build_query(kipris.Term("배터리"))
    first["multi_match"]["fields"].append("oops")

    second = build_query(kipris.Term("배터리"))

    assert second["multi_match"]["fields"] == list(SEARCH_FIELDS)
    assert SEARCH_FIELDS == ("title", "abstract")
