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
        assert tokens[1].position == 4  # '*' 연산자 위치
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

    def test_empty_input_returns_no_tokens(self) -> None:
        assert kipris.tokenize("") == []

    def test_whitespace_only_phrase_is_rejected(self) -> None:
        with pytest.raises(InvalidSearchExpression, match="빈 구문"):
            kipris.tokenize('"   "')

    def test_phrase_position_after_offset(self) -> None:
        tokens = kipris.tokenize('자동차*"데이터 신호"')

        assert tokens[2] == kipris.Token(kipris.TokenType.PHRASE, "데이터 신호", 5)


class TestParse:
    def test_single_word(self) -> None:
        assert kipris.parse("자동차") == kipris.Term("자동차")

    def test_phrase(self) -> None:
        assert kipris.parse('"데이터 신호"') == kipris.Phrase("데이터 신호")

    def test_and(self) -> None:
        assert kipris.parse("휴대폰*케이스") == kipris.And((kipris.Term("휴대폰"), kipris.Term("케이스")))

    def test_or(self) -> None:
        assert kipris.parse("단어검색+검색") == kipris.Or((kipris.Term("단어검색"), kipris.Term("검색")))

    def test_not_with_and(self) -> None:
        assert kipris.parse("자동차*!엔진") == kipris.And((kipris.Term("자동차"), kipris.Not(kipris.Term("엔진"))))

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

    def test_empty_parens_are_rejected(self) -> None:
        with pytest.raises(InvalidSearchExpression, match="예상하지 못한"):
            kipris.parse("()")

    def test_lone_operator_is_rejected(self) -> None:
        with pytest.raises(InvalidSearchExpression, match="예상하지 못한"):
            kipris.parse("+")

    def test_all_not_inside_parens_is_rejected(self) -> None:
        with pytest.raises(InvalidSearchExpression, match="포함할 키워드"):
            kipris.parse("자동차*!(!엔진*!모터)")
