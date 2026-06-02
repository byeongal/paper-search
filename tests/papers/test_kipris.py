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
