"""KIPRIS 검색식 토크나이저와 재귀 하강 파서.

지원 문법 (우선순위: 괄호 > NOT > AND(*) > OR(+)):

    expr     := and_expr ( "+" and_expr )*
    and_expr := operand ( "*" operand )*
    operand  := "!" primary | primary
    primary  := "(" expr ")" | '"문구"' | 단어

KIPRIS 공식 규칙에 따라 NOT(!)은 AND(*)와 함께만 사용할 수 있다.
NEAR(^n)와 절단(?) 연산자는 지원하지 않는다.
출처: https://www.kipris.or.kr/khome/board/help/basic.do
"""

from dataclasses import dataclass
from enum import StrEnum

from app.papers.exceptions import InvalidSearchExpression


class TokenType(StrEnum):
    WORD = "word"
    PHRASE = "phrase"
    AND = "and"
    OR = "or"
    NOT = "not"
    LPAREN = "lparen"
    RPAREN = "rparen"


@dataclass(frozen=True)
class Token:
    type: TokenType
    value: str
    position: int
    """1부터 시작하는, 검색식 안에서의 문자 위치 (에러 메시지용)."""


_SYMBOL_TOKENS = {
    "*": TokenType.AND,
    "+": TokenType.OR,
    "!": TokenType.NOT,
    "(": TokenType.LPAREN,
    ")": TokenType.RPAREN,
}
_UNSUPPORTED_OPERATORS = {"^": "NEAR(^)", "?": "절단(?)"}
_WORD_BREAKERS = frozenset('*+!()"^?')


def tokenize(expression: str) -> list[Token]:
    """검색식 문자열을 토큰 목록으로 변환한다. 미지원 연산자는 즉시 거부한다."""
    tokens: list[Token] = []
    i = 0
    while i < len(expression):
        char = expression[i]
        if char.isspace():
            i += 1
        elif char in _SYMBOL_TOKENS:
            tokens.append(Token(_SYMBOL_TOKENS[char], char, i + 1))
            i += 1
        elif char in _UNSUPPORTED_OPERATORS:
            raise InvalidSearchExpression(
                f"{i + 1}번째 문자: {_UNSUPPORTED_OPERATORS[char]} 연산자는 지원하지 않습니다"
            )
        elif char == '"':
            i = _read_phrase(expression, i, tokens)
        else:
            i = _read_word(expression, i, tokens)
    return tokens


def _read_phrase(expression: str, start: int, tokens: list[Token]) -> int:
    end = expression.find('"', start + 1)
    if end == -1:
        raise InvalidSearchExpression(f"{start + 1}번째 문자: 닫는 따옴표가 없습니다")
    # 구문 앞뒤 공백은 검색 의미가 없으므로 제거한다 (분석기가 어차피 공백을 무시함).
    text = expression[start + 1 : end].strip()
    if not text:
        raise InvalidSearchExpression(f"{start + 1}번째 문자: 빈 구문은 검색할 수 없습니다")
    tokens.append(Token(TokenType.PHRASE, text, start + 1))
    return end + 1


def _is_word_char(char: str) -> bool:
    return not char.isspace() and char not in _WORD_BREAKERS


def _read_word(expression: str, start: int, tokens: list[Token]) -> int:
    end = start
    while end < len(expression) and _is_word_char(expression[end]):
        end += 1
    tokens.append(Token(TokenType.WORD, expression[start:end], start + 1))
    return end
