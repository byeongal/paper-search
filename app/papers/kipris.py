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


@dataclass(frozen=True)
class Term:
    text: str


@dataclass(frozen=True)
class Phrase:
    text: str


@dataclass(frozen=True)
class Not:
    operand: "Node"


@dataclass(frozen=True)
class And:
    operands: tuple["Node", ...]


@dataclass(frozen=True)
class Or:
    operands: tuple["Node", ...]


Node = Term | Phrase | Not | And | Or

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


def parse(expression: str) -> Node:
    """KIPRIS 검색식을 AST로 파싱한다. 잘못된 검색식이면 InvalidSearchExpression을 던진다."""
    tokens = tokenize(expression)
    if not tokens:
        raise InvalidSearchExpression("검색식이 비어 있습니다")
    return _Parser(tokens, end_position=len(expression) + 1).parse()


class _Parser:
    """토큰 목록을 소비하는 재귀 하강 파서."""

    def __init__(self, tokens: list[Token], end_position: int) -> None:
        self._tokens = tokens
        self._index = 0
        self._end_position = end_position

    def parse(self) -> Node:
        node = self._parse_or()
        leftover = self._current()
        if leftover is not None:
            raise InvalidSearchExpression(f"{leftover.position}번째 문자: 예상하지 못한 '{leftover.value}' 입니다")
        return node

    def _parse_or(self) -> Node:
        operands = [self._parse_and()]
        while self._match(TokenType.OR):
            operands.append(self._parse_and())
        if len(operands) == 1:
            return operands[0]
        return Or(tuple(operands))

    def _parse_and(self) -> Node:
        start_position = self._next_position()
        operands = [self._parse_operand()]
        while self._match(TokenType.AND):
            operands.append(self._parse_operand())
        if len(operands) == 1:
            if isinstance(operands[0], Not):
                raise InvalidSearchExpression(f"{start_position}번째 문자: NOT(!)은 AND(*)와 함께만 사용할 수 있습니다")
            return operands[0]
        if all(isinstance(operand, Not) for operand in operands):
            raise InvalidSearchExpression(
                f"{start_position}번째 문자: NOT(!)만으로는 검색할 수 없습니다. 포함할 키워드가 필요합니다"
            )
        return And(tuple(operands))

    def _parse_operand(self) -> Node:
        if self._match(TokenType.NOT):
            return Not(self._parse_primary())
        return self._parse_primary()

    def _parse_primary(self) -> Node:
        token = self._current()
        if token is None:
            raise InvalidSearchExpression(f"{self._end_position}번째 문자: 키워드가 와야 합니다")
        if token.type is TokenType.WORD:
            self._advance()
            return Term(token.value)
        if token.type is TokenType.PHRASE:
            self._advance()
            return Phrase(token.value)
        if token.type is TokenType.LPAREN:
            self._advance()
            node = self._parse_or()
            if not self._match(TokenType.RPAREN):
                raise InvalidSearchExpression(f"{token.position}번째 문자: 닫는 괄호가 없습니다")
            return node
        raise InvalidSearchExpression(f"{token.position}번째 문자: 예상하지 못한 '{token.value}' 입니다")

    def _current(self) -> Token | None:
        if self._index >= len(self._tokens):
            return None
        return self._tokens[self._index]

    def _advance(self) -> None:
        self._index += 1

    def _match(self, token_type: TokenType) -> bool:
        token = self._current()
        if token is not None and token.type is token_type:
            self._advance()
            return True
        return False

    def _next_position(self) -> int:
        token = self._current()
        return self._end_position if token is None else token.position
