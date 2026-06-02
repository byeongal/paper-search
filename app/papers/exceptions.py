from app.exceptions import BadRequest, NotFound


class InvalidSearchExpression(BadRequest):
    detail = "잘못된 검색식입니다"


class PaperNotFound(NotFound):
    detail = "논문을 찾을 수 없습니다"
