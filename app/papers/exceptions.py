from app.exceptions import BadRequest, DetailedException, NotFound


class InvalidSearchExpression(BadRequest):
    detail = "잘못된 검색식입니다"


class PaperNotFound(NotFound):
    detail = "논문을 찾을 수 없습니다"


class PaperAlreadyExists(DetailedException):
    status_code = 409
    detail = "이미 존재하는 논문 ID입니다"
