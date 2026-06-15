from app.exceptions import DetailedException, NotFound


class PaperNotFound(NotFound):
    detail = "논문을 찾을 수 없습니다"


class PaperAlreadyExists(DetailedException):
    status_code = 409
    detail = "이미 존재하는 논문 ID입니다"
