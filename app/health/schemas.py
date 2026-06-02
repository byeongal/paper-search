from app.models import CustomModel


class HealthResponse(CustomModel):
    """헬스 체크(liveness) 응답."""

    status: str
    app_name: str
    version: str
