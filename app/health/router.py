from typing import Annotated

from fastapi import APIRouter, Depends

from app.config import Settings, get_settings
from app.health.schemas import HealthResponse


router = APIRouter(tags=["health"])


@router.get("/health")
async def health(settings: Annotated[Settings, Depends(get_settings)]) -> HealthResponse:
    """프로세스가 살아있는지 확인하는 liveness 엔드포인트."""
    return HealthResponse(status="ok", app_name=settings.app_name, version=settings.version)
