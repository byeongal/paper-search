from httpx import AsyncClient

from app.config import get_settings


async def test_health_returns_ok(client: AsyncClient) -> None:
    settings = get_settings()

    response = await client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body == {
        "status": "ok",
        "app_name": settings.app_name,
        "version": settings.version,
    }
