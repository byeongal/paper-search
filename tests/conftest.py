from collections.abc import AsyncIterator

import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app


@pytest.fixture
async def client() -> AsyncIterator[AsyncClient]:
    """앱을 직접 호출하는 httpx AsyncClient.

    의존성 교체가 필요하면 `app.dependency_overrides` 를 사용한다(monkeypatch 금지).
    """
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac
