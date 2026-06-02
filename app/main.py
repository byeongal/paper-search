from fastapi import FastAPI

from app.config import get_settings
from app.exceptions import register_exception_handlers
from app.health import router as health_router
from app.papers import router as papers_router


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title=settings.app_name, version=settings.version)

    register_exception_handlers(app)
    app.include_router(health_router.router)
    app.include_router(papers_router.router)

    return app


app = create_app()
