from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """애플리케이션 전역 설정.

    환경 변수 또는 `.env` 파일에서 값을 읽는다. 새로운 설정 값은 여기에 추가한다.
    """

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "paper-search"
    env: str = "local"
    version: str = "0.1.0"

    opensearch_url: str = "http://localhost:9200"
    embedding_base_url: str = "http://localhost:8000"
    embedding_model: str = "voyage-4-nano"
    embedding_dimension: int = 2048
    papers_index: str = "papers"


@lru_cache
def get_settings() -> Settings:
    """캐시된 설정 인스턴스를 반환한다 (의존성 주입에 사용)."""
    return Settings()
