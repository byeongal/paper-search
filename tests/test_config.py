from app.config import Settings


def test_settings_defaults() -> None:
    settings = Settings(_env_file=None)  # ty: ignore[unknown-argument]

    assert settings.opensearch_url == "http://localhost:9200"
    assert settings.embedding_base_url == "http://localhost:8000"
    assert settings.embedding_model == "voyage-4-nano"
    assert settings.embedding_dimension == 2048
    assert settings.papers_index == "papers"
