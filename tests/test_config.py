from app.config import Settings


def test_settings_defaults() -> None:
    settings = Settings(_env_file=None)  # ty: ignore[unknown-argument]

    assert settings.opensearch_url == "http://localhost:9200"
    assert settings.embedding_base_url == "http://localhost:8000"
    assert settings.embedding_model == "voyage-4-nano"
    assert settings.embedding_dimension == 2048
    assert settings.papers_index == "papers"
    assert settings.query_prompt == ""
    assert settings.doc_prompt == ""


def test_settings_read_prompts_from_env(monkeypatch) -> None:
    monkeypatch.setenv("QUERY_PROMPT", "질의: ")
    monkeypatch.setenv("DOC_PROMPT", "문서: ")

    settings = Settings(_env_file=None)  # ty: ignore[unknown-argument]

    assert settings.query_prompt == "질의: "
    assert settings.doc_prompt == "문서: "
