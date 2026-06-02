from typing import Annotated

from fastapi import Depends, Request
from opensearchpy import AsyncOpenSearch

from app.config import Settings, get_settings
from app.embeddings import EmbeddingClient


def get_opensearch(request: Request) -> AsyncOpenSearch:
    return request.app.state.opensearch


def get_embeddings(request: Request) -> EmbeddingClient:
    return request.app.state.embeddings


OpenSearchDep = Annotated[AsyncOpenSearch, Depends(get_opensearch)]
EmbeddingsDep = Annotated[EmbeddingClient, Depends(get_embeddings)]
SettingsDep = Annotated[Settings, Depends(get_settings)]
