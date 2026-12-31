from collections.abc import Mapping, Sequence

from memory_mcp.storage.db import MemoryDatabase
from memory_mcp.storage.embeddings import EmbeddingClient


class MemoryRetriever:
    def __init__(self, database: MemoryDatabase, embeddings: EmbeddingClient) -> None:
        self._database = database
        self._embeddings = embeddings

    def search(self, query: str, limit: int = 10) -> Sequence[Mapping[str, object]]:
        if not 1 <= limit <= 50:
            raise ValueError("limit must be between 1 and 50")
        vector = self._embeddings.embed(query)
        return self._database.search(query, vector, limit)
