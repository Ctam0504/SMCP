from collections.abc import Mapping, Sequence

from memory_mcp.core.extractor import FactExtractor
from memory_mcp.core.resolver import MemoryResolver
from memory_mcp.core.retriever import MemoryRetriever
from memory_mcp.schemas import MemoryItem, ResolutionAction
from memory_mcp.storage.db import MemoryDatabase
from memory_mcp.storage.embeddings import EmbeddingClient
from memory_mcp.storage.llm import LLMClient


class MemoryService:
    def __init__(
        self,
        database: MemoryDatabase,
        llm: LLMClient,
        embeddings: EmbeddingClient,
    ) -> None:
        self._database = database
        self._extractor = FactExtractor(llm)
        self._resolver = MemoryResolver(llm)
        self._embeddings = embeddings
        self._retriever = MemoryRetriever(database, embeddings)

    def store(self, text: str) -> list[MemoryItem]:
        facts = self._extractor.extract(text).facts
        stored: list[MemoryItem] = []
        for fact in facts:
            embedding = self._embeddings.embed(fact)
            with self._database.transaction() as connection:
                self._database.lock_memory_writes(connection)
                candidates = self._database.search(
                    fact,
                    embedding,
                    5,
                    connection=connection,
                )
                decision = self._resolver.resolve(fact, candidates)
                memory_embedding = embedding
                if (
                    decision.action in (ResolutionAction.ADD, ResolutionAction.UPDATE)
                    and decision.content != fact
                ):
                    assert decision.content is not None
                    memory_embedding = self._embeddings.embed(decision.content)
                item = self._database.apply_decision(
                    connection,
                    decision,
                    memory_embedding,
                    input_fact=fact,
                )
                if item is not None:
                    stored.append(item)
        return stored

    def search(self, query: str, limit: int = 10) -> Sequence[Mapping[str, object]]:
        return self._retriever.search(query, limit)

    def events(self, limit: int = 50) -> list[dict[str, object]]:
        if not 1 <= limit <= 200:
            raise ValueError("limit must be between 1 and 200")
        return self._database.list_events(limit)
