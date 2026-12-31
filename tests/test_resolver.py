from contextlib import contextmanager
from typing import Any, Generator
from uuid import uuid4

import pytest

from memory_mcp.core.resolver import MemoryResolver
from memory_mcp.schemas import ExtractedFacts, MemoryItem, ResolutionAction, ResolutionDecision
from memory_mcp.service import MemoryService


class FakeLLM:
    def __init__(self, result: ResolutionDecision) -> None:
        self.result = result

    def complete_json(
        self, _prompt: str, _schema: type[ResolutionDecision]
    ) -> ResolutionDecision:
        _ = (_prompt, _schema)
        return self.result


def test_update_must_target_one_of_the_candidate_memories() -> None:
    candidate_id = uuid4()
    decision = ResolutionDecision(
        action=ResolutionAction.UPDATE,
        memory_id=candidate_id,
        content="Lives in Berlin",
        reason="The location changed",
    )
    resolver = MemoryResolver(FakeLLM(decision))  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="outside the supplied candidates"):
        resolver.resolve("I moved to Berlin", [{"id": str(uuid4()), "content": "Lives in Paris"}])


def test_add_missing_content_defaults_to_the_original_fact() -> None:
    resolver = MemoryResolver(
        FakeLLM(
            ResolutionDecision(
                action=ResolutionAction.ADD,
                reason="The fact is new",
            )
        )
    )  # type: ignore[arg-type]

    decision = resolver.resolve("I live in Toronto", [])

    assert decision.content == "I live in Toronto"


def test_noop_can_be_unlinked() -> None:
    decision = ResolutionDecision(action=ResolutionAction.NOOP, reason="Not useful")

    assert decision.memory_id is None


class StoreLLM:
    def complete_json(self, _prompt: str, schema: type[Any]) -> Any:
        _ = _prompt
        if schema is ExtractedFacts:
            return ExtractedFacts(facts=["I work at Northstar"])
        return ResolutionDecision(
            action=ResolutionAction.ADD,
            content="Works at Northstar.",
            reason="New fact",
        )


class StoreEmbeddings:
    def __init__(self) -> None:
        self.texts: list[str] = []

    def embed(self, text: str) -> list[float]:
        self.texts.append(text)
        return [float(len(self.texts))]


class StoreDatabase:
    def __init__(self) -> None:
        self.applied: tuple[ResolutionDecision, list[float], str] | None = None

    @contextmanager
    def transaction(self) -> Generator[object, None, None]:
        yield object()

    def lock_memory_writes(self, _connection: object) -> None:
        _ = _connection

    def search(
        self, _query: str, _embedding: list[float], _limit: int, *, connection: object
    ) -> list[dict[str, object]]:
        _ = (_query, _embedding, _limit, connection)
        return []

    def apply_decision(
        self,
        _connection: object,
        decision: ResolutionDecision,
        embedding: list[float],
        *,
        input_fact: str,
    ) -> MemoryItem:
        _ = _connection
        self.applied = (decision, embedding, input_fact)
        return MemoryItem(id=uuid4(), content=decision.content or "")


def test_service_embeds_persisted_content_and_audits_the_input_fact() -> None:
    database = StoreDatabase()
    embeddings = StoreEmbeddings()
    service = MemoryService(
        database,  # type: ignore[arg-type]
        StoreLLM(),  # type: ignore[arg-type]
        embeddings,  # type: ignore[arg-type]
    )

    service.store("I work at Northstar")

    assert embeddings.texts == ["I work at Northstar", "Works at Northstar."]
    assert database.applied is not None
    _, persisted_embedding, input_fact = database.applied
    assert persisted_embedding == [2.0]
    assert input_fact == "I work at Northstar"
