import anyio
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any
from uuid import uuid4

from mcp.shared.memory import create_connected_server_and_client_session

from memory_mcp.server import configure_service, mcp


class FakeItem:
    def __init__(self, content: str) -> None:
        self.content = content

    def model_dump(self, mode: str) -> dict[str, str]:
        _ = mode
        return {"content": self.content}


class FakeService:
    def store(self, text: str) -> list[FakeItem]:
        return [FakeItem(text)]

    def search(self, query: str, limit: int) -> list[dict[str, Any]]:
        return [
            {
                "id": uuid4(),
                "content": query,
                "score": Decimal("0.5"),
                "created_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
                "limit": limit,
            }
        ]

    def events(self, limit: int) -> list[dict[str, Any]]:
        return [
            {
                "event_type": "ADD",
                "memory_id": uuid4(),
                "created_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
                "limit": limit,
            }
        ]


def test_registered_mcp_tools_dispatch_to_memory_service() -> None:
    configure_service(FakeService())  # type: ignore[arg-type]

    async def invoke_tools() -> None:
        async with create_connected_server_and_client_session(mcp) as session:
            await session.initialize()
            stored = await session.call_tool("store_memory", {"text": "I prefer tea"})
            searched = await session.call_tool("search_memories", {"query": "tea", "limit": 3})
            events = await session.call_tool("list_memory_events", {"limit": 2})

        assert stored.structuredContent == {"stored": [{"content": "I prefer tea"}]}
        assert searched.structuredContent is not None
        search_match = searched.structuredContent["memories"][0]
        assert search_match["content"] == "tea"
        assert search_match["score"] == 0.5
        assert search_match["created_at"] == "2026-01-01T00:00:00+00:00"
        assert events.structuredContent is not None
        event = events.structuredContent["events"][0]
        assert event["event_type"] == "ADD"
        assert event["created_at"] == "2026-01-01T00:00:00+00:00"

    anyio.run(invoke_tools)
