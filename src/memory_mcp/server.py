import logging
from collections.abc import Mapping, Sequence
from datetime import date, datetime
from decimal import Decimal
from enum import Enum
from typing import Any
from uuid import UUID

from mcp.server.fastmcp import FastMCP

from memory_mcp.config import Settings
from memory_mcp.observability.logging import configure_logging
from memory_mcp.service import MemoryService
from memory_mcp.storage.db import MemoryDatabase
from memory_mcp.storage.embeddings import EmbeddingClient
from memory_mcp.storage.llm import LLMClient

logger = logging.getLogger(__name__)
mcp = FastMCP("memory-mcp-server")
_service: MemoryService | None = None
_database: MemoryDatabase | None = None


def _json_safe(value: object) -> object:
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, (UUID, Enum)):
        return str(value.value if isinstance(value, Enum) else value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_json_safe(item) for item in value]
    raise TypeError(f"Unsupported MCP result type: {type(value).__name__}")


def configure_service(service: MemoryService) -> None:
    global _service
    _service = service


def _get_service() -> MemoryService:
    global _service, _database
    if _service is None:
        settings = Settings()
        _database = MemoryDatabase(settings)
        _database.open()
        _database.initialize()
        _service = MemoryService(
            _database,
            LLMClient(settings),
            EmbeddingClient(settings),
        )
        logger.info("Memory service initialized")
    return _service


@mcp.tool()
def store_memory(text: str) -> dict[str, Any]:
    """Extract facts from text, resolve conflicts, and persist the resulting memories."""
    items = _get_service().store(text)
    return {"stored": [item.model_dump(mode="json") for item in items]}


@mcp.tool()
def search_memories(query: str, limit: int = 10) -> dict[str, Any]:
    """Search active memories using dense and PostgreSQL full-text ranking."""
    matches = _get_service().search(query, limit)
    return {"memories": [_json_safe(match) for match in matches]}


@mcp.tool()
def list_memory_events(limit: int = 50) -> dict[str, Any]:
    """List recent memory change events for auditing."""
    return {"events": _json_safe(_get_service().events(limit))}


def main() -> None:
    configure_logging()
    try:
        _get_service()
        mcp.run(transport="stdio")
    finally:
        if _database is not None:
            _database.close()


if __name__ == "__main__":
    main()
