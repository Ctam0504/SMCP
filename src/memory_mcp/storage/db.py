import json
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from math import isfinite
from pathlib import Path
from typing import Any
from uuid import UUID

from psycopg import Connection
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from memory_mcp.config import Settings
from memory_mcp.schemas import MemoryItem, ResolutionAction, ResolutionDecision

_WRITE_LOCK_ID = 743921057


class MemoryDatabase:
    def __init__(self, settings: Settings) -> None:
        self._pool = ConnectionPool(
            conninfo=settings.db_url,
            min_size=1,
            max_size=10,
            open=False,
            kwargs={"row_factory": dict_row},
        )

    def open(self) -> None:
        self._pool.open(wait=True)

    def close(self) -> None:
        self._pool.close()

    def initialize(self) -> None:
        schema = Path(__file__).with_name("schema.sql").read_text(encoding="utf-8")
        with self._pool.connection() as connection:
            with connection.transaction():
                connection.execute(schema, prepare=False)

    @contextmanager
    def transaction(self) -> Generator[Connection[dict[str, Any]], None, None]:
        with self._pool.connection() as connection:
            with connection.transaction():
                yield connection

    @staticmethod
    def lock_memory_writes(connection: Connection[dict[str, Any]]) -> None:
        connection.execute("SELECT pg_advisory_xact_lock(%s)", (_WRITE_LOCK_ID,))

    def search(
        self,
        query: str,
        embedding: Sequence[float],
        limit: int,
        *,
        connection: Connection[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        statement = """
            WITH dense AS (
                SELECT id, row_number() OVER (ORDER BY embedding <=> %s::vector) AS rank
                FROM memories
                WHERE is_active
                ORDER BY embedding <=> %s::vector
                LIMIT %s
            ),
            lexical AS (
                SELECT id, row_number() OVER (
                    ORDER BY ts_rank_cd(to_tsvector('english', content),
                                        plainto_tsquery('english', %s)) DESC
                ) AS rank
                FROM memories
                WHERE is_active
                  AND to_tsvector('english', content) @@ plainto_tsquery('english', %s)
                ORDER BY ts_rank_cd(to_tsvector('english', content),
                                    plainto_tsquery('english', %s)) DESC
                LIMIT %s
            ),
            fused AS (
                SELECT id, SUM(score) AS score
                FROM (
                    SELECT id, 1.0 / (60 + rank) AS score FROM dense
                    UNION ALL
                    SELECT id, 1.0 / (60 + rank) AS score FROM lexical
                ) ranked
                GROUP BY id
            )
            SELECT m.id, m.content, m.is_active, m.supersedes_id, m.created_at,
                   fused.score
            FROM fused
            JOIN memories AS m USING (id)
            ORDER BY fused.score DESC
            LIMIT %s
        """
        params = (
            self._vector_literal(embedding),
            self._vector_literal(embedding),
            limit,
            query,
            query,
            query,
            limit,
            limit,
        )
        if connection is not None:
            return list(connection.execute(statement, params).fetchall())
        with self._pool.connection() as active_connection:
            return list(active_connection.execute(statement, params).fetchall())

    def apply_decision(
        self,
        connection: Connection[dict[str, Any]],
        decision: ResolutionDecision,
        embedding: Sequence[float],
        *,
        input_fact: str,
    ) -> MemoryItem | None:
        target_id = decision.memory_id
        event_details: dict[str, object] = {
            "input_fact": input_fact,
            "reason": decision.reason,
        }

        if decision.action == ResolutionAction.ADD:
            assert decision.content is not None
            inserted = connection.execute(
                """
                INSERT INTO memories (content, embedding)
                VALUES (%s, %s::vector)
                RETURNING id, content, is_active, supersedes_id
                """,
                (decision.content, self._vector_literal(embedding)),
            ).fetchone()
            if inserted is None:
                raise RuntimeError("Memory insert returned no row")
            event_details["content"] = decision.content
            self._insert_event(connection, inserted["id"], decision.action, event_details)
            return MemoryItem.model_validate(inserted)

        if decision.action == ResolutionAction.UPDATE:
            assert target_id is not None
            assert decision.content is not None
            old = connection.execute(
                """
                UPDATE memories
                SET is_active = FALSE, updated_at = now()
                WHERE id = %s AND is_active
                RETURNING content
                """,
                (target_id,),
            ).fetchone()
            if old is None:
                raise RuntimeError(f"Memory {target_id} is missing or no longer active")
            inserted = connection.execute(
                """
                INSERT INTO memories (content, embedding, supersedes_id)
                VALUES (%s, %s::vector, %s)
                RETURNING id, content, is_active, supersedes_id
                """,
                (decision.content, self._vector_literal(embedding), target_id),
            ).fetchone()
            if inserted is None:
                raise RuntimeError("Updated memory insert returned no row")
            event_details.update({"old_content": old["content"], "content": decision.content})
            self._insert_event(connection, inserted["id"], decision.action, event_details)
            return MemoryItem.model_validate(inserted)

        if decision.action == ResolutionAction.DELETE:
            assert target_id is not None
            deleted = connection.execute(
                """
                UPDATE memories
                SET is_active = FALSE, updated_at = now()
                WHERE id = %s AND is_active
                RETURNING content
                """,
                (target_id,),
            ).fetchone()
            if deleted is None:
                raise RuntimeError(f"Memory {target_id} is missing or no longer active")
            event_details["old_content"] = deleted["content"]
            self._insert_event(connection, target_id, decision.action, event_details)
            return None

        self._insert_event(connection, target_id, decision.action, event_details)
        return None

    def list_events(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._pool.connection() as connection:
            rows = connection.execute(
                """
                SELECT id, memory_id, event_type, details, created_at
                FROM memory_events
                ORDER BY created_at DESC, id DESC
                LIMIT %s
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    @staticmethod
    def _insert_event(
        connection: Connection[dict[str, Any]],
        memory_id: UUID | None,
        action: ResolutionAction,
        details: Mapping[str, object],
    ) -> None:
        connection.execute(
            """
            INSERT INTO memory_events (memory_id, event_type, details)
            VALUES (%s, %s, %s)
            """,
            (memory_id, action.value, Jsonb(dict(details), dumps=json.dumps)),
        )

    @staticmethod
    def _vector_literal(embedding: Sequence[float]) -> str:
        if not embedding or not all(isfinite(value) for value in embedding):
            raise ValueError("Embedding must contain finite numeric values")
        return f"[{','.join(repr(float(value)) for value in embedding)}]"
