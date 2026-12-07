import json
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .models import Chunk

SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, path TEXT NOT NULL,
    content_hash TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY, document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL, text TEXT NOT NULL, embedding TEXT NOT NULL,
    section TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS nodes (
    id TEXT PRIMARY KEY, kind TEXT NOT NULL, name TEXT NOT NULL,
    normalized_name TEXT NOT NULL, properties TEXT NOT NULL,
    source_chunk_id TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS edges (
    id TEXT PRIMARY KEY, source_id TEXT NOT NULL, target_id TEXT NOT NULL,
    kind TEXT NOT NULL, properties TEXT NOT NULL, source_chunk_id TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS traces (
    id TEXT PRIMARY KEY, question TEXT NOT NULL, status TEXT NOT NULL,
    started_at TEXT NOT NULL, duration_ms REAL NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS trace_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT, trace_id TEXT NOT NULL,
    name TEXT NOT NULL, payload TEXT NOT NULL, duration_ms REAL NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id);
CREATE INDEX IF NOT EXISTS idx_nodes_name ON nodes(normalized_name);
CREATE INDEX IF NOT EXISTS idx_edges_source ON edges(source_id);
CREATE INDEX IF NOT EXISTS idx_edges_target ON edges(target_id);
"""


class Store:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        with self.connect() as connection:
            connection.executescript(SCHEMA)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            yield connection
            connection.commit()
        finally:
            connection.close()

    def clear_knowledge_base(self) -> None:
        with self.connect() as connection:
            for table in ("edges", "nodes", "chunks", "documents"):
                connection.execute(f"DELETE FROM {table}")

    def add_document(self, document_id: str, name: str, path: str, content_hash: str) -> None:
        with self.connect() as connection:
            connection.execute(
                "INSERT INTO documents VALUES (?, ?, ?, ?, ?)",
                (document_id, name, path, content_hash, datetime.now(UTC).isoformat()),
            )

    def add_chunks(self, chunks: list[Chunk]) -> None:
        with self.connect() as connection:
            connection.executemany(
                "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (
                        chunk.id,
                        chunk.document_id,
                        chunk.ordinal,
                        chunk.text,
                        json.dumps(chunk.embedding),
                        chunk.section,
                    )
                    for chunk in chunks
                ],
            )

    def list_chunks(self) -> list[Chunk]:
        with self.connect() as connection:
            rows = connection.execute(
                """SELECT c.*, d.name AS document_name FROM chunks c
                   JOIN documents d ON d.id = c.document_id ORDER BY d.name, c.ordinal"""
            ).fetchall()
        return [self._chunk(row) for row in rows]

    def get_chunks(self, ids: list[str]) -> list[Chunk]:
        if not ids:
            return []
        placeholders = ",".join("?" for _ in ids)
        with self.connect() as connection:
            rows = connection.execute(
                f"""SELECT c.*, d.name AS document_name FROM chunks c
                    JOIN documents d ON d.id = c.document_id WHERE c.id IN ({placeholders})""",
                ids,
            ).fetchall()
        by_id = {row["id"]: self._chunk(row) for row in rows}
        return [by_id[item] for item in ids if item in by_id]

    def list_documents(self) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute(
                """SELECT d.id, d.name, d.path, d.content_hash, d.created_at,
                   COUNT(c.id) AS chunks FROM documents d
                   LEFT JOIN chunks c ON c.document_id = d.id
                   GROUP BY d.id ORDER BY d.name"""
            ).fetchall()
        return [dict(row) for row in rows]

    def add_node(
        self,
        node_id: str,
        kind: str,
        name: str,
        normalized_name: str,
        properties: dict[str, Any],
        source_chunk_id: str,
    ) -> None:
        with self.connect() as connection:
            connection.execute(
                "INSERT OR REPLACE INTO nodes VALUES (?, ?, ?, ?, ?, ?)",
                (
                    node_id,
                    kind,
                    name,
                    normalized_name,
                    json.dumps(properties, ensure_ascii=False),
                    source_chunk_id,
                ),
            )

    def add_edge(
        self,
        edge_id: str,
        source_id: str,
        target_id: str,
        kind: str,
        properties: dict[str, Any],
        source_chunk_id: str,
    ) -> None:
        with self.connect() as connection:
            connection.execute(
                "INSERT OR REPLACE INTO edges VALUES (?, ?, ?, ?, ?, ?)",
                (
                    edge_id,
                    source_id,
                    target_id,
                    kind,
                    json.dumps(properties, ensure_ascii=False),
                    source_chunk_id,
                ),
            )

    def graph_overview(self) -> dict[str, Any]:
        with self.connect() as connection:
            nodes = connection.execute(
                "SELECT id, kind, name, properties, source_chunk_id FROM nodes LIMIT 200"
            ).fetchall()
            edges = connection.execute(
                "SELECT id, source_id, target_id, kind, source_chunk_id FROM edges LIMIT 500"
            ).fetchall()
        return {
            "nodes": [{**dict(row), "properties": json.loads(row["properties"])} for row in nodes],
            "edges": [dict(row) for row in edges],
        }

    def create_trace(self, question: str) -> str:
        trace_id = uuid.uuid4().hex
        with self.connect() as connection:
            connection.execute(
                "INSERT INTO traces (id, question, status, started_at) VALUES (?, ?, ?, ?)",
                (trace_id, question, "running", datetime.now(UTC).isoformat()),
            )
        return trace_id

    def add_trace_event(
        self, trace_id: str, name: str, payload: dict[str, Any], duration_ms: float
    ) -> None:
        with self.connect() as connection:
            connection.execute(
                """INSERT INTO trace_events (trace_id, name, payload, duration_ms, created_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (
                    trace_id,
                    name,
                    json.dumps(payload, ensure_ascii=False),
                    duration_ms,
                    datetime.now(UTC).isoformat(),
                ),
            )

    def finish_trace(self, trace_id: str, status: str, duration_ms: float) -> None:
        with self.connect() as connection:
            connection.execute(
                "UPDATE traces SET status = ?, duration_ms = ? WHERE id = ?",
                (status, duration_ms, trace_id),
            )

    def list_traces(self, limit: int = 20) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM traces ORDER BY started_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(row) for row in rows]

    def get_trace(self, trace_id: str) -> dict[str, Any] | None:
        with self.connect() as connection:
            trace = connection.execute("SELECT * FROM traces WHERE id = ?", (trace_id,)).fetchone()
            if not trace:
                return None
            events = connection.execute(
                """SELECT name, payload, duration_ms, created_at FROM trace_events
                   WHERE trace_id = ? ORDER BY id""",
                (trace_id,),
            ).fetchall()
        return {
            **dict(trace),
            "events": [{**dict(row), "payload": json.loads(row["payload"])} for row in events],
        }

    @staticmethod
    def _chunk(row: sqlite3.Row) -> Chunk:
        return Chunk(
            id=row["id"],
            document_id=row["document_id"],
            document_name=row["document_name"],
            ordinal=row["ordinal"],
            text=row["text"],
            embedding=json.loads(row["embedding"]),
            section=row["section"],
        )
