"""SQLite-backed memory manager for MemRL."""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional


@dataclass
class MemoryEntry:
    """A single memory entry."""

    memory_id: int
    text: str
    topic: str
    timestamp: float
    importance: float
    usage_count: int = 0
    embedding: Optional[list[float]] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "memory_id": self.memory_id,
            "text": self.text,
            "topic": self.topic,
            "timestamp": self.timestamp,
            "importance": self.importance,
            "usage_count": self.usage_count,
            "metadata": self.metadata,
        }


class MemoryStore:
    """SQLite-backed capacity-limited memory store.

    Provides insert, ignore, replace, update, delete, search, and retrieval
    operations.  This is the raw storage layer; memory management *decisions*
    (what to store / evict) are made by an RL policy or a baseline strategy.
    """

    def __init__(
        self,
        capacity: int = 10,
        db_path: str = ":memory:",
    ):
        self.capacity = capacity
        self.db_path = db_path
        self._conn = sqlite3.connect(db_path)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()
        self._id_counter = 0

    def _create_tables(self) -> None:
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                memory_id   INTEGER PRIMARY KEY,
                text        TEXT NOT NULL,
                topic       TEXT,
                timestamp   REAL NOT NULL,
                importance  REAL DEFAULT 0.0,
                usage_count INTEGER DEFAULT 0,
                embedding   TEXT,
                metadata    TEXT DEFAULT '{}'
            )
        """)
        self._conn.commit()

    # ── Core operations ──────────────────────────────────────────────

    def insert(self, text: str, topic: str = "", importance: float = 0.5,
               embedding: Optional[list[float]] = None,
               metadata: Optional[dict[str, Any]] = None) -> Optional[MemoryEntry]:
        """Insert a new memory.  Returns None if at capacity."""
        if self.count() >= self.capacity:
            return None

        self._id_counter += 1
        ts = time.time()
        meta_json = json.dumps(metadata or {})
        emb_json = json.dumps(embedding) if embedding else None

        self._conn.execute(
            "INSERT INTO memories (memory_id, text, topic, timestamp, importance, "
            "usage_count, embedding, metadata) VALUES (?, ?, ?, ?, ?, 0, ?, ?)",
            (self._id_counter, text, topic, ts, importance, emb_json, meta_json),
        )
        self._conn.commit()

        return MemoryEntry(
            memory_id=self._id_counter,
            text=text,
            topic=topic,
            timestamp=ts,
            importance=importance,
            usage_count=0,
            embedding=embedding,
            metadata=metadata or {},
        )

    def replace(self, old_id: int, text: str, topic: str = "",
                importance: float = 0.5,
                embedding: Optional[list[float]] = None,
                metadata: Optional[dict[str, Any]] = None) -> Optional[MemoryEntry]:
        """Delete old_id and insert a new memory in one transaction."""
        self.delete(old_id)
        # Temporarily increase capacity check since we just freed a slot
        return self.insert(text, topic, importance, embedding, metadata)

    def delete(self, memory_id: int) -> bool:
        """Delete a memory by ID."""
        cursor = self._conn.execute(
            "DELETE FROM memories WHERE memory_id = ?", (memory_id,)
        )
        self._conn.commit()
        return cursor.rowcount > 0

    def update_usage(self, memory_id: int) -> None:
        """Increment usage count."""
        self._conn.execute(
            "UPDATE memories SET usage_count = usage_count + 1 WHERE memory_id = ?",
            (memory_id,),
        )
        self._conn.commit()

    def get(self, memory_id: int) -> Optional[MemoryEntry]:
        """Get a memory by ID."""
        row = self._conn.execute(
            "SELECT * FROM memories WHERE memory_id = ?", (memory_id,)
        ).fetchone()
        return self._row_to_entry(row) if row else None

    def get_all(self) -> list[MemoryEntry]:
        """Get all memories, ordered by timestamp."""
        rows = self._conn.execute(
            "SELECT * FROM memories ORDER BY timestamp ASC"
        ).fetchall()
        return [self._row_to_entry(r) for r in rows]

    def count(self) -> int:
        """Number of stored memories."""
        row = self._conn.execute("SELECT COUNT(*) FROM memories").fetchone()
        return row[0]

    def is_full(self) -> bool:
        return self.count() >= self.capacity

    def clear(self) -> None:
        """Delete all memories."""
        self._conn.execute("DELETE FROM memories")
        self._conn.commit()

    # ── Search & retrieval ───────────────────────────────────────────

    def search_by_topic(self, topic: str) -> list[MemoryEntry]:
        """Return memories matching a topic."""
        rows = self._conn.execute(
            "SELECT * FROM memories WHERE topic = ? ORDER BY importance DESC",
            (topic,),
        ).fetchall()
        return [self._row_to_entry(r) for r in rows]

    def search_by_text(self, query: str, top_k: int = 5) -> list[MemoryEntry]:
        """Simple keyword-based text search (word overlap)."""
        all_mems = self.get_all()
        query_words = set(query.lower().split())
        scored = []
        for mem in all_mems:
            mem_words = set(mem.text.lower().split())
            overlap = len(query_words & mem_words)
            score = overlap / max(1, len(query_words))
            scored.append((score, mem))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [mem for _, mem in scored[:top_k]]

    def search_semantic(self, query_embedding: list[float],
                        top_k: int = 5) -> list[MemoryEntry]:
        """Semantic search using cosine similarity over embeddings."""
        import numpy as np

        all_mems = self.get_all()
        query_vec = np.array(query_embedding, dtype=np.float32)
        query_norm = np.linalg.norm(query_vec)
        if query_norm < 1e-9:
            return all_mems[:top_k]

        scored = []
        for mem in all_mems:
            if mem.embedding is None:
                continue
            mem_vec = np.array(mem.embedding, dtype=np.float32)
            mem_norm = np.linalg.norm(mem_vec)
            if mem_norm < 1e-9:
                continue
            sim = float(np.dot(query_vec, mem_vec) / (query_norm * mem_norm))
            scored.append((sim, mem))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [mem for _, mem in scored[:top_k]]

    def get_weakest(self) -> Optional[MemoryEntry]:
        """Get the 'weakest' memory (lowest importance, least used, oldest)."""
        row = self._conn.execute(
            "SELECT * FROM memories ORDER BY "
            "(importance * 0.4 + (CAST(usage_count AS REAL) / MAX(1, usage_count)) * 0.3) ASC, "
            "timestamp ASC LIMIT 1"
        ).fetchone()
        return self._row_to_entry(row) if row else None

    def get_oldest(self) -> Optional[MemoryEntry]:
        """Get the oldest memory."""
        row = self._conn.execute(
            "SELECT * FROM memories ORDER BY timestamp ASC LIMIT 1"
        ).fetchone()
        return self._row_to_entry(row) if row else None

    def get_least_used(self) -> Optional[MemoryEntry]:
        """Get the least-used memory."""
        row = self._conn.execute(
            "SELECT * FROM memories ORDER BY usage_count ASC, timestamp ASC LIMIT 1"
        ).fetchone()
        return self._row_to_entry(row) if row else None

    def get_least_frequent(self) -> Optional[MemoryEntry]:
        """Get memory with lowest usage_count (LFU candidate)."""
        return self.get_least_used()

    # ── Internals ────────────────────────────────────────────────────

    def _row_to_entry(self, row: sqlite3.Row) -> MemoryEntry:
        emb = json.loads(row["embedding"]) if row["embedding"] else None
        meta = json.loads(row["metadata"]) if row["metadata"] else {}
        return MemoryEntry(
            memory_id=row["memory_id"],
            text=row["text"],
            topic=row["topic"] or "",
            timestamp=row["timestamp"],
            importance=row["importance"],
            usage_count=row["usage_count"],
            embedding=emb,
            metadata=meta,
        )

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()

    def __del__(self) -> None:
        try:
            self._conn.close()
        except Exception:
            pass


class MemoryManager:
    """High-level memory manager with RL-policy-driven decisions.

    Public API for LLM integration:

        manager = MemoryManager(capacity=10)
        manager.observe("The user prefers Java.")
        context = manager.recall("Which programming language?")

    The manager delegates storage/eviction/retrieval decisions to a
    pluggable policy (RL agent or baseline).
    """

    def __init__(
        self,
        capacity: int = 10,
        db_path: str = ":memory:",
        policy: Optional[Any] = None,
        use_embeddings: bool = False,
        embedding_model: str = "all-MiniLM-L6-v2",
    ):
        self.store = MemoryStore(capacity=capacity, db_path=db_path)
        self.policy = policy  # RL agent or baseline strategy
        self._decision_log: list[dict[str, Any]] = []
        self.use_embeddings = use_embeddings
        self.embedding_model_name = embedding_model
        self._embedder = None

    def _get_embedder(self):
        if self._embedder is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._embedder = SentenceTransformer(self.embedding_model_name)
            except Exception as e:
                import logging
                logging.getLogger("memrl.memory").warning("Could not load SentenceTransformer: %s", e)
        return self._embedder

    def observe(self, text: str, topic: str = "", importance: float = 0.5,
                embedding: Optional[list[float]] = None,
                metadata: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        """Observe a new piece of information and decide what to do.

        If no policy is set, defaults to store-if-space behaviour.

        Returns:
            Decision record with action taken.
        """
        if embedding is None and self.use_embeddings:
            embedder = self._get_embedder()
            if embedder is not None:
                try:
                    embedding = embedder.encode(text).tolist()
                except Exception:
                    embedding = None

        decision = {"text": text, "topic": topic, "importance": importance}

        if self.policy is not None and hasattr(self.policy, "decide_storage"):
            action = self.policy.decide_storage(
                text=text, topic=topic, importance=importance,
                memory_store=self.store
            )
        else:
            # Default: store if there's space
            action = "store" if not self.store.is_full() else "ignore"

        if action == "store":
            entry = self.store.insert(text, topic, importance, embedding, metadata)
            decision["action"] = "store"
            decision["memory_id"] = entry.memory_id if entry else None
        elif action == "replace":
            weakest = self.store.get_weakest()
            if weakest:
                entry = self.store.replace(
                    weakest.memory_id, text, topic, importance, embedding, metadata
                )
                decision["action"] = "replace"
                decision["replaced_id"] = weakest.memory_id
                decision["memory_id"] = entry.memory_id if entry else None
            else:
                decision["action"] = "ignore"
        else:
            decision["action"] = "ignore"

        self._decision_log.append(decision)
        return decision

    def recall(self, query: str, top_k: int = 3,
               query_embedding: Optional[list[float]] = None) -> list[dict[str, Any]]:
        """Retrieve relevant memories for a query.

        Returns:
            List of memory dicts.
        """
        if self.policy is not None and hasattr(self.policy, "decide_retrieval"):
            num_retrieve = self.policy.decide_retrieval(
                query=query, memory_store=self.store
            )
        else:
            num_retrieve = top_k

        if num_retrieve == 0:
            return []

        if query_embedding is None and self.use_embeddings:
            embedder = self._get_embedder()
            if embedder is not None:
                try:
                    query_embedding = embedder.encode(query).tolist()
                except Exception:
                    query_embedding = None

        if query_embedding is not None:
            results = self.store.search_semantic(query_embedding, top_k=num_retrieve)
        else:
            results = self.store.search_by_text(query, top_k=num_retrieve)

        # Update usage counts
        for mem in results:
            self.store.update_usage(mem.memory_id)

        return [mem.to_dict() for mem in results]

    @property
    def memories(self) -> list[dict[str, Any]]:
        """Get all stored memories."""
        return [m.to_dict() for m in self.store.get_all()]

    @property
    def utilisation(self) -> float:
        """Memory utilisation ratio."""
        return self.store.count() / max(1, self.store.capacity)

    @property
    def decision_log(self) -> list[dict[str, Any]]:
        return list(self._decision_log)

    def clear(self) -> None:
        self.store.clear()
        self._decision_log.clear()
