"""Schema DDL helper for memories-only content revision tracking.

``memories_content_revision`` advances ONLY on ``memories`` semantic mutations
(INSERT, DELETE, and semantic-column UPDATE — never on ``memory_embeddings`` or
``memory_acl_*`` writes), so candidate-bundle and lightweight row caches stay
warm throughout background embedding backfill bursts without risking stale data.
"""

from __future__ import annotations

import sqlite3

MEMORIES_CONTENT_REVISION_DDL = """
CREATE TABLE IF NOT EXISTS memories_content_revision (
    singleton INTEGER PRIMARY KEY CHECK(singleton = 1),
    revision INTEGER NOT NULL DEFAULT 0
);
INSERT OR IGNORE INTO memories_content_revision(singleton, revision) VALUES(1, 0);

CREATE TRIGGER IF NOT EXISTS trg_memories_content_revision_insert
AFTER INSERT ON memories
BEGIN
    UPDATE memories_content_revision SET revision = revision + 1 WHERE singleton = 1;
END;
CREATE TRIGGER IF NOT EXISTS trg_memories_content_revision_delete
AFTER DELETE ON memories
BEGIN
    UPDATE memories_content_revision SET revision = revision + 1 WHERE singleton = 1;
END;
DROP TRIGGER IF EXISTS trg_memories_content_revision_update;
CREATE TRIGGER IF NOT EXISTS trg_memories_content_revision_update
AFTER UPDATE OF
    memory_type, subject_kind, subject_id, subject_name, subject_role,
    object_kind, object_id, object_name, object_role, scope, session_id,
    subject_person_id, identity_assurance,
    platform, message_id, group_id, visibility, sayability, reality_level,
    lifecycle, content, evidence, confidence, importance, review_status,
    tags, metadata, created_at, updated_at, occurred_at, source_plugin,
    import_batch_id, content_fingerprint, merged_count, supersedes_id,
    owner_bot_id, validity_status, valid_from, valid_to, salience,
    durability, sensitivity, canonical_key
ON memories
BEGIN
    UPDATE memories_content_revision SET revision = revision + 1 WHERE singleton = 1;
END;
"""


def ensure_memories_content_revision_sync(conn: sqlite3.Connection) -> None:
    """Create the ``memories_content_revision`` singleton table and triggers idempotently."""
    conn.executescript(MEMORIES_CONTENT_REVISION_DDL)


def read_memories_content_revision_sync(conn: sqlite3.Connection, fallback_revision: str = "") -> str:
    """Read ``memories_content_revision`` when present, falling back to ``fallback_revision``."""
    try:
        row = conn.execute(
            "SELECT revision FROM memories_content_revision WHERE singleton=1"
        ).fetchone()
        if row is not None:
            return f"mc:{int(row[0] or 0)}"
    except sqlite3.OperationalError:
        pass
    return fallback_revision


__all__ = [
    "MEMORIES_CONTENT_REVISION_DDL",
    "ensure_memories_content_revision_sync",
    "read_memories_content_revision_sync",
]
