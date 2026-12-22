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

CREATE TABLE IF NOT EXISTS memories_dirty_log (
    memory_id TEXT PRIMARY KEY,
    rev INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_memories_dirty_log_rev ON memories_dirty_log(rev);

DROP TRIGGER IF EXISTS trg_memories_content_revision_insert;
CREATE TRIGGER trg_memories_content_revision_insert
AFTER INSERT ON memories
BEGIN
    UPDATE memories_content_revision SET revision = revision + 1 WHERE singleton = 1;
    DELETE FROM memories_dirty_log WHERE memory_id = NEW.id;
    INSERT INTO memories_dirty_log(memory_id, rev)
    SELECT NEW.id, revision FROM memories_content_revision WHERE singleton = 1;
END;
DROP TRIGGER IF EXISTS trg_memories_content_revision_delete;
CREATE TRIGGER trg_memories_content_revision_delete
AFTER DELETE ON memories
BEGIN
    UPDATE memories_content_revision SET revision = revision + 1 WHERE singleton = 1;
    DELETE FROM memories_dirty_log WHERE memory_id = OLD.id;
    INSERT INTO memories_dirty_log(memory_id, rev)
    SELECT OLD.id, revision FROM memories_content_revision WHERE singleton = 1;
END;
DROP TRIGGER IF EXISTS trg_memories_content_revision_update;
CREATE TRIGGER trg_memories_content_revision_update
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
    DELETE FROM memories_dirty_log WHERE memory_id IN (NEW.id, OLD.id);
    INSERT INTO memories_dirty_log(memory_id, rev)
    SELECT NEW.id, revision FROM memories_content_revision WHERE singleton = 1;
    INSERT INTO memories_dirty_log(memory_id, rev)
    SELECT OLD.id, revision FROM memories_content_revision WHERE singleton = 1 AND OLD.id != NEW.id;
END;
"""

_MAX_DIRTY_REVS_IN_MEM = 32768


def ensure_memories_content_revision_sync(conn: sqlite3.Connection) -> None:
    """Create the ``memories_content_revision`` and ``memories_dirty_log`` DDL idempotently."""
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


def parse_memories_content_revision_int(revision: str) -> int | None:
    """Parse ``'mc:<int>'`` revision tags into an integer; return ``None`` otherwise."""
    if not revision or not revision.startswith("mc:"):
        return None
    try:
        return int(revision[3:])
    except ValueError:
        return None


def note_record_light_cache_base_rev(store: object, revision: str) -> None:
    """Initialize the delta-sync baseline revision on first ``mc:<int>`` cache write (caller holds lock)."""
    rev_int = parse_memories_content_revision_int(revision)
    if rev_int is None:
        return
    store_dict = getattr(store, "__dict__", None)
    if not isinstance(store_dict, dict):
        return
    if store_dict.get("_record_light_cache_synced_rev") is None:
        store_dict["_record_light_cache_base_rev"] = rev_int
        store_dict["_record_light_cache_synced_rev"] = rev_int
        store_dict.setdefault("_record_light_cache_dirty_revs", {})


def sync_record_light_cache_dirty_log_sync(
    store: object,
    conn: sqlite3.Connection,
    revision: str,
) -> tuple[bool, int, dict[str, int]]:
    """Evict only IDs mutated in ``memories_dirty_log`` since last sync, keeping unchanged rows warm.

    Returns ``(delta_ok, base_rev, dirty_revs_snapshot)``. Falls back cleanly to
    ``(False, 0, {})`` on legacy or read-only databases lacking ``memories_dirty_log``.
    """
    cur_rev = parse_memories_content_revision_int(revision)
    if cur_rev is None:
        return False, 0, {}
    lock = getattr(store, "_record_light_cache_lock", None)
    store_dict = getattr(store, "__dict__", None)
    if lock is None or not isinstance(store_dict, dict):
        return False, 0, {}

    with lock:
        synced_rev = store_dict.get("_record_light_cache_synced_rev")
        verified = bool(store_dict.get("_record_light_cache_dirty_log_verified"))
        if verified and synced_rev == cur_rev:
            base_rev = int(store_dict.get("_record_light_cache_base_rev", cur_rev))
            dirty_revs = store_dict.get("_record_light_cache_dirty_revs")
            return True, base_rev, dict(dirty_revs) if isinstance(dirty_revs, dict) else {}

    try:
        if synced_rev is None or not verified:
            conn.execute("SELECT 1 FROM memories_dirty_log LIMIT 1").fetchone()
        delta_rows: list[tuple[str, int]] = []
        if synced_rev is not None and cur_rev > int(synced_rev):
            delta_rows = [
                (str(r[0]), int(r[1]))
                for r in conn.execute(
                    "SELECT memory_id, rev FROM memories_dirty_log WHERE rev > ?",
                    (int(synced_rev),),
                ).fetchall()
                if r[0]
            ]
    except sqlite3.OperationalError:
        return False, 0, {}

    with lock:
        cache = store_dict.get("_record_light_cache")
        dirty_revs = store_dict.get("_record_light_cache_dirty_revs")
        if not isinstance(dirty_revs, dict):
            dirty_revs = {}
            store_dict["_record_light_cache_dirty_revs"] = dirty_revs
        store_dict["_record_light_cache_dirty_log_verified"] = True
        cur_synced = store_dict.get("_record_light_cache_synced_rev")
        if cur_synced is None or cur_rev < int(cur_synced):
            if cur_synced is not None and isinstance(cache, dict):
                cache.clear()
            dirty_revs.clear()
            store_dict["_record_light_cache_base_rev"] = cur_rev
            store_dict["_record_light_cache_synced_rev"] = cur_rev
            return True, cur_rev, {}
        if cur_rev > int(cur_synced):
            for mid, drev in delta_rows:
                prev = dirty_revs.get(mid, 0)
                if drev > prev:
                    dirty_revs[mid] = drev
                if isinstance(cache, dict) and mid in cache:
                    entry_rev = parse_memories_content_revision_int(getattr(cache[mid], "revision", ""))
                    if entry_rev is None or entry_rev < drev:
                        cache.pop(mid, None)
            if len(dirty_revs) > _MAX_DIRTY_REVS_IN_MEM:
                if isinstance(cache, dict):
                    cache.clear()
                dirty_revs.clear()
                store_dict["_record_light_cache_base_rev"] = cur_rev
            store_dict["_record_light_cache_synced_rev"] = cur_rev
        base_rev = int(store_dict.get("_record_light_cache_base_rev", cur_rev))
        return True, base_rev, dict(dirty_revs)


__all__ = [
    "MEMORIES_CONTENT_REVISION_DDL",
    "ensure_memories_content_revision_sync",
    "note_record_light_cache_base_rev",
    "parse_memories_content_revision_int",
    "read_memories_content_revision_sync",
    "sync_record_light_cache_dirty_log_sync",
]
