"""Checked vector writes and durable progress for incremental index maintenance."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass

from .models import MemoryRecord, memory_embedding_text_hash, utc_now
from .shadow_embedding import (
    compare_embedding_fingerprints,
    embedding_space_id,
    get_active_embedding_fingerprint_sync,
    inspect_active_embedding_state_sync,
    provider_fingerprint,
    set_active_embedding_fingerprint_sync,
)


def eligibility(store, include_pending):
    where = f"""m.lifecycle!='archived' AND {store._recallable_memory_sql("m")}
                AND m.validity_status='active' AND m.review_status!='rejected'
                AND (m.valid_to='' OR julianday(m.valid_to)>julianday('now'))"""
    return where if include_pending else where + " AND m.review_status!='pending'"


def _origin(record):
    return (
        record.owner_bot_id,
        record.scope,
        record.session_id,
        record.platform,
        record.subject.kind,
        record.subject.id,
        record.object.kind,
        record.object.id,
        record.group_id,
        record.visibility,
        record.sensitivity,
        record.review_status,
        record.metadata.get("persona_id"),
    )


def needs_embedding(store, provider_id, space, record, text_hash, include_pending, max_chars):
    """Recheck queued work against edits, retry deadlines and completed writes."""
    with store._read_conn_sync() as conn:
        row = conn.execute(
            f"""SELECT m.*,e.text_hash AS indexed_hash,r.retry_at AS retry_at
                FROM memories m
                LEFT JOIN memory_embeddings e ON e.provider_id=? AND e.memory_id=m.id
                LEFT JOIN embedding_retries r ON r.space=? AND r.memory_id=m.id
                WHERE m.id=? AND {eligibility(store, include_pending)}
                  AND (r.retry_at IS NULL OR r.retry_at<=? OR r.source_updated!=m.updated_at
                       OR r.text_hash!=?)""",
            (provider_id, space, record.id, time.time(), text_hash),
        ).fetchone()
    if row is None:
        return False
    current = MemoryRecord.from_row(row)
    if (
        _origin(record) != _origin(current)
        or memory_embedding_text_hash(current, max_chars=max_chars) != text_hash
    ):
        return False
    if row["indexed_hash"] != text_hash:
        return True

    # Restoring previously indexed text after a failed edit also completes the
    # retry. Otherwise that row can occupy the first batch indefinitely.
    if row["retry_at"] is not None:
        with store._lock, store._transaction_sync():
            store._conn.execute(
                "DELETE FROM embedding_retries WHERE space=? AND memory_id=? AND retry_at=?",
                (space, record.id, row["retry_at"]),
            )
    return False


def commit_if_current(
    store,
    provider,
    provider_id,
    space,
    record,
    text_hash,
    vector,
    include_pending,
    max_chars,
):
    """Check row identity, source digest and model in the same transaction as the upsert."""
    with store._lock, store._transaction_sync():
        if embedding_space_id(provider, provider_id) != space:
            return "model_changed"
        declared = provider_fingerprint(provider, provider_id)
        if declared.dim and declared.dim != len(vector):
            return "dimension_mismatch"
        live = provider_fingerprint(provider, provider_id, len(vector))
        row = store._conn.execute(
            f"SELECT m.* FROM memories m WHERE m.id=? AND {eligibility(store, include_pending)}",
            (record.id,),
        ).fetchone()
        if row is None:
            return "inactive"
        current = MemoryRecord.from_row(row)
        if (
            _origin(record) != _origin(current)
            or memory_embedding_text_hash(current, max_chars=max_chars) != text_hash
        ):
            return "changed"
        active = get_active_embedding_fingerprint_sync(store)
        if active is None:
            active, count, providers, dims = inspect_active_embedding_state_sync(store)
            comparison = compare_embedding_fingerprints(
                active,
                live,
                active_vector_count=count,
                observed_provider_ids=providers,
                observed_dims=dims,
            )
        else:
            comparison = compare_embedding_fingerprints(active, live)
        if comparison["mismatch"]:
            return comparison["reason"]
        store._upsert_memory_embedding_sync(
            record.id, provider_id, text_hash, vector, _commit=False
        )
        if (
            active is None
            or (not active.model_name and live.model_name)
            or not active.dim
        ):
            set_active_embedding_fingerprint_sync(store, live, commit=False)
        store._conn.execute(
            "DELETE FROM embedding_retries WHERE space=? AND memory_id=?",
            (space, record.id),
        )
        return "stored"


@dataclass(frozen=True, slots=True)
class Scan:
    records: list[MemoryRecord]
    cursor: str
    priority: bool


def scan(store, provider_id, space, limit, include_pending, max_chars):
    """Fill missing rows by newest first; inspect stale hashes by a separate stable cursor."""
    where = eligibility(store, include_pending)
    cursor_key = checkpoint_key(space, include_pending, max_chars)
    with store._read_conn_sync() as conn:
        rows = conn.execute(
            f"""SELECT m.* FROM memories m
                LEFT JOIN memory_embeddings e ON e.provider_id=? AND e.memory_id=m.id
                LEFT JOIN embedding_retries r ON r.space=? AND r.memory_id=m.id
                WHERE {where} AND (e.memory_id IS NULL OR r.memory_id IS NOT NULL)
                  AND (r.retry_at IS NULL OR r.retry_at<=? OR r.source_updated!=m.updated_at)
                ORDER BY julianday(m.created_at) DESC,m.id DESC LIMIT ?""",
            (provider_id, space, time.time(), limit),
        ).fetchall()
        if rows:
            return Scan([MemoryRecord.from_row(row) for row in rows], "", True)
        state = conn.execute(
            "SELECT value FROM schema_metadata WHERE key=?", (cursor_key,)
        ).fetchone()
        after = state[0] if state else ""
        width = min(2000, limit * 8)
        rows = conn.execute(
            f"""SELECT m.*,e.text_hash AS stored_hash FROM memories m
                JOIN memory_embeddings e ON e.provider_id=? AND e.memory_id=m.id
                LEFT JOIN embedding_retries r ON r.space=? AND r.memory_id=m.id
                WHERE {where} AND m.id>?
                  AND (r.retry_at IS NULL OR r.retry_at<=? OR r.source_updated!=m.updated_at)
                ORDER BY m.id LIMIT ?""",
            (provider_id, space, after, time.time(), width),
        ).fetchall()
    found = []
    cursor = ""
    for row in rows:
        record = MemoryRecord.from_row(row)
        cursor = record.id
        if (
            memory_embedding_text_hash(record, max_chars=max_chars)
            != row["stored_hash"]
        ):
            found.append(record)
            if len(found) >= limit:
                break
    else:
        if len(rows) < width:
            cursor = ""
    return Scan(found, cursor, False)


def checkpoint_key(space, pending, chars):
    return (
        "embedding_after:"
        + hashlib.sha256(f"{space}:{pending}:{chars}".encode()).hexdigest()
    )


def save_progress(store, space, cursor, pending, max_chars, failures):
    with store._lock, store._transaction_sync():
        if cursor is not None:
            store._conn.execute(
                """INSERT INTO schema_metadata(key,value,updated_at) VALUES(?,?,?)
                   ON CONFLICT(key) DO UPDATE SET value=excluded.value,updated_at=excluded.updated_at
                   WHERE value!=excluded.value""",
                (checkpoint_key(space, pending, max_chars), cursor, utc_now()),
            )
        for record, reason in failures:
            store._conn.execute(
                """INSERT INTO embedding_retries(space,memory_id,source_updated,text_hash,retry_at,reason)
                   SELECT ?,id,updated_at,?,?,? FROM memories WHERE id=? AND updated_at=?
                   ON CONFLICT(space,memory_id) DO UPDATE SET source_updated=excluded.source_updated,
                   text_hash=excluded.text_hash,retry_at=excluded.retry_at,reason=excluded.reason""",
                (
                    space,
                    memory_embedding_text_hash(record, max_chars=max_chars),
                    time.time() + 30,
                    reason,
                    record.id,
                    record.updated_at,
                ),
            )
