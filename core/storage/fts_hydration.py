"""Cache-first zero-overflow-page hydration for FTS5 and keyword candidate rows.

When ``_record_light_cache`` already holds valid records for the active
``memories_content_revision``, querying only lightweight identity and counter
columns from ``memories`` avoids pulling multi-KB ``metadata`` overflow pages
from SQLite and re-hashing JSON blobs on every turn, while returning records
100% identical to full ``SELECT m.*`` parsing.
"""

from __future__ import annotations

import sqlite3
from dataclasses import replace
from typing import Any

from ..memory_atom import row_value
from ..models import MemoryRecord, clean_text, normalize_explicit_person_binding
from .common import SQLITE_IN_CHUNK_SIZE, _memory_time_sql
from .revision_ddl import (
    parse_memories_content_revision_int,
    sync_record_light_cache_dirty_log_sync,
)

_LIGHT_COUNTER_COLS = (
    "m.id, m.updated_at, m.reinforcement_score, m.injection_count, "
    "m.last_injected_at, m.last_accessed_at, m.access_count"
)
_LIGHT_COUNTER_COLS_PLAIN = (
    "id, updated_at, reinforcement_score, injection_count, "
    "last_injected_at, last_accessed_at, access_count"
)


def can_use_cache_first_hydration(store: Any, revision: str) -> bool:
    """Return True when safe to resolve FTS hits through ``_record_light_cache``."""
    if not revision:
        return False
    store_dict = getattr(store, "__dict__", {})
    if "_cached_from_row_light" in store_dict or "_fts_candidate_rows" in store_dict:
        return False
    cache = store_dict.get("_record_light_cache")
    return isinstance(cache, dict) and bool(cache)


def can_use_materialized_cache_first(store: Any, revision: str) -> bool:
    """Return True when safe to hydrate materialized candidate rows via ``_record_light_cache``."""
    if not revision:
        return False
    store_dict = getattr(store, "__dict__", {})
    if "_cached_from_row_light" in store_dict or "_materialized_candidate_rows" in store_dict:
        return False
    cache = store_dict.get("_record_light_cache")
    return isinstance(cache, dict) and bool(cache)


def can_use_current_window_cache_first(store: Any, revision: str) -> bool:
    """Return True when safe to hydrate current-window candidate rows via ``_record_light_cache``."""
    if not revision:
        return False
    store_dict = getattr(store, "__dict__", {})
    if "_cached_from_row_light" in store_dict or "_current_window_candidate_rows" in store_dict:
        return False
    cache = store_dict.get("_record_light_cache")
    return isinstance(cache, dict) and bool(cache)


def hydrate_light_rows_from_cache(
    store: Any,
    conn: sqlite3.Connection,
    light_rows: list[Any],
    *,
    revision: str,
) -> list[MemoryRecord]:
    """Hydrate lightweight ``(id, updated_at, counters...)`` rows in exact original order.

    Uses ``memories_dirty_log`` delta sync when available so unchanged rows stay
    100% warm across unrelated memory writes without reading multi-KB overflow
    pages. Any cache miss is fetched in chunked ``SELECT * FROM memories WHERE id IN (...)``
    queries and populated back into ``_record_light_cache``.
    """
    if not light_rows:
        return []
    delta_ok, base_rev, dirty_revs = sync_record_light_cache_dirty_log_sync(store, conn, revision)
    lock = getattr(store, "_record_light_cache_lock", None)
    resolved: list[MemoryRecord | None] = [None] * len(light_rows)
    miss_positions: dict[str, list[int]] = {}

    if lock is not None:
        with lock:
            cache = store.__dict__.get("_record_light_cache") or {}
            for idx, row in enumerate(light_rows):
                rid = str(row_value(row, "id", "") or "")
                if not rid:
                    continue
                entry = cache.get(rid)
                updated_at = row_value(row, "updated_at", "")
                hit = False
                if entry is not None and entry.updated_at == updated_at:
                    if entry.revision == revision:
                        hit = True
                    elif delta_ok:
                        entry_rev = parse_memories_content_revision_int(entry.revision)
                        if (
                            entry_rev is not None
                            and entry_rev >= base_rev
                            and entry_rev >= dirty_revs.get(rid, 0)
                        ):
                            entry.revision = revision
                            hit = True
                if hit:
                    tmpl = entry.template
                    reinforcement = float(row_value(row, "reinforcement_score", 0.0) or 0.0)
                    injection_count = int(row_value(row, "injection_count", 0) or 0)
                    last_injected_at = row_value(row, "last_injected_at", "")
                    last_accessed_at = row_value(row, "last_accessed_at", "")
                    access_count = int(row_value(row, "access_count", 0) or 0)
                    if (
                        reinforcement == tmpl.reinforcement_score
                        and injection_count == tmpl.injection_count
                        and last_injected_at == tmpl.last_injected_at
                        and last_accessed_at == tmpl.last_accessed_at
                        and access_count == tmpl.access_count
                    ):
                        resolved[idx] = tmpl
                    else:
                        resolved[idx] = replace(
                            tmpl,
                            reinforcement_score=reinforcement,
                            injection_count=injection_count,
                            last_injected_at=last_injected_at,
                            last_accessed_at=last_accessed_at,
                            access_count=access_count,
                        )
                else:
                    miss_positions.setdefault(rid, []).append(idx)
    else:
        for idx, row in enumerate(light_rows):
            rid = str(row_value(row, "id", "") or "")
            if rid:
                miss_positions.setdefault(rid, []).append(idx)

    if miss_positions:
        miss_ids = list(miss_positions.keys())
        fetched: dict[str, MemoryRecord] = {}
        for start in range(0, len(miss_ids), SQLITE_IN_CHUNK_SIZE):
            chunk = miss_ids[start : start + SQLITE_IN_CHUNK_SIZE]
            marks = ",".join("?" for _ in chunk)
            full_rows = conn.execute(
                f"SELECT * FROM memories WHERE id IN ({marks})",
                chunk,
            ).fetchall()
            for full_row in full_rows:
                rec = store._cached_from_row_light(full_row, revision=revision, copy=False)
                if rec.id:
                    fetched[rec.id] = rec
        for rid, positions in miss_positions.items():
            rec = fetched.get(rid)
            if rec is not None:
                for pos in positions:
                    resolved[pos] = rec

    return [rec for rec in resolved if rec is not None]


def fts_candidate_records_cache_first(
    store: Any,
    conn: sqlite3.Connection,
    terms: list[str],
    limit: int,
    include_pending: bool,
    *,
    revision: str,
    owner_bot_id: str = "",
    scope: str = "",
    group_id: str = "",
    session_id: str = "",
    user_id: str = "",
    subject_person_id: str = "",
    strict_session_only: bool = False,
    allow_cross_window: bool = False,
) -> list[MemoryRecord]:
    """Run FTS5 candidate search projecting only lightweight columns and hydrating via cache."""
    if not getattr(store, "_fts_enabled", False):
        return []
    query = store._fts_match_query(terms)
    if not query:
        return []
    where = f"m.lifecycle != 'archived' AND {store._recallable_memory_sql('m')}"
    where += " AND m.review_status != 'rejected'"
    where += " AND m.validity_status NOT IN ('deleted', 'quarantined', 'archived', 'expired')"
    params: list[Any] = [query]
    if not include_pending:
        where += " AND m.review_status != 'pending'"
    norm_bot = clean_text(owner_bot_id, 120)
    if norm_bot and norm_bot.casefold() not in {"self", "bot", "bot_self"}:
        where += " AND COALESCE(m.owner_bot_id, '') IN ('', 'self', ?)"
        params.append(norm_bot)
    norm_session = clean_text(session_id, 200)
    norm_scope = clean_text(scope, 40).lower()
    norm_group = clean_text(group_id, 120)
    norm_user = clean_text(user_id, 120)
    norm_person = clean_text(subject_person_id, 80)
    if strict_session_only and norm_session:
        where += " AND m.session_id = ?"
        params.append(norm_session)
    elif not allow_cross_window and norm_scope:
        if norm_scope == "group" and norm_group:
            group_parts = [
                "m.group_id = ?",
                "COALESCE(m.visibility, '') IN ('shareable', 'bot_self', '')",
                "COALESCE(m.scope, '') = ''",
            ]
            params.append(norm_group)
            if norm_user:
                group_parts.append("m.subject_id = ?")
                group_parts.append("m.object_id = ?")
                params.extend([norm_user, norm_user])
            if norm_person:
                group_parts.append("m.subject_person_id = ?")
                params.append(norm_person)
            where += f" AND ({' OR '.join(group_parts)})"
        elif norm_scope == "private" and (norm_session or norm_user or norm_person):
            priv_parts = [
                "COALESCE(m.visibility, '') IN ('shareable', 'bot_self', '')",
                "COALESCE(m.scope, '') = ''",
            ]
            if norm_session:
                priv_parts.append("m.session_id = ?")
                params.append(norm_session)
            if norm_user:
                priv_parts.append("m.subject_id = ?")
                priv_parts.append("m.object_id = ?")
                params.extend([norm_user, norm_user])
            if norm_person:
                priv_parts.append("m.subject_person_id = ?")
                params.append(norm_person)
            where += f" AND ({' OR '.join(priv_parts)})"
    join_clause = (
        "JOIN memories m ON m.rowid = memory_fts.rowid"
        if getattr(store, "_fts_uses_rowid", False)
        else "JOIN memories m ON m.id = memory_fts.memory_id"
    )
    try:
        light_rows = conn.execute(
            f"""
            WITH matched AS (
                SELECT m.rowid AS _rid,
                       bm25(memory_fts) AS _rank,
                       m.importance AS _imp,
                       {_memory_time_sql('m')} AS _ts
                FROM memory_fts
                {join_clause}
                WHERE memory_fts MATCH ?
                  AND {where}
                ORDER BY _rank, _imp DESC, _ts DESC
                LIMIT ?
            )
            SELECT {_LIGHT_COUNTER_COLS}
            FROM matched
            JOIN memories m ON m.rowid = matched._rid
            ORDER BY matched._rank, matched._imp DESC, matched._ts DESC
            """,
            params + [max(1, int(limit or 1))],
        ).fetchall()
    except sqlite3.Error:
        return []
    return hydrate_light_rows_from_cache(store, conn, light_rows, revision=revision)


def materialized_candidate_records_cache_first(
    store: Any,
    conn: sqlite3.Connection,
    limit: int,
    include_pending: bool,
    *,
    revision: str,
) -> list[MemoryRecord]:
    """Mirror ``_materialized_candidate_rows`` projecting only lightweight columns and hydrating via cache."""
    where = f"lifecycle != 'archived' AND {store._recallable_memory_sql()}"
    where += " AND review_status != 'rejected'"
    where += (
        " AND COALESCE(validity_status, 'active') NOT IN "
        "('archived', 'deleted', 'superseded', 'expired', 'quarantined')"
    )
    params: list[Any] = []
    if not include_pending:
        where += " AND review_status != 'pending'"
    budget = max(1, int(limit))
    important_half = max(1, budget // 2)
    recent_half = max(1, budget - important_half)
    rows = conn.execute(
        f"""
        SELECT * FROM (
            SELECT {_LIGHT_COUNTER_COLS_PLAIN} FROM memories WHERE {where}
            ORDER BY importance DESC, {_memory_time_sql()} DESC
            LIMIT ?
        )
        UNION ALL
        SELECT * FROM (
            SELECT {_LIGHT_COUNTER_COLS_PLAIN} FROM memories WHERE {where}
            ORDER BY {_memory_time_sql()} DESC
            LIMIT ?
        )
        """,
        params + [important_half] + params + [recent_half],
    ).fetchall()
    seen: set[str] = set()
    merged: list[Any] = []
    for row in rows:
        row_id = str(row["id"])
        if row_id in seen:
            continue
        seen.add(row_id)
        merged.append(row)
        if len(merged) >= budget:
            break
    return hydrate_light_rows_from_cache(store, conn, merged, revision=revision)


def current_window_candidate_records_cache_first(
    store: Any,
    conn: sqlite3.Connection,
    scope: str,
    session_id: str,
    user_id: str,
    group_id: str,
    limit: int,
    include_pending: bool,
    subject_person_id: str = "",
    identity_assurance: str = "",
    *,
    strict_session_only: bool = False,
    revision: str,
) -> list[MemoryRecord]:
    """Mirror ``_current_window_candidate_rows`` projecting only lightweight columns and hydrating via cache."""
    scope = clean_text(scope, 40).lower()
    session_id = clean_text(session_id, 200)
    user_id = clean_text(user_id, 120)
    group_id = clean_text(group_id, 120)
    subject_person_id, identity_assurance = normalize_explicit_person_binding(
        subject_person_id,
        identity_assurance,
    )
    branches: list[tuple[str, list[Any]]] = []
    if session_id:
        branches.append(("session_id=?", [session_id]))
    if not (strict_session_only and session_id):
        if scope == "group" and group_id:
            branches.append(("scope='group' AND group_id=?", [group_id]))
        elif scope == "private" and user_id:
            branches.append(("scope='private' AND subject_id=?", [user_id]))
            branches.append(("scope='private' AND object_id=?", [user_id]))
            branches.append(("scope='private' AND session_id=?", [f"together_companion:{user_id}"]))
            if subject_person_id:
                branches.append(
                    (
                        "scope='private' AND visibility='private_pair' "
                        "AND subject_person_id=? AND identity_assurance='explicit_linked'",
                        [subject_person_id],
                    )
                )
    if not branches:
        return []
    bounded_limit = max(1, int(limit or 1))
    base_where = f"lifecycle != 'archived' AND {store._recallable_memory_sql()}"
    if not include_pending:
        base_where += " AND review_status != 'pending'"
    time_sql = _memory_time_sql(include_updated=True)
    order_by = f"importance DESC, {time_sql} DESC"
    order_params: list[Any] = []
    if subject_person_id:
        order_by = (
            "CASE WHEN subject_person_id=? AND identity_assurance='explicit_linked' "
            "THEN 0 ELSE 1 END, " + order_by
        )
        order_params.append(subject_person_id)

    by_id: dict[str, Any] = {}
    non_empty_branches: list[list[Any]] = []
    for branch_where, branch_params in branches:
        rows = conn.execute(
            f"""
            SELECT {_LIGHT_COUNTER_COLS_PLAIN}, importance, subject_person_id, identity_assurance,
                   ({time_sql}) AS _cw_sort_time
            FROM memories
            WHERE {base_where} AND {branch_where}
            ORDER BY {order_by}
            LIMIT ?
            """,
            [*branch_params, *order_params, bounded_limit],
        ).fetchall()
        if not rows:
            continue
        non_empty_branches.append(rows)
        for row in rows:
            row_id = str(row["id"])
            if row_id not in by_id:
                by_id[row_id] = row
    if not by_id:
        return []
    if len(non_empty_branches) == 1:
        selected_rows = non_empty_branches[0][:bounded_limit]
    else:
        merged = list(by_id.values())
        merged.sort(
            key=lambda row: (
                0
                if (
                    subject_person_id
                    and row["subject_person_id"] == subject_person_id
                    and row["identity_assurance"] == "explicit_linked"
                )
                else 1,
                -float(row["importance"] if row["importance"] is not None else 0.0),
                -float(row["_cw_sort_time"] if row["_cw_sort_time"] is not None else 0.0),
            )
        )
        selected_rows = merged[:bounded_limit]
    return hydrate_light_rows_from_cache(store, conn, selected_rows, revision=revision)


__all__ = [
    "can_use_cache_first_hydration",
    "can_use_current_window_cache_first",
    "can_use_materialized_cache_first",
    "current_window_candidate_records_cache_first",
    "fts_candidate_records_cache_first",
    "hydrate_light_rows_from_cache",
    "materialized_candidate_records_cache_first",
]
