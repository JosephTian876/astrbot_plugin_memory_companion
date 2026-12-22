"""Revision- and bitemporal-validated LRU cache for scoped knowledge subgraphs.

``fetch_scoped_knowledge_subgraph`` joins ``knowledge_nodes``, ``knowledge_edges``,
``memories``, ``memory_person_links``, and ``cross_window_threads`` and parses
hundreds of ``ScopeEnvelope`` records (~200-370 ms on large DBs). Caching the
result against a lightweight revision + row-watermark token plus the earliest
future ``valid_to`` timestamp eliminates redundant scans while staying 100%
exact across any graph, memory, person-link, thread, or clock boundary change.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
import math
import sqlite3
import threading
import time
from typing import Any

from .revision_ddl import read_memories_content_revision_sync

_SUBGRAPH_CACHE_MAX_ENTRIES = 32


@dataclass(frozen=True, slots=True)
class _SubgraphCacheEntry:
    valid_until: float
    nodes: tuple[dict[str, Any], ...]
    edges: tuple[dict[str, Any], ...]
    person_links: tuple[dict[str, Any], ...]
    cross_window_threads: tuple[dict[str, Any], ...]


def _parse_valid_to_ts(raw_valid_to: Any) -> float | None:
    if not raw_valid_to:
        return None
    text = str(raw_valid_to).strip()
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def read_subgraph_cache_token(conn: sqlite3.Connection) -> tuple[Any, ...]:
    """Read an atomic lightweight token covering all tables read by subgraph fetch."""
    try:
        k_row = conn.execute("SELECT revision FROM knowledge_revision WHERE singleton=1").fetchone()
        k_rev = int(k_row[0] or 0) if k_row is not None else -1
    except sqlite3.OperationalError:
        k_rev = -1
    try:
        r_row = conn.execute("SELECT revision FROM retrieval_revision WHERE singleton=1").fetchone()
        r_fallback = str(int(r_row[0] or 0)) if r_row is not None else ""
    except sqlite3.OperationalError:
        r_fallback = ""
    m_rev = read_memories_content_revision_sync(conn, r_fallback)
    try:
        mpl = conn.execute(
            "SELECT COUNT(*), COALESCE(MAX(rowid), 0), COALESCE(MAX(updated_at), '') FROM memory_person_links"
        ).fetchone()
        mpl_tok = (int(mpl[0] or 0), int(mpl[1] or 0), str(mpl[2] or "")) if mpl else (0, 0, "")
    except sqlite3.OperationalError:
        mpl_tok = (-1, 0, "")
    try:
        cwt = conn.execute(
            "SELECT COUNT(*), COALESCE(MAX(rowid), 0), COALESCE(MAX(updated_at), '') FROM cross_window_threads"
        ).fetchone()
        cwt_tok = (int(cwt[0] or 0), int(cwt[1] or 0), str(cwt[2] or "")) if cwt else (0, 0, "")
    except sqlite3.OperationalError:
        cwt_tok = (-1, 0, "")
    return (k_rev, m_rev, mpl_tok, cwt_tok)


def subgraph_cache_get(
    store: Any,
    key: tuple[Any, ...],
    now_ts: float,
) -> dict[str, list[dict[str, Any]]] | None:
    lock = store.__dict__.get("_subgraph_cache_lock")
    if lock is None:
        return None
    with lock:
        cache = store.__dict__.get("_subgraph_cache")
        if not isinstance(cache, OrderedDict):
            return None
        entry = cache.get(key)
        if entry is None:
            return None
        if now_ts >= entry.valid_until:
            cache.pop(key, None)
            return None
        cache.move_to_end(key)
        return {
            "nodes": [dict(n) for n in entry.nodes],
            "edges": [dict(e) for e in entry.edges],
            "person_links": [dict(p) for p in entry.person_links],
            "cross_window_threads": [dict(t) for t in entry.cross_window_threads],
        }


def subgraph_cache_put(
    store: Any,
    key: tuple[Any, ...],
    result: dict[str, list[dict[str, Any]]],
    *,
    raw_valid_tos: list[Any],
    now_ts: float,
) -> None:
    valid_until = math.inf
    for raw_vt in raw_valid_tos:
        ts = _parse_valid_to_ts(raw_vt)
        if ts is not None and ts > now_ts:
            valid_until = min(valid_until, ts)
    entry = _SubgraphCacheEntry(
        valid_until=valid_until,
        nodes=tuple(dict(n) for n in result.get("nodes", ())),
        edges=tuple(dict(e) for e in result.get("edges", ())),
        person_links=tuple(dict(p) for p in result.get("person_links", ())),
        cross_window_threads=tuple(dict(t) for t in result.get("cross_window_threads", ())),
    )
    lock = store.__dict__.get("_subgraph_cache_lock")
    if lock is None:
        lock = store.__dict__.setdefault("_subgraph_cache_lock", threading.Lock())
    with lock:
        cache = store.__dict__.get("_subgraph_cache")
        if not isinstance(cache, OrderedDict):
            cache = OrderedDict()
            store._subgraph_cache = cache
        # Evict stale entries from older revisions first so cache stays tight.
        rev_prefix = key[0]
        stale = [k for k in cache if k[0] != rev_prefix]
        for k in stale:
            cache.pop(k, None)
        cache[key] = entry
        cache.move_to_end(key)
        while len(cache) > _SUBGRAPH_CACHE_MAX_ENTRIES:
            cache.popitem(last=False)


__all__ = [
    "read_subgraph_cache_token",
    "subgraph_cache_get",
    "subgraph_cache_put",
]
