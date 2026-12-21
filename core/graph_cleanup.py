"""Plan a bounded graph cleanup against one SQLite snapshot.

The preview exposes counts only. A writer always computes its own plan after
acquiring the write transaction, so a preview never authorizes a stale delete.
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field


_INACTIVE = "(m.id IS NULL OR m.lifecycle = 'archived' OR COALESCE(m.validity_status, 'active') != 'active')"
_REFS = ("memory_id", "source_memory_id")


@dataclass
class _Plan:
    edges: set[str] = field(default_factory=set)
    orphans: list[str] = field(default_factory=list)
    detach: list[tuple[str, str]] = field(default_factory=list)
    protected: int = 0

    def counts(self) -> dict[str, int]:
        return {
            "deleted_edges": len(self.edges),
            "deleted_nodes": len(self.orphans),
            "detached_nodes": len(self.detach),
            "protected_nodes": self.protected,
        }


def _plan(conn: sqlite3.Connection, limit: int, prune_nodes: bool) -> _Plan:
    result = _Plan()
    if limit <= 0:
        return result
    candidates: set[str] = set()
    for edge, src, dst in conn.execute(
        f"""SELECT e.id, e.source_node_id, e.target_node_id
            FROM knowledge_edges e LEFT JOIN memories m ON m.id = e.source_memory_id
            WHERE e.source_memory_id != '' AND {_INACTIVE}
            ORDER BY e.updated_at, e.id LIMIT ?""", (limit,)
    ):
        result.edges.add(edge)
        candidates.update((src, dst))
    if not prune_nodes:
        return result

    # Also inspect stale provenance on nodes left behind by older deployments.
    # Never expand from an owner to every neighbor or delete another source's edge.
    for key in _REFS:
        expr = f"json_extract(n.metadata, '$.{key}')"
        candidates.update(row[0] for row in conn.execute(
            f"""SELECT n.id FROM knowledge_nodes n
                LEFT JOIN memories m ON m.id = {expr}
                WHERE json_valid(n.metadata) AND {expr} IS NOT NULL AND {expr} != ''
                  AND {_INACTIVE}
                ORDER BY n.updated_at, n.id LIMIT ?""", (limit,)
        ))

    ordered = sorted(candidates)
    for offset in range(0, len(ordered), 400):
        ids = ordered[offset:offset + 400]
        params = ",".join("?" for _ in ids)
        connected: set[str] = set()
        for column in ("source_node_id", "target_node_id"):
            connected.update(node for node, edge in conn.execute(
                f"SELECT {column}, id FROM knowledge_edges WHERE {column} IN ({params})",
                ids,
            ) if edge not in result.edges)
        rows = conn.execute(
            f"""SELECT n.id, n.metadata, a.id, b.id
                FROM knowledge_nodes n
                LEFT JOIN memories a ON a.id = json_extract(n.metadata, '$.memory_id')
                    AND a.lifecycle != 'archived' AND COALESCE(a.validity_status, 'active') = 'active'
                LEFT JOIN memories b ON b.id = json_extract(n.metadata, '$.source_memory_id')
                    AND b.lifecycle != 'archived' AND COALESCE(b.validity_status, 'active') = 'active'
                WHERE n.id IN ({params}) AND json_valid(n.metadata)""", ids,
        )
        for node, metadata, owner, source in rows:
            if node not in connected and not owner and not source:
                result.orphans.append(node)
                continue
            result.protected += 1
            meta = json.loads(metadata)
            if not isinstance(meta, dict):
                continue
            obsolete = [k for k, live in zip(_REFS, (owner, source)) if meta.get(k) and not live]
            if obsolete:
                for key in obsolete:
                    del meta[key]
                result.detach.append((json.dumps(meta, ensure_ascii=False), node))
    return result


def preview_graph_cleanup(conn: sqlite3.Connection, limit: int = 2000) -> dict[str, int]:
    """Read only. Never expose node labels, IDs or other memory contents."""
    plan = _plan(conn, limit, True)
    return {
        "orphan_nodes": len(plan.orphans),
        "stale_edges": len(plan.edges),
        "stale_references": len(plan.detach),
        "protected_nodes": plan.protected,
    }


def prune_graph(conn: sqlite3.Connection, limit: int, prune_nodes: bool) -> dict[str, int]:
    """Caller owns an immediate transaction and rolls back all errors."""
    if not conn.in_transaction:
        raise RuntimeError("Graph cleanup requires a transaction")
    plan = _plan(conn, limit, prune_nodes)
    conn.executemany("DELETE FROM knowledge_edges WHERE id = ?", ((k,) for k in plan.edges))
    conn.executemany("DELETE FROM knowledge_nodes WHERE id = ?", ((k,) for k in plan.orphans))
    conn.executemany("UPDATE knowledge_nodes SET metadata = ? WHERE id = ?", plan.detach)
    return plan.counts()
