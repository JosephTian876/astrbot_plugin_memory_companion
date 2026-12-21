"""Describe actual injection separately from currently inspectable sources."""
from __future__ import annotations

from typing import Any

from .models import clean_text
from .scope_envelope import is_active_validity


def source_counts(ids: list[str]) -> dict[str, int]:
    timeline = sum(str(mid).startswith("timeline_") for mid in ids)
    return {"timeline": timeline, "memory": len(ids) - timeline}


async def describe_injections(store: Any, rows: list[dict[str, Any]]) -> None:
    """Resolve all IDs in two batched reads. UI details never include timeline text."""
    ids = {clean_text(mid, 120) for row in rows for mid in row.get("selected_memory_ids") or ()}
    timeline_ids = [key.removeprefix("timeline_") for key in ids if key.startswith("timeline_")]
    memory_ids = [key for key in ids if not key.startswith("timeline_")]
    memories = await store.get_memories_by_ids(memory_ids) if memory_ids else {}
    timeline = await store.get_timeline_by_ids(timeline_ids) if timeline_ids else {}
    for row in rows:
        sources = []
        selected = []
        keys = row.get("selected_memory_ids") or []
        counts = (row.get("retrieval_info") or {}).get("source_counts") or source_counts(keys)
        for key in keys:
            if key.startswith("timeline_"):
                event = timeline.get(key.removeprefix("timeline_"))
                visible = bool(event and not event.get("checkpoint_discarded_at")
                               and event.get("session_id") == row.get("session_id")
                               and event.get("bot_id") == row.get("bot_id"))
                sources.append({"kind": "timeline", "available": visible})
                continue
            record = memories.get(key)
            visible = bool(
                record and record.visibility != "internal" and record.review_status not in ("pending", "rejected")
                and is_active_validity(record.validity_status, record.lifecycle, record.valid_to)
                and record.session_id == row.get("session_id") and record.owner_bot_id == row.get("bot_id")
                and record.sensitivity not in ("private", "restricted")
            )
            sources.append({"kind": "memory", "available": visible})
            if visible:
                selected.append({
                    "id": key, "memory_type": record.memory_type, "scope": record.scope,
                    "session_id": record.session_id, "content": clean_text(record.content, 120),
                })
        row["selected_memories"] = selected
        row["source_counts"] = counts
        row["sources"] = sources
        row["unavailable_count"] = max(0, sum(counts.values()) - sum(item["available"] for item in sources))
        row["has_injection"] = int(row.get("injection_chars") or 0) > 0
