"""Resumable, row-addressed imports from one read-only LivingMemory snapshot."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from .models import clean_text, json_dumps, json_loads, new_id, utc_now


def _digest(values):
    return sha256(
        json.dumps(values, ensure_ascii=False, sort_keys=True, default=str).encode()
    ).hexdigest()


def _source_key(table, stable, doc, session, text):
    return _digest(
        (table, str(stable), str(doc or ""), session or "", clean_text(text, 3000))
    )


def _legacy_imports(store):
    # Files imported before progress tracking already retain the original document
    # number and session. Do not re-merge those facts or increase their weight.
    prior = set()
    with store._read_conn_sync() as conn:
        for content, raw in conn.execute(
            """SELECT content,metadata FROM memories WHERE source_plugin='livingmemory'
               AND json_valid(metadata) AND json_extract(metadata,'$.source_row_version') IS NULL"""
        ):
            meta = json_loads(raw, {})
            if not isinstance(meta, dict) or meta.get("source_row_id") is None:
                continue
            prior.add(
                _source_key(
                    meta.get("source_table"),
                    meta["source_row_id"],
                    meta.get("source_doc_id"),
                    meta.get("livingmemory_original_session_id"),
                    content,
                )
            )
    return prior


def _known(store, keys):
    with store._read_conn_sync() as conn:
        if not conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='livingmemory_progress'"
        ).fetchone():
            return {}
        marks = ",".join("?" for _ in keys)
        return dict(
            conn.execute(
                f"SELECT source_key,source_revision FROM livingmemory_progress WHERE source_key IN ({marks})",
                keys,
            )
        )


def _commit_page(migrator, entries, batch, totals, cancelled):
    store = migrator.store
    conn = store._conn
    with store._lock, store._transaction_sync():
        conn.execute("""CREATE TABLE IF NOT EXISTS livingmemory_progress(
            source_key TEXT PRIMARY KEY, source_revision TEXT NOT NULL, batch_id TEXT NOT NULL,
            memory_id TEXT NOT NULL, state TEXT NOT NULL)""")
        for key, source_revision, record, role, state in entries:
            if cancelled.is_set():
                raise InterruptedError("导入已取消。已经完成的批次会在下次导入时跳过。")
            if conn.execute(
                "SELECT 1 FROM livingmemory_progress WHERE source_key=?", (key,)
            ).fetchone():
                totals["skipped"] += 1
                continue
            mid = ""
            if record is not None:
                # A full source key is used for identity only. Unrelated rows keep their own IDs.
                record.id = f"imported_{key}"
                record.metadata["source_row_version"] = source_revision
                if not conn.execute(
                    "SELECT 1 FROM memories WHERE id=?", (record.id,)
                ).fetchone():
                    mid = store._insert_memory_sync(record, _commit=False)
                    result = "imported" if mid == record.id else "merged"
                    totals[result] += 1
                    if result == "imported":
                        totals[
                            {
                                "bound_orphan": "bound_orphans",
                                "unbound_orphan": "unbound_orphans",
                            }.get(role, "preserved_scoped")
                        ] += 1
                    if state != "active":
                        totals[state] += 1
                else:
                    mid = record.id
                    totals["skipped"] += 1
            else:
                totals["skipped"] += 1
                if state == "deleted":
                    totals["deleted"] += 1
            conn.execute(
                "INSERT INTO livingmemory_progress VALUES(?,?,?,?,?)",
                (key, source_revision, batch["id"], mid, state),
            )
        conn.execute(
            """INSERT INTO import_batches(id,source_plugin,source_path,mode,stats,created_at)
               VALUES(?,'livingmemory',?,?,?,?) ON CONFLICT(id) DO UPDATE SET stats=excluded.stats""",
            (
                batch["id"],
                batch["path"],
                batch["mode"],
                json_dumps({**totals, "binding_target": batch["binding_target"]}),
                batch["created_at"],
            ),
        )


def import_pages(migrator, source, binding, default_review_status, limit, cancelled):
    from .migration_livingmemory import open_external_sqlite

    store = migrator.store
    path = Path(source["path"])
    batch = {
        "id": new_id("import"),
        "path": str(path),
        "mode": "import_bound" if binding else "import",
        "binding_target": binding.to_dict() if binding else None,
        "created_at": utc_now(),
    }
    totals = Counter(
        {
            k: 0
            for k in (
                "imported",
                "merged",
                "skipped",
                "failed",
                "scanned",
                "processed",
                "bound_orphans",
                "unbound_orphans",
                "preserved_scoped",
                "changed",
                "archived",
                "deleted",
                "quarantined",
            )
        }
    )
    reports = []
    skipped = []
    legacy = _legacy_imports(store)
    try:
        with open_external_sqlite(path) as external:
            external.execute("BEGIN")
            source_schema = external.execute("PRAGMA user_version").fetchone()[0]
            for table in source["tables"]:
                name = table["name"]
                if not table["importable"]:
                    skipped.append(
                        {
                            "name": name,
                            "count": table["count"],
                            "note": table.get("note") or "not_importable",
                        }
                    )
                    continue
                start = totals.copy()
                cursor = None
                while limit <= 0 or totals["processed"] < limit:
                    rows = migrator._read_rows(
                        path, name, table["columns"], 256, conn=external, cursor=cursor
                    )
                    if not rows:
                        break
                    cursor = rows[-1]["_lm_cursor"]
                    keyed = []
                    for row in rows:
                        stable = (
                            row.get("id")
                            if row.get("id") is not None
                            else row["_lm_cursor"]
                        )
                        info = migrator._session_info_for_row(row, table["columns"])
                        source_key = _source_key(
                            name,
                            stable,
                            row.get("doc_id"),
                            info.original_session_id,
                            row.get(table["content_column"]),
                        )
                        key = _digest(
                            (
                                source_key,
                                info.scope,
                                info.target,
                                info.canonical_platform,
                            )
                        )
                        keyed.append((key, _digest(row), row, source_key))
                    seen = _known(store, [k for k, _, _, _ in keyed])
                    entries = []
                    for key, version, row, source_key in keyed:
                        if limit > 0 and totals["processed"] >= limit:
                            break
                        totals["scanned"] += 1
                        if key in seen or source_key in legacy:
                            totals["skipped"] += 1
                            totals["changed"] += key in seen and seen[key] != version
                            continue
                        totals["processed"] += 1
                        record, role = migrator._row_to_record_with_state(
                            row,
                            table["columns"],
                            name,
                            batch["id"],
                            default_review_status,
                            binding_target=binding,
                            status_required=bool(table.get("has_status")),
                        )
                        state = role
                        if record:
                            record.metadata["source_schema_version"] = source_schema
                            record.metadata.setdefault(
                                "source_row_id", row["_lm_cursor"]
                            )
                            state = record.validity_status
                        entries.append((key, version, record, role, state))
                    if entries:
                        _commit_page(migrator, entries, batch, totals, cancelled)
                    if len(rows) < 256:
                        break
                reports.append(
                    {
                        "name": name,
                        "count": table["count"],
                        **{k: totals[k] - start[k] for k in totals},
                    }
                )
    finally:
        if totals["imported"] or totals["merged"]:
            migrator._invalidate_store_caches("livingmemory_import")
    return {
        **totals,
        "binding_target": batch["binding_target"],
        "source_path": str(path),
        "batch_id": batch["id"] if totals["processed"] else "",
        "remaining": max(0, source["importable_rows"] - totals["scanned"]),
        "import_limit": limit,
        "default_review_status": default_review_status,
        "importable_tables": reports,
        "skipped_tables": skipped,
        "strategy": "按来源行续传，保留归属和归档状态。重复记录不重新写入。",
        "fts_enabled": bool(store._fts_enabled),
        "fts_rebuilt": totals["imported"] + totals["merged"]
        if store._fts_enabled
        else 0,
    }
