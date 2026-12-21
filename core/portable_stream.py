"""Bounded JSONL export, manifest-last publication and verified replay.

Small archives stay one JSONL file. A multipart archive is opened through
its JSONL manifest. Part names are derived locally, never read from metadata.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .models import MemoryRecord
from .sensitive_data import redact_sensitive_value


TABLES = {
    "timeline": "timeline",
    "memory": "memories",
    "identity": "identities",
    "relationship": "relationship_edges",
    "acl_rule": "memory_acl_rules",
    "acl_policy": "memory_acl_policies",
    "person_weight": "person_weights",
    "role_weight": "person_weight_overrides",
    "identity_relation": "identity_relations",
    "link_suppression": "memory_person_link_suppressions",
}


def _part(path, n):
    return path.with_name(f"{path.stem}.part-{n:05d}.jsonl")


def _line(data):
    return (
        json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        + "\n"
    ).encode()


class Writer:
    """Stage each volume privately and publish the manifest only after all parts."""

    def __init__(self, root, format_id, version, limit, record_limit):
        self.root = root
        self.limit = limit
        self.record_limit = record_limit
        self.header = {
            "record_type": "header",
            "format": format_id,
            "version": version,
            "plugin": "astrbot_plugin_memory_companion",
            "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "encoding": "utf-8",
            "excluded": ["memory_embeddings", "injection_logs", "provider_credentials"],
        }
        self.counts = Counter()
        self.parts = []
        self.file = None
        self.digest = hashlib.sha256()
        self.records = 0

    def __enter__(self):
        self.root.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(prefix=".portable-", dir=self.root)
        name = datetime.now(timezone.utc).strftime("memory-companion-%Y%m%d-%H%M%S-%f")
        self.path = self.root / f"{name}-{os.urandom(4).hex()}.jsonl"
        self.staged = Path(self.tmp.name) / self.path.name
        return self

    def __exit__(self, *args):
        if self.file:
            self.file.close()
        self.tmp.cleanup()

    def _seal(self):
        if self.file is None:
            return
        self.file.flush()
        os.fsync(self.file.fileno())
        self.parts.append(
            {
                "bytes": self.file.tell(),
                "records": self.records,
                "sha256": self.digest.hexdigest(),
            }
        )
        self.file.close()
        self.file = None
        self.digest = hashlib.sha256()
        self.records = 0

    def append(self, kind, data):
        line = _line({"record_type": kind, "data": data})
        if len(line) > self.limit:
            raise ValueError(f"{kind} 单条记录超出分卷容量，已停止导出。")
        if self.file and (
            self.file.tell() + len(line) > self.limit
            or self.records >= self.record_limit
        ):
            self._seal()
        if not self.file:
            self.file = _part(self.staged, len(self.parts) + 1).open("xb")
        self.file.write(line)
        self.digest.update(line)
        self.records += 1
        self.counts[kind] += 1

    def snapshot(self, archive):
        with archive.store._read_conn_sync() as conn:
            owns_tx = not conn.in_transaction
            if owns_tx:
                conn.execute("BEGIN")
            try:
                for kind, table in TABLES.items():
                    where = (
                        " WHERE COALESCE(checkpoint_discarded_at,'')=''"
                        if kind == "timeline"
                        else ""
                    )
                    for row in conn.execute(
                        f"SELECT * FROM {table}{where} ORDER BY rowid"
                    ):
                        if kind == "memory":
                            data = archive._memory_payload(MemoryRecord.from_row_light(row))
                        else:
                            data = archive._normalized_row(dict(row))
                        self.append(kind, data)
            finally:
                if owns_tx:
                    conn.rollback()
        return self.finish()

    def finish(self):
        self._seal()
        self.header["counts"] = {kind: self.counts[kind] for kind in TABLES}
        inline = len(self.parts) <= 1
        if self.parts and inline:
            self.header["sha256"] = self.parts[0]["sha256"]
            inline = len(_line(self.header)) + self.parts[0]["bytes"] <= self.limit
        if not inline:
            self.header.pop("sha256", None)
            self.header["parts"] = self.parts
        header = _line(self.header)
        if len(header) > self.limit:
            raise ValueError("分卷清单过大，已停止导出。")
        with self.staged.open("xb") as dest:
            dest.write(header)
            if inline and self.parts:
                with _part(self.staged, 1).open("rb") as body:
                    shutil.copyfileobj(body, dest, 1024 * 1024)
            dest.flush()
            os.fsync(dest.fileno())
        published = []
        try:
            if not inline:
                for n in range(1, len(self.parts) + 1):
                    part = _part(self.path, n)
                    os.replace(_part(self.staged, n), part)
                    published.append(part)
            os.replace(self.staged, self.path)
        except BaseException:
            for part in published:
                part.unlink(missing_ok=True)
            raise
        return {
            "path": str(self.path),
            "counts": self.header["counts"],
            "format": self.header["format"],
            "version": self.header["version"],
            "parts": len(published),
            "bytes": sum(item["bytes"] for item in self.parts) + len(header),
        }


def _parse(line, index):
    try:
        obj = json.loads(line)
    except (ValueError, UnicodeError) as exc:
        raise ValueError(f"invalid JSON on line {index}") from exc
    if not isinstance(obj, dict):
        raise ValueError(f"line {index} must be an object")
    return obj


def validate(path: Path, format_id, version, limit, record_limit, spool=None):
    """Stream every volume once. Only verified, private spool bytes are replayed."""
    if not path.is_file():
        raise ValueError("portable archive not found")
    if not 0 < path.stat().st_size <= limit:
        raise ValueError("portable archive must be between 1 byte and 64 MiB")
    counts = Counter()
    digest = hashlib.sha256()
    uncertain = 0

    def scan(handle, part=None):
        nonlocal uncertain
        h = hashlib.sha256()
        rows = size = 0
        for raw in handle:
            size += len(raw)
            if size > limit:
                raise ValueError("portable archive exceeds volume limit")
            h.update(raw)
            if not raw.strip():
                continue
            rows += 1
            if rows > record_limit:
                raise ValueError(
                    f"portable archive has more than {record_limit} records"
                )
            item = _parse(raw, rows + 1)
            kind = item.get("record_type")
            data = item.get("data")
            if kind not in TABLES or not isinstance(data, dict):
                raise ValueError(f"unsupported portable record on line {rows + 1}")
            if kind == "memory":
                if header.get("version") == version:
                    if not data.get("id") or not all(
                        k in data
                        for k in (
                            "owner_bot_id",
                            "validity_status",
                            "valid_from",
                            "valid_to",
                            "durability",
                            "sensitivity",
                        )
                    ):
                        raise ValueError(
                            f"memory is missing identity or lifecycle fields on line {rows + 1}"
                        )
                else:
                    uncertain += 1
            counts[kind] += 1
            digest.update(raw)
            if spool is not None:
                spool.write(raw if raw.endswith(b"\n") else raw + b"\n")
        if part is not None and part != {
            "bytes": size,
            "records": rows,
            "sha256": h.hexdigest(),
        }:
            raise ValueError("分卷内容与清单不符，请重新复制全部文件。")
        return h.hexdigest()

    with path.open("rb") as handle:
        line = next((line for line in handle if line.strip()), b"")
        if path.suffix.lower() == ".json" and b"QQChatExporter" in line:
            raise ValueError(
                "QQChatExporter 聊天记录 JSON 请在“历史聊天导入 → 文件导入”中选择。"
            )
        header = _parse(line, 1)
        if header.get("record_type") != "header" or header.get("format") != format_id:
            raise ValueError("unsupported portable archive header")
        if header.get("version") not in (1, version):
            raise ValueError("unsupported portable archive version")
        digest.update(_line(header["version"]))
        parts = header.get("parts")
        if parts is None:
            received = scan(handle)
            if header["version"] == version and counts and not header.get("sha256"):
                raise ValueError("档案缺少校验信息。")
            if header.get("sha256") and received != header["sha256"]:
                raise ValueError("档案校验失败，请检查文件是否完整。")
        else:
            if (
                header["version"] != version
                or not isinstance(parts, list)
                or not parts
                or any(s.strip() for s in handle)
            ):
                raise ValueError("invalid portable volume manifest")
            for n, part in enumerate(parts, 1):
                source = _part(path, n)
                if (
                    not isinstance(part, dict)
                    or not source.is_file()
                    or source.resolve() != source
                    or not 0 < source.stat().st_size <= limit
                ):
                    raise ValueError(
                        f"分卷 {n} 缺失或不可读。请将所有分卷放在清单所在目录。"
                    )
                with source.open("rb") as volume:
                    scan(volume, part)
    declared = header.get("counts", {})
    if not isinstance(declared, dict) or (
        header["version"] == version and set(counts) - set(declared)
    ):
        raise ValueError("invalid portable counts")
    for kind in set(TABLES).intersection(declared):
        try:
            expected = int(declared[kind])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"portable archive count for {kind} is invalid") from exc
        if counts[kind] != expected:
            raise ValueError(
                f"portable archive record count mismatch for {kind}: expected {expected}, got {counts[kind]}; archive may be truncated"
            )
    if spool is not None:
        spool.seek(0)
    return header, dict(counts), digest.hexdigest(), uncertain


def _restore_one(archive, record, batch_id, schemas, legacy):
    """Restore the original primary keys. Never merge or overwrite an existing row."""
    store = archive.store
    conn = store._conn
    kind = record["record_type"]
    supplied = redact_sensitive_value(record["data"])
    table = TABLES[kind]
    columns = schemas[kind]
    if kind == "memory":
        obj = archive._memory_record(supplied, batch_id)
        if legacy:
            # V1 omitted critical validity/ownership columns. Keep private and out of recall.
            obj.visibility = "internal"
            obj.review_status = "pending"
            obj.validity_status = "quarantined"
        values = obj.to_db()
        if not legacy:
            # Do not let legacy tier heuristics turn a real 'normal' back into 'pinned'.
            for field in (
                "durability",
                "sensitivity",
                "salience",
                "validity_status",
                "valid_from",
                "valid_to",
                "canonical_key",
                "content_fingerprint",
                "owner_bot_id",
            ):
                if field in supplied:
                    values[field] = supplied[field]
        if not obj.content:
            raise ValueError("记忆正文为空，已取消导入。")
    else:
        values = {k: v for k, v in supplied.items() if k in columns}
        if legacy:
            if kind in {"acl_rule", "acl_policy"}:
                # Pre-v2 files have no trustworthy scope snapshot. Never open a new route.
                return False
            if kind == "timeline":
                meta = supplied.get("metadata", {})
                if not isinstance(meta, dict) or not meta.get("owner_bot_id"):
                    return False
                values["bot_id"] = meta["owner_bot_id"]
            if kind == "relationship":
                values["visibility"] = "internal"
                values["review_status"] = "pending"
        for field in ("aliases", "metadata", "profile"):
            if field in values and isinstance(values[field], (dict, list)):
                values[field] = json.dumps(
                    values[field], ensure_ascii=False, separators=(",", ":")
                )
    if not values or ("id" in columns and not values.get("id")):
        raise ValueError(f"{kind} 缺少稳定编号，已取消导入。")
    # Both the table and column names come exclusively from our schema.
    names = [k for k in columns if k in values]
    statement = f"INSERT INTO {table} ({','.join(names)}) VALUES({','.join('?' for _ in names)}) ON CONFLICT DO NOTHING"
    if not conn.execute(statement, [values[k] for k in names]).rowcount:
        if kind in {"memory", "timeline"}:
            existing = conn.execute(
                f"SELECT * FROM {table} WHERE id=?", (values["id"],)
            ).fetchone()
            fields = (
                "scope",
                "session_id",
                "subject_id",
                "content",
                "bot_id" if kind == "timeline" else "owner_bot_id",
            )
            if not existing or any(existing[k] != values.get(k) for k in fields):
                raise ValueError(f"{kind} 来源编号冲突，未写入任何记录。")
        return False
    if kind == "memory":
        if values["review_status"] == "pending":
            store._upsert_review_sync(obj.id, "可移植档案待确认")
        row = conn.execute("SELECT * FROM memories WHERE id=?", (obj.id,)).fetchone()
        store._upsert_memory_fts_row(row)
        store._sync_memory_person_links_in_tx_sync(row)
    elif kind == "acl_policy":
        store._stage_acl_projection_sync(
            (values["window_scope"], values["window_id"]),
            tuple(
                store._normalize_acl_feature_override(values.get(k))
                for k in ("capture_enabled", "recall_enabled")
            ),
        )
    elif kind == "link_suppression":
        row = conn.execute(
            "SELECT * FROM memories WHERE id=?", (values["memory_id"],)
        ).fetchone()
        if row:
            store._sync_memory_person_links_in_tx_sync(row)
    return True


def import_snapshot(archive, path, limits, cancel, expected_digest=""):
    """Validate and replay the same bytes without holding the entire archive in RAM."""
    from .models import json_dumps, utc_now

    store = archive.store

    def check_cancel():
        if cancel.is_set() or store._is_closing():
            raise InterruptedError("导入已取消，未提交。")

    archive.data_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile(dir=archive.data_dir) as staging:
        header, counts, digest, uncertain = validate(path, *limits, spool=staging)
        if expected_digest and digest != expected_digest:
            raise ValueError("档案在预览后发生变化，请重新预览。")
        check_cancel()
        batch_id = f"portable_v{header['version']}_{digest}"
        result = {
            "path": str(path),
            "batch_id": batch_id,
            "errors": [],
            "needs_review": uncertain,
        }
        existing = "SELECT 1 FROM import_batches WHERE id=?"
        with store._read_conn_sync() as conn:
            if conn.execute(existing, (batch_id,)).fetchone():
                return {
                    **result,
                    "backup": "",
                    "imported": {},
                    "skipped": counts,
                    "already_imported": True,
                }
        backup = store.backup(
            f".before_portable_import.{os.urandom(4).hex()}",
            cancel_check=lambda: cancel.is_set() or store._is_closing(),
        )
        imported = Counter()
        skipped = Counter()
        with store._lock, store._transaction_sync():
            conn = store._conn
            if conn.execute(existing, (batch_id,)).fetchone():
                return {
                    **result,
                    "backup": str(backup),
                    "imported": {},
                    "skipped": counts,
                    "already_imported": True,
                }
            schemas = {
                kind: [r["name"] for r in conn.execute(f"PRAGMA table_info({table})")]
                for kind, table in TABLES.items()
            }
            for index, raw in enumerate(staging):
                if index % 64 == 0:
                    check_cancel()
                record = json.loads(raw)
                inserted = _restore_one(
                    archive, record, batch_id, schemas, header["version"] == 1
                )
                (imported if inserted else skipped)[record["record_type"]] += 1
            check_cancel()
            conn.execute(
                """INSERT INTO import_batches(id,source_plugin,source_path,mode,stats,created_at)
                   VALUES (?,?,?,?,?,?)""",
                (
                    batch_id,
                    "portable_jsonl",
                    str(path),
                    f"portable_v{header['version']}",
                    json_dumps(
                        {
                            "preview_counts": counts,
                            "imported": imported,
                            "skipped": skipped,
                        }
                    ),
                    utc_now(),
                ),
            )
        store.invalidate_registered_caches(reason="portable_import")
        store._notify_core_memory_mutation_sync(reason="portable_import")
        return {
            **result,
            "backup": str(backup),
            "imported": dict(imported),
            "skipped": dict(skipped),
        }
