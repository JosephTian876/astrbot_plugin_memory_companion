"""Reversible per-person memory actions, separate from permanent erasure."""

from __future__ import annotations

import hashlib

from .models import json_dumps, json_loads, utc_now
from .person_editor import resolve_write_target, revision


def memory_version(row):
    keys = (
        "id",
        "updated_at",
        "content",
        "metadata",
        "lifecycle",
        "validity_status",
        "review_status",
        "durability",
    )
    return hashlib.sha256(json_dumps([row[k] for k in keys]).encode()).hexdigest()


def actions(conn, target):
    where, params = target.memory_filter()
    rows = conn.execute(
        f"""SELECT m.id,m.content,m.updated_at,m.metadata,m.lifecycle,m.validity_status,m.review_status,m.durability,
                   a.action,a.version,a.created_at
            FROM person_memory_actions a JOIN memories m ON a.memory_id=m.id
            WHERE a.user_id=? AND a.scope_key=? AND {where}
            ORDER BY a.created_at DESC,m.id""",
        [target.user_id, target.key, *params],
    )
    return [
        {
            "id": r["id"],
            "action": r["action"],
            "version": r["version"],
            "created_at": r["created_at"],
        }
        for r in rows
        if memory_version(r) == r["version"]
    ]


def _restore_link(store, row, target):
    conn = store._conn
    uid, mid = target.user_id, row["id"]
    removed = conn.execute(
        "DELETE FROM memory_person_link_suppressions WHERE memory_id=? AND user_id=? AND bot_id=? AND reason='panel_unlink'",
        (mid, uid, target.bot_id),
    ).rowcount
    if (
        not removed
        or conn.execute(
            "SELECT 1 FROM memory_person_link_suppressions WHERE memory_id=? AND user_id IN (?,?)",
            (mid, uid, store._erased_person_link_key(mid, uid)),
        ).fetchone()
    ):
        raise ValueError("关联的可用范围已经变化。")
    common, specs = store._extract_memory_person_link_specs_in_tx_sync(row)
    links = [
        (
            mid,
            uid,
            target.bot_id,
            target.platform,
            target.scope,
            target.group_id,
            role,
            excerpt,
            common["occurred_at"],
            common["created_at"],
            common["updated_at"],
        )
        for user, role, excerpt in specs
        if user == uid
    ]
    if not links:
        raise ValueError("原文已变化，无法确认关联。")
    conn.executemany(
        """INSERT INTO memory_person_links(memory_id,user_id,bot_id,platform,scope,group_id,link_role,
            fact_excerpt,occurred_at,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
        links,
    )


def change(
    store, user_id, platform, bot_id, scope_key, expected, memory_id, version, action
):
    if (
        not scope_key
        or not expected
        or not version
        or action not in {"soften", "archive", "unlink", "undo"}
    ):
        raise ValueError("请重新打开当前人物卡。")
    with store._lock, store._transaction_sync():
        conn = store._conn
        target = resolve_write_target(store, user_id, platform, bot_id, scope_key)
        where, params = target.memory_filter()
        row = conn.execute(
            f"SELECT m.* FROM memories m WHERE m.id=? AND {where}", [memory_id, *params]
        ).fetchone()
        if (
            not row
            or memory_version(row) != version
            or revision(conn, target) != expected
        ):
            raise ValueError("这条记忆或所属资料已有变化，请刷新。")
        now = utc_now()
        pair = (memory_id, user_id)
        private = (
            row["scope"] == "private"
            and row["subject_kind"] == "user"
            and row["subject_id"] == user_id
        )
        linked = conn.execute(
            "SELECT 1 FROM memory_person_links WHERE memory_id=? AND user_id=?", pair
        ).fetchone()
        if action == "undo":
            saved = conn.execute(
                "SELECT * FROM person_memory_actions WHERE memory_id=? AND user_id=? AND scope_key=? AND version=?",
                (*pair, scope_key, version),
            ).fetchone()
            if not saved:
                raise ValueError("已撤销，或记录不再可用。")
            if saved["action"] == "unlink":
                _restore_link(store, row, target)
            else:
                if not private or not linked:
                    raise ValueError("所属资料已变化。")
                old = json_loads(saved["before_json"], {})
                conn.execute(
                    "UPDATE memories SET lifecycle=?,validity_status=?,durability=?,updated_at=? WHERE id=?",
                    (
                        old["lifecycle"],
                        old["validity_status"],
                        old["durability"],
                        now,
                        memory_id,
                    ),
                )
            conn.execute(
                "DELETE FROM person_memory_actions WHERE memory_id=? AND user_id=?",
                pair,
            )
        else:
            if (
                not linked
                or row["lifecycle"] == "archived"
                or row["validity_status"]
                in {"archived", "deleted", "superseded", "quarantined"}
            ):
                raise ValueError("无法修改已失效或不属于当前人物的记录。")
            if action == "unlink":
                if private:
                    raise ValueError("本人私聊可选择归档。")
                conn.execute(
                    "DELETE FROM memory_person_links WHERE memory_id=? AND user_id=?",
                    pair,
                )
                conn.execute(
                    """INSERT INTO memory_person_link_suppressions(memory_id,user_id,bot_id,reason,created_at)
                       VALUES(?,?,?,'panel_unlink',?)""",
                    (*pair, target.bot_id, now),
                )
            else:
                if (
                    not private
                    or conn.execute(
                        "SELECT 1 FROM memory_person_links WHERE memory_id=? AND user_id!=?",
                        pair,
                    ).fetchone()
                ):
                    raise ValueError("共享记录只能解除本人的关联。")
                if action == "archive":
                    conn.execute(
                        "UPDATE memories SET lifecycle='archived',validity_status='archived',updated_at=? WHERE id=?",
                        (now, memory_id),
                    )
                else:
                    conn.execute(
                        "UPDATE memories SET durability='short',updated_at=? WHERE id=?",
                        (now, memory_id),
                    )
            before = {k: row[k] for k in ("lifecycle", "validity_status", "durability")}
            after = conn.execute(
                "SELECT * FROM memories WHERE id=?", (memory_id,)
            ).fetchone()
            conn.execute(
                """INSERT INTO person_memory_actions(memory_id,user_id,scope_key,version,action,before_json,created_at)
                   VALUES(?,?,?,?,?,?,?) ON CONFLICT(memory_id,user_id) DO UPDATE SET
                   scope_key=excluded.scope_key,version=excluded.version,action=excluded.action,
                   before_json=excluded.before_json,created_at=excluded.created_at""",
                (
                    *pair,
                    scope_key,
                    memory_version(after),
                    action,
                    json_dumps(before),
                    now,
                ),
            )
        if private:
            store._upsert_memory_fts_row(
                conn.execute(
                    "SELECT * FROM memories WHERE id=?", (memory_id,)
                ).fetchone()
            )
            store._embedding_candidate_cache.clear()
            store._embedding_candidate_cache_revision = ""
    if private and store._row_is_core_memory(row):
        store._notify_core_memory_mutation_sync(
            reason="person_memory", memory_id=memory_id if action == "archive" else ""
        )
    store.invalidate_registered_caches(reason="person_memory")
    return {
        "ok": True,
        "mode": "unlinked" if action == "unlink" else action,
        "memory_id": memory_id,
        "suppressed": action == "unlink",
    }
