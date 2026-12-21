"""Preview and apply a single person-card erasure against the same source snapshot."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

from .models import json_dumps, json_loads, utc_now
from .person_editor import (
    PersonTarget,
    available_targets,
    resolve_write_target,
    revision,
)


@dataclass
class _Plan:
    target: PersonTarget
    memories: list[str] = field(default_factory=list)
    unlink: list[str] = field(default_factory=list)
    timeline: list[str] = field(default_factory=list)
    images: list[str] = field(default_factory=list)
    logs: list[str] = field(default_factory=list)
    shared_sources: int = 0
    uncertain: int = 0
    shared_profile: bool = False
    shared_weight: bool = False
    version: str = ""

    def preview(self):
        return {
            "version": self.version,
            "memories": len(self.memories),
            "unlink": len(self.unlink),
            "timeline": len(self.timeline),
            "images": len(self.images),
            "logs": len(self.logs),
            "shared_sources": self.shared_sources,
            "uncertain": self.uncertain,
            "keep_profile": self.shared_profile,
            "keep_weight": self.shared_weight,
        }


def _snapshot(store, target: PersonTarget) -> _Plan:
    """Called under the store lock. The public preview contains counts and a digest only."""
    plan = _Plan(target)
    conn = store._conn
    digest = hashlib.sha256(revision(conn, target).encode())
    uid = target.user_id
    identity = conn.execute(
        "SELECT display_name,aliases,profile,updated_at FROM identities WHERE entity_kind='user' AND entity_id=? AND platform=?",
        (uid, target.platform),
    ).fetchone()
    digest.update(json_dumps(tuple(identity) if identity else None).encode())
    targets = available_targets(conn, uid)
    plan.shared_profile = any(
        t != target and t.platform == target.platform for t in targets
    )
    plan.shared_weight = any(
        t != target
        and t.weight_platform == target.weight_platform
        and t.bot_id == target.bot_id
        and (not target.persona_id or t.persona_id == target.persona_id)
        for t in targets
    )
    where, params = target.memory_filter()
    for row in conn.execute(
        f"""SELECT m.id,m.subject_kind,m.subject_id,m.object_kind,m.object_id,m.updated_at,
                   m.content,m.metadata,m.lifecycle,m.validity_status,
                   EXISTS(SELECT 1 FROM memory_person_links other WHERE other.memory_id=m.id AND other.user_id!=?) AS shared
            FROM memories m WHERE {where} AND
                ((m.subject_kind='user' AND m.subject_id=?) OR EXISTS(
                    SELECT 1 FROM memory_person_links l WHERE l.user_id=? AND l.memory_id=m.id)
                OR EXISTS(SELECT 1 FROM person_memory_actions a WHERE a.user_id=? AND a.memory_id=m.id))
            ORDER BY m.id""",
        [uid, *params, uid, uid, uid],
    ):
        digest.update(json_dumps(tuple(row)).encode())
        own = row["subject_kind"] == "user" and row["subject_id"] == uid
        other = row["object_kind"] == "user" and row["object_id"] not in ("", uid)
        if own and not row["shared"] and not other:
            plan.memories.append(row["id"])
        else:
            plan.unlink.append(row["id"])

    candidates = set()
    for row in conn.execute(
        """SELECT id,session_id,subject_id,object_id,metadata,content,occurred_at,event_type FROM timeline
           WHERE bot_id=? AND scope=? AND (subject_id=? OR object_id=?) ORDER BY id""",
        (target.bot_id, target.scope, uid, uid),
    ):
        meta = json_loads(row["metadata"], {})
        if not isinstance(meta, dict):
            plan.uncertain += 1
            continue
        group = meta.get("source_group_id") or meta.get("group_id") or ""
        if not meta.get("platform") or (target.scope == "group" and not group):
            plan.uncertain += 1
            continue
        if (meta["platform"], group, meta.get("persona_id") or "") != (
            target.platform,
            target.group_id,
            target.persona_id,
        ):
            continue
        own = row["subject_id"] == uid or (
            target.scope == "private" and row["object_id"] == uid
        )
        if not own or meta.get("participant_user_id") not in (uid, "", None):
            plan.uncertain += 1
            continue
        candidates.add(row["id"])
        digest.update(json_dumps(tuple(row)).encode())
    protected = store._protected_timeline_ids_sync(candidates, set(plan.memories))
    plan.shared_sources = len(protected)
    plan.timeline = sorted(candidates - protected)

    for row in conn.execute(
        """SELECT id,session_id,content_sha256,last_seen_at,linked_memory_ids_json FROM memory_image_assets
           WHERE user_id=? AND owner_bot_id=? AND persona_id=? AND scope=? AND group_id=? ORDER BY id""",
        (uid, target.bot_id, target.persona_id, target.scope, target.group_id),
    ):
        linked = json_loads(row["linked_memory_ids_json"], None)
        if (
            not row["session_id"].startswith(target.platform + ":")
            or not isinstance(linked, list)
            or any(mid not in plan.memories for mid in linked)
        ):
            plan.uncertain += 1
            continue
        plan.images.append(row["id"])
        digest.update(json_dumps(tuple(row)).encode())
    for row in conn.execute(
        """SELECT id,retrieval_info,selected_memory_ids,created_at FROM injection_logs
           WHERE user_id=? AND bot_id=? AND scope=? ORDER BY id""",
        (uid, target.bot_id, target.scope),
    ):
        info = json_loads(row["retrieval_info"], {})
        actor = info.get("account") if isinstance(info, dict) else None
        if not isinstance(actor, dict):
            plan.uncertain += 1
            continue
        if actor == {
            "platform": target.platform,
            "persona_id": target.persona_id,
            "group_id": target.group_id,
        }:
            plan.logs.append(row["id"])
            digest.update(json_dumps(tuple(row)).encode())
    digest.update(
        json_dumps(
            [plan.preview(), plan.timeline, plan.logs, plan.images, plan.unlink]
        ).encode()
    )
    plan.version = digest.hexdigest()
    return plan


def preview(store, target: PersonTarget, expected: str):
    with store._lock:
        if not expected or revision(store._conn, target) != expected:
            raise ValueError("资料已变化，请刷新人物卡。")
        return _snapshot(store, target).preview()


def apply(store, user_id, platform, bot_id, scope_key, expected):
    """Never expand an empty or stale target. Revalidate and apply under one write lock."""
    if not scope_key or not expected:
        raise ValueError("请先查看本次擦除范围。")
    with store._lock, store._transaction_sync():
        target = resolve_write_target(store, user_id, platform, bot_id, scope_key)
        plan = _snapshot(store, target)
        if expected != plan.version:
            raise ValueError("记录已变化，请重新预览。")
        conn = store._conn
        deleted = store._delete_memory_cascade_sync(plan.memories)
        deleted["memory_correction_receipts"] = store._scrub_correction_receipts_sync(
            plan.memories
        )
        store._delete_many_by_ids("timeline", "id", plan.timeline, deleted)
        store._delete_many_by_ids("memory_image_assets", "id", plan.images, deleted)
        store._delete_many_by_ids("injection_logs", "id", plan.logs, deleted)
        now = utc_now()
        for mid in plan.unlink:
            conn.execute(
                """INSERT OR IGNORE INTO memory_person_link_suppressions(memory_id,user_id,bot_id,reason,created_at)
                   VALUES(?,?,?,'person_erased',?)""",
                (mid, store._erased_person_link_key(mid, user_id), target.bot_id, now),
            )
            conn.execute(
                "DELETE FROM memory_person_links WHERE memory_id=? AND user_id=?",
                (mid, user_id),
            )
            conn.execute(
                "DELETE FROM memory_person_link_suppressions WHERE memory_id=? AND user_id=?",
                (mid, user_id),
            )
        conn.execute("DELETE FROM person_memory_actions WHERE user_id=? AND scope_key=?", (user_id, scope_key))
        deleted["identity_relations"] = conn.execute(
            """DELETE FROM identity_relations WHERE entity_kind='user' AND platform=? AND entity_id=?
               AND owner_bot_id=? AND persona_id=? AND scope=? AND group_id=?""",
            target.identity,
        ).rowcount
        if not plan.shared_weight:
            conn.execute(
                "DELETE FROM person_weight_overrides WHERE platform=? AND bot_id=? AND persona_id=? AND user_id=?",
                (target.weight_platform, target.bot_id, target.persona_id, user_id),
            )
        if not any(
            t.weight_platform == target.weight_platform and t != target
            for t in available_targets(conn, user_id, target.bot_id)
            if t.scope
        ):
            conn.execute(
                "DELETE FROM person_weights WHERE bot_id=? AND platform=? AND user_id=?",
                (target.bot_id, target.weight_platform, user_id),
            )
        if not plan.shared_profile:
            deleted["identities"] = conn.execute(
                "DELETE FROM identities WHERE entity_kind='user' AND entity_id=? AND platform=?",
                (user_id, target.platform),
            ).rowcount
        store._embedding_candidate_cache.clear()
        store._embedding_candidate_cache_revision = ""
    store._notify_core_memory_mutation_sync(reason="erase_person_data")
    store.invalidate_registered_caches(reason="erase_person_data")
    return {"ok": True, "deleted": deleted, "impact": plan.preview()}
