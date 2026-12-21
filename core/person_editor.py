"""Exact, versioned targets for administrative person-card operations."""

from __future__ import annotations

import hashlib
import sqlite3
from dataclasses import asdict, dataclass
from typing import Any

from .models import clean_text, json_dumps, json_loads, utc_now
from .person_weight import BAND_LABELS, band_of, clamp_weight
from .scope_envelope import normalize_platform_family
from .sensitive_data import redact_sensitive_text


@dataclass(frozen=True, slots=True)
class PersonTarget:
    user_id: str
    platform: str
    bot_id: str
    persona_id: str
    scope: str
    group_id: str

    @property
    def key(self) -> str:
        return hashlib.sha256(json_dumps(asdict(self)).encode()).hexdigest()[:32]

    @property
    def weight_platform(self) -> str:
        return normalize_platform_family(self.platform)

    def public(self) -> dict[str, str]:
        return {**asdict(self), "key": self.key}

    @property
    def identity(self) -> tuple[str, ...]:
        return (
            self.platform,
            self.user_id,
            self.bot_id,
            self.persona_id,
            self.scope,
            self.group_id,
        )

    def memory_filter(self, alias: str = "m") -> tuple[str, list[str]]:
        prefix = alias + "." if alias else ""
        return (
            f"{prefix}platform=? AND {prefix}owner_bot_id=? AND {prefix}scope=? AND {prefix}group_id=? "
            f"AND COALESCE(CASE WHEN json_valid({prefix}metadata) THEN "
            f"json_extract({prefix}metadata, '$.persona_id') END,'')=?",
            [self.platform, self.bot_id, self.scope, self.group_id, self.persona_id],
        )


def available_targets(
    conn: sqlite3.Connection, user_id: str, bot: str | None = None
) -> list[PersonTarget]:
    """Keep the clicked account even when the overview combines platform names."""
    result = set()
    for platform, owner, persona, scope, group in conn.execute(
        """SELECT DISTINCT m.platform, m.owner_bot_id,
                   COALESCE(CASE WHEN json_valid(m.metadata) THEN json_extract(m.metadata, '$.persona_id') END,''),
                   m.scope, m.group_id
            FROM (SELECT memory_id FROM memory_person_links WHERE user_id=?
                  UNION SELECT memory_id FROM person_memory_actions WHERE user_id=?) l
            JOIN memories m ON m.id=l.memory_id
            WHERE (? IS NULL OR m.owner_bot_id=?)""",
        (user_id, user_id, bot, bot),
    ):
        result.add(PersonTarget(user_id, platform, owner, persona, scope, group))
    for platform, owner in conn.execute(
        "SELECT platform, bot_id FROM person_weights WHERE user_id=? AND (? IS NULL OR bot_id=?)",
        (user_id, bot, bot),
    ):
        if not any(
            t.bot_id == owner
            and normalize_platform_family(t.platform)
            == normalize_platform_family(platform)
            for t in result
        ):
            result.add(PersonTarget(user_id, platform, owner, "", "", ""))
    return sorted(result, key=lambda t: t.identity)


def resolve_target(
    targets: list[PersonTarget],
    key: str,
    platform: str = "",
) -> PersonTarget | None:
    matches = [
        t
        for t in targets
        if (not key or t.key == key) and (not platform or t.platform == platform)
    ]
    return matches[0] if len(matches) == 1 else None


def resolve_write_target(
    store, user_id: str, platform: str, bot_id: str, key: str
) -> PersonTarget:
    filtered, bot = store._normalize_person_bot_filter(bot_id)
    with store._lock:
        targets = available_targets(store._conn, user_id, bot if filtered else None)
        target = resolve_target(targets, key, platform)
    if not target:
        raise ValueError("请选择具体的平台、机器人和角色，再执行此操作。")
    return target


def _relation(conn: sqlite3.Connection, target: PersonTarget) -> dict[str, Any]:
    row = conn.execute(
        """SELECT relation_label,relation_address,relation_note,relation_source,relation_seen_at
           FROM identity_relations WHERE entity_kind='user' AND platform=? AND entity_id=? AND owner_bot_id=?
             AND persona_id=? AND scope=? AND group_id=?""",
        target.identity,
    ).fetchone()
    return dict(row) if row else {}


def weight_override(
    conn: sqlite3.Connection, platform: str, bot: str, persona: str, uid: str
) -> int | None:
    if not persona:
        return None
    row = conn.execute(
        "SELECT weight FROM person_weight_overrides WHERE platform=? AND bot_id=? AND persona_id=? AND user_id=?",
        (platform, bot, persona, uid),
    ).fetchone()
    return int(row[0]) if row is not None else None


def with_override(
    base: dict[str, Any], weight: int | None, *, named_role: bool = False
) -> dict[str, Any]:
    manual = weight is not None
    if not manual:
        if not named_role or base.get("source") != "user":
            return base
        weight = clamp_weight(round(float(base.get("base") or 0)))
    band = band_of(weight)
    return {
        **base,
        "weight": weight,
        "source": "user" if manual else "auto",
        "band": band,
        "band_label": BAND_LABELS[band],
        "correction": weight - round(float(base.get("base") or 0)),
    }


def set_role_weight(
    conn: sqlite3.Connection,
    platform: str,
    bot: str,
    persona: str,
    uid: str,
    weight: int | None,
):
    keys = (platform, bot, persona, uid)
    if weight is None:
        conn.execute(
            "DELETE FROM person_weight_overrides WHERE platform=? AND bot_id=? AND persona_id=? AND user_id=?",
            keys,
        )
    else:
        conn.execute(
            """INSERT INTO person_weight_overrides(platform,bot_id,persona_id,user_id,weight)
               VALUES (?,?,?,?,?) ON CONFLICT(platform,bot_id,persona_id,user_id)
               DO UPDATE SET weight=excluded.weight""",
            (*keys, clamp_weight(weight)),
        )


def revision(conn: sqlite3.Connection, target: PersonTarget) -> str:
    row = conn.execute(
        "SELECT weight,correction,source,updated_at FROM person_weights WHERE platform=? AND bot_id=? AND user_id=?",
        (target.weight_platform, target.bot_id, target.user_id),
    ).fetchone()
    fields = (
        target.key,
        dict(row) if row else {},
        _relation(conn, target),
        weight_override(
            conn,
            target.weight_platform,
            target.bot_id,
            target.persona_id,
            target.user_id,
        ),
    )
    return hashlib.sha256(json_dumps(fields).encode()).hexdigest()


def project(store, target: PersonTarget, detail: dict[str, Any]) -> None:
    conn = store._conn
    row = conn.execute(
        "SELECT * FROM person_weights WHERE platform=? AND bot_id=? AND user_id=?",
        (target.weight_platform, target.bot_id, target.user_id),
    ).fetchone()
    detail["weight"] = (
        store._person_weight_to_dict(dict(row))
        if row
        else store._empty_person_weight(target.user_id)
    )
    detail.update(selected_scope=target.public(), revision=revision(conn, target))
    if target.scope == "group" or target.persona_id:
        detail["profile"] = {
            k: v for k, v in detail["profile"].items() if not k.startswith("relation_")
        }
    detail["profile"].update(_relation(conn, target))
    detail["weight"] = with_override(
        detail["weight"],
        weight_override(
            conn,
            target.weight_platform,
            target.bot_id,
            target.persona_id,
            target.user_id,
        ),
        named_role=bool(target.persona_id),
    )


def edit_target(
    store,
    target: PersonTarget,
    expected: str,
    fields: dict[str, str],
    weight: int | None,
    edit_weight: bool,
):
    """Commit profile and manual weight together, preserving all absent inputs."""
    conn = store._conn
    with store._lock, store._transaction_sync():
        if target not in available_targets(conn, target.user_id, target.bot_id):
            raise ValueError("目标已经变化，请重新打开人物卡。")
        if expected and expected != revision(conn, target):
            raise ValueError("资料已在其他窗口更新，请刷新后重试。")
        changed = False
        if fields:
            current = _relation(conn, target)
            if not current and not target.persona_id and target.scope != "group":
                row = conn.execute(
                    "SELECT profile FROM identities WHERE entity_kind='user' AND entity_id=? AND platform=?",
                    (target.user_id, target.platform),
                ).fetchone()
                current = json_loads(row[0], {}) if row else {}
            updated = {**current, **fields}
            changed = current.get("relation_source") != "user" or any(
                current.get(k) != v for k, v in fields.items()
            )
            if changed:
                now = utc_now()
                conn.execute(
                    """INSERT INTO identity_relations(
                           platform,entity_kind,entity_id,owner_bot_id,persona_id,scope,group_id,
                           relation_label,relation_address,relation_note,relation_source,relation_seen_at,updated_at)
                       VALUES(?,'user',?,?,?,?,?,?,?,?,'user',?,?)
                       ON CONFLICT(platform,entity_kind,entity_id,owner_bot_id,persona_id,scope,group_id)
                       DO UPDATE SET relation_label=excluded.relation_label,relation_address=excluded.relation_address,
                           relation_note=excluded.relation_note,relation_source='user',relation_seen_at=excluded.relation_seen_at,
                           updated_at=excluded.updated_at""",
                    (
                        *target.identity,
                        *(
                            clean_text(redact_sensitive_text(updated.get(key, "")), 120)
                            for key in (
                                "relation_label",
                                "relation_address",
                                "relation_note",
                            )
                        ),
                        now,
                        now,
                    ),
                )
        if edit_weight:
            if target.persona_id:
                set_role_weight(
                    conn,
                    target.weight_platform,
                    target.bot_id,
                    target.persona_id,
                    target.user_id,
                    weight,
                )
            else:
                store._write_manual_weight_locked(
                    target.user_id, target.weight_platform, target.bot_id, weight, 0
                )
    store.invalidate_registered_caches(reason="person_settings")
    return changed
