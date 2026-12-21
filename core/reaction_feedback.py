"""Bind optional background feedback to one submitted reply and its current memory revisions."""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import Any

from .memory_revision import memory_ref
from .models import MemoryRecord, SessionContext, json_dumps
from .scope_envelope import ScopeEnvelope, is_active_validity


def _reply_version(row):
    keys = (
        "id",
        "event_type",
        "message_id",
        "scope",
        "session_id",
        "bot_id",
        "subject_id",
        "content",
        "metadata",
        "checkpoint_discarded_at",
    )
    return hashlib.sha256(json_dumps([row[k] for k in keys]).encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class FeedbackTarget:
    memory_version: str
    reply_version: str
    acl_revision: str
    current: Any

    def matches(self, conn, record, source_id):
        if not self.current():
            return False
        reply = conn.execute(
            "SELECT * FROM timeline WHERE id=?", (source_id,)
        ).fetchone()
        acl = conn.execute(
            "SELECT revision FROM acl_revision WHERE singleton=1"
        ).fetchone()
        return bool(
            reply
            and not reply["checkpoint_discarded_at"]
            and _reply_version(reply) == self.reply_version
            and acl
            and str(acl[0]) == self.acl_revision
            and memory_ref(MemoryRecord.from_row(record))["version"]
            == self.memory_version
        )


def _snapshot(store, ctx, source_id, ids):
    with store._read_conn_sync() as conn:
        row = conn.execute("SELECT * FROM timeline WHERE id=?", (source_id,)).fetchone()
        if (
            not row
            or row["session_id"] != ctx.session_id
            or row["scope"] != ctx.scope
            or row["bot_id"] != ctx.bot_id
            or row["event_type"] != "bot_response"
            or row["subject_id"] != ctx.bot_id
            or row["checkpoint_discarded_at"]
        ):
            return None
        acl = conn.execute(
            "SELECT revision FROM acl_revision WHERE singleton=1"
        ).fetchone()
        if not acl:
            return None
        marks = ",".join("?" for _ in ids)
        records = {}
        envelope = ScopeEnvelope.from_context(ctx)
        for item in conn.execute(f"SELECT * FROM memories WHERE id IN ({marks})", ids):
            if (
                item["review_status"] in {"pending", "rejected"}
                or item["visibility"] == "internal"
                or item["sensitivity"] == "restricted"
                or item["session_id"] not in ("", ctx.session_id)
                or not ScopeEnvelope.from_row(item).is_same_bot_and_persona(envelope)
                or not is_active_validity(
                    item["validity_status"], item["lifecycle"], item["valid_to"]
                )
                or any(
                    item[f"{side}_kind"] == "user" and item[f"{side}_id"] != ctx.user_id
                    for side in ("subject", "object")
                )
            ):
                continue
            rec = MemoryRecord.from_row(item)
            records[rec.id] = rec
        return dict(row), str(acl[0]), records


def schedule(
    service: Any,
    ctx: SessionContext,
    source_id: str,
    ids: list[str],
    local_reaction: str,
):
    if not ctx.user_id or not ctx.message_id or not ids or not source_id:
        return
    key = (
        ctx.session_id,
        ctx.bot_id,
        ctx.persona_id,
        ctx.user_id,
        ctx.message_id,
        source_id,
        tuple(ids),
    )
    recent = service.__dict__.setdefault("_reaction_checks", OrderedDict())
    active = service.__dict__.setdefault("_reaction_check_active", set())
    if key in recent or key in active or len(active) >= 3:
        return
    context = replace(ctx)
    reset = service._window_reset_wall_ts_for_session(ctx.session_id)
    active.add(key)

    async def run():
        if not service._scope_feature_enabled(context, "recall"):
            return
        snapshot = await service._run_store_sync(
            _snapshot, service.store, context, source_id, ids[:8]
        )
        if not snapshot:
            return
        reply, acl, records = snapshot
        actual = service._delivered_feedback_ids(context, reply)
        candidates = [mid for mid in ids if mid in actual and mid in records]
        if not candidates:
            return
        def current():
            return (
                service._window_reset_wall_ts_for_session(context.session_id) == reset
                and not service._is_recently_withdrawn_message(
                    context.session_id, context.message_id
                )
                and not service._is_recently_withdrawn_message(
                    context.session_id, reply["message_id"]
                )
                and service._scope_feature_enabled(context, "capture")
                and service._scope_feature_enabled(context, "recall")
                and not service._closing
            )

        proofs = {
            mid: FeedbackTarget(
                memory_ref(records[mid])["version"], _reply_version(reply), acl, current
            )
            for mid in candidates
        }

        if not current():
            return
        reaction = local_reaction
        if not reaction:
            gates = service._write_gates()
            if not await gates.has_fast_decision_provider(service.context):
                return
            verdict = await gates.classify_memory_reaction(
                context=service.context,
                engine=service._write_gate_engine(),
                text=context.message_text,
                recalled_snippets=[
                    records[mid].content[:180] for mid in candidates[:3]
                ],
            )
            reaction = verdict.reaction
        if reaction and current():
            await service._commit_user_reaction(
                context, candidates, source_id, reaction, proofs=proofs, current=current
            )

    task = service._spawn_background(run(), label="memory-feedback")
    if task is None:
        active.discard(key)
        return
    task.add_done_callback(lambda _: active.discard(key))
    recent[key] = None
    while len(recent) > 128:
        recent.popitem(last=False)
