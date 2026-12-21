"""One-use consent for a sender's own recent private message."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import secrets
import time
from typing import Any

from .identity import session_target_id
from .models import SessionContext, clean_text, json_dumps, json_loads
from .scope_envelope import normalize_persona_id


@dataclass
class _Grant:
    group: str
    source: str
    version: bytes
    token: str
    expires: float
    confirmed: bool = False


def _domain(ctx: SessionContext) -> tuple[str, ...]:
    return (ctx.session_id.partition(":")[0], ctx.platform, ctx.bot_id, normalize_persona_id(ctx.persona_id), ctx.user_id)


def _version(row: dict[str, Any]) -> bytes:
    fields = ("id", "session_id", "scope", "subject_id", "bot_id", "content", "metadata", "checkpoint_discarded_at")
    return hashlib.sha256(json_dumps([row.get(key) for key in fields]).encode()).digest()


class PrivateShares:
    """Ephemeral by design. A restart, timeout or changed target cancels consent."""

    def __init__(self):
        self._grants: OrderedDict[tuple[str, ...], _Grant] = OrderedDict()

    def prepare(self, ctx: SessionContext, group: str, row: dict[str, Any]) -> str:
        key = _domain(ctx)
        meta = json_loads(row.get("metadata"), {}) if isinstance(row.get("metadata"), str) else row.get("metadata")
        if not (
            ctx.scope == "private" and all(key) and group and row.get("scope") == "private"
            and row.get("session_id") == ctx.session_id and session_target_id(ctx.session_id, "private") == ctx.user_id
            and row.get("event_type") == "user_message" and row.get("subject_id") == ctx.user_id
            and row.get("bot_id") == ctx.bot_id and not row.get("checkpoint_discarded_at")
            and isinstance(meta, dict) and meta.get("platform") == ctx.platform
            and normalize_persona_id(meta.get("persona_id")) == key[3] and not meta.get("forward_only")
        ):
            return ""
        token = secrets.token_hex(6)
        self._grants[key] = _Grant(group, row["id"], _version(row), token, time.monotonic() + 120)
        self._grants.move_to_end(key)
        while len(self._grants) > 128:
            self._grants.popitem(last=False)
        return token

    def confirm(self, ctx: SessionContext, token: str) -> bool:
        grant = self._grants.get(_domain(ctx))
        if not grant or ctx.scope != "private" or grant.expires <= time.monotonic() or grant.confirmed:
            return False
        if not token.isascii() or not secrets.compare_digest(token, grant.token):
            return False
        grant.confirmed = True
        return True

    def cancel(self, ctx: SessionContext) -> None:
        self._grants.pop(_domain(ctx), None)

    def available(self, ctx: SessionContext) -> bool:
        grant = self._grants.get(_domain(ctx))
        return bool(
            grant and grant.confirmed and grant.expires > time.monotonic()
            and ctx.scope == "group" and grant.group == ctx.group_id
            and session_target_id(ctx.session_id, "group") == ctx.group_id
        )

    def consume(self, ctx: SessionContext, row: dict[str, Any]) -> bool:
        if not self.available(ctx):
            return False
        grant = self._grants[_domain(ctx)]
        if grant.source != row.get("id"):
            return False
        self.cancel(ctx)
        return grant.version == _version(row)
