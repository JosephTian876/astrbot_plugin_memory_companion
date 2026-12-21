"""Deduplication identity shared by incoming and imported timeline events."""

from __future__ import annotations

from dataclasses import dataclass
from sqlite3 import Connection

from .models import clean_text, json_dumps, json_loads, stable_fingerprint
from .scope_envelope import normalize_persona_id


@dataclass(frozen=True, slots=True)
class TimelineIdentity:
    event_type: str
    session_id: str
    subject_id: str
    object_id: str
    message_id: str
    platform: str
    bot_id: str
    persona_id: str

    @classmethod
    def from_event(cls, event_type, session_id, subject_id, object_id, message_id, metadata):
        return cls(
            event_type,
            session_id,
            subject_id,
            object_id,
            message_id,
            clean_text(metadata.get("platform"), 80).lower(),
            clean_text(metadata.get("owner_bot_id"), 120),
            clean_text(metadata.get("persona_id"), 96),
        )

    @property
    def key(self) -> str:
        if not self.message_id:
            return ""
        return stable_fingerprint(
            "timeline", self.event_type, self.platform, self.bot_id, self.persona_id,
            self.session_id, self.subject_id, self.object_id, self.message_id,
        )

    def existing_import_id(self, conn: Connection, scope: str, *, exclude_id: str = "") -> str:
        """Use the indexed source pair, rechecking both actors even for legacy keys."""
        if not self.message_id:
            return ""
        rows = conn.execute(
            """
            SELECT id, metadata, bot_id FROM timeline
            WHERE session_id=? AND message_id=? AND event_type=? AND scope=?
              AND subject_id=? AND object_id=? AND id!=?
              AND COALESCE(checkpoint_discarded_at,'')=''
            """,
            (self.session_id, self.message_id, self.event_type, scope, self.subject_id, self.object_id, exclude_id),
        )
        for row in rows:
            metadata = json_loads(row["metadata"], {})
            if not isinstance(metadata, dict):
                continue
            if normalize_persona_id(metadata.get("persona_id")) != normalize_persona_id(self.persona_id):
                continue
            owners = {clean_text(row["bot_id"], 120), clean_text(metadata.get("owner_bot_id"), 120)} - {""}
            if owners and owners != {self.bot_id}:
                continue
            if not owners and self.bot_id:
                # Old private imports only kept the bot in the appropriate actor column.
                bot = self.subject_id if self.event_type == "bot_response" else self.object_id
                if scope != "private" or bot != self.bot_id:
                    continue
            platform = clean_text(metadata.get("platform"), 80).lower()
            if platform and platform != self.platform:
                continue
            if self.platform and not platform and self.session_id.partition(":")[0].lower() != self.platform:
                continue
            return row["id"]
        return ""

    def rebind_private(self, conn: Connection, row_id: str, batch_id: str, metadata: dict) -> None:
        """Move a verified historical source and its lookup identity together."""
        if self.existing_import_id(conn, "private", exclude_id=row_id):
            raise ValueError("目标私聊已有同一条原文，未改变原批次归属")
        conn.execute(
            """
            UPDATE timeline
            SET session_id=?, scope='private', subject_id=?, object_id=?, metadata=?, bot_id=?, dedupe_key=?
            WHERE id=? AND import_batch_id=?
            """,
            (
                self.session_id, self.subject_id, self.object_id, json_dumps(metadata),
                self.bot_id, self.key, row_id, batch_id,
            ),
        )
