"""Common case identity and rank accounting for offline recall tools."""

from __future__ import annotations

from dataclasses import dataclass, field

from .identity import session_target_id
from .models import SessionContext

NONE_MARKER = "__none__"


def context_for(item: dict) -> SessionContext:
    fields = dict(item)
    if isinstance(item.get("ctx"), dict):
        fields.update(item["ctx"])
    session = str(fields.get("session_id") or "")
    scope = str(fields.get("scope") or "private")
    target = session_target_id(session, scope)
    return SessionContext(
        scope=scope,
        session_id=session,
        platform=str(fields.get("platform") or session.partition(":")[0]),
        user_id=str(fields.get("user_id") or (target if scope == "private" else "")),
        group_id=str(fields.get("group_id") or (target if scope == "group" else "")),
        bot_id=str(fields.get("bot_id") or fields.get("owner_bot_id") or ""),
        persona_id=str(fields.get("persona_id") or ""),
        subject_person_id=str(fields.get("subject_person_id") or ""),
        identity_assurance=str(fields.get("identity_assurance") or ""),
        strict_session_only=fields.get("strict_session_only") is True,
        message_text=str(item.get("query") or ""),
    )


def labels(item):
    ids = item.get("relevant_ids") or []
    if not isinstance(ids, (list, tuple, set)):
        raise ValueError("relevant_ids must be an array")
    relevant = {str(v).strip() for v in ids if v is not None and str(v).strip()}
    if NONE_MARKER in relevant and len(relevant) > 1:
        raise ValueError("an expected-empty case cannot include positive labels")
    if not relevant and item.get("unanswerable") is True:
        return {NONE_MARKER}
    return relevant


@dataclass
class Ranking:
    k: int
    recall: list[float] = field(default_factory=list)
    ranks: list[float] = field(default_factory=list)
    negatives: int = 0
    false_positives: int = 0

    def add(self, relevant, ids):
        selected = ids[: self.k]
        if relevant == {NONE_MARKER}:
            self.negatives += 1
            self.false_positives += int(bool(selected))
            return
        if not relevant:
            return
        self.recall.append(len(relevant.intersection(selected)) / len(relevant))
        first = next((n for n, mid in enumerate(selected, 1) if mid in relevant), 0)
        self.ranks.append(1 / first if first else 0.0)

    def report(self):
        n = len(self.recall)
        return {
            "positive_cases": n,
            "negative_cases": self.negatives,
            "recall": round(sum(self.recall) / n, 4) if n else 0,
            "hit_rate": round(sum(v > 0 for v in self.recall) / n, 4) if n else 0,
            "all_found_rate": round(self.recall.count(1.0) / n, 4) if n else 0,
            "mrr": round(sum(self.ranks) / n, 4) if n else 0,
            "false_positives": self.false_positives,
            "false_positive_rate": round(self.false_positives / self.negatives, 4)
            if self.negatives
            else 0,
        }
