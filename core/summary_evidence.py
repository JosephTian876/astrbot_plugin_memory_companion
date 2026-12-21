"""Short references travel only between the summary request and its response."""
from __future__ import annotations

import hashlib
from typing import Any

from .models import clean_text

_REFERENCE_KEYS = frozenset({
    "event_id", "source_event_id", "ref", "refs", "event_ids", "source_event_ids",
    "summary_refs", "self_experience_refs", "tool_failure_refs",
})
_ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"


def event_aliases(rows: list[dict[str, Any]]) -> dict[str, str]:
    """Stable per-batch bijection. Never shadow a literal ID or a participant."""
    ids = [clean_text(row.get("id"), 160) for row in rows]
    taken = set(ids)
    salt = hashlib.sha256("\0".join(sorted(ids)).encode()).digest()
    aliases: dict[str, str] = {}
    for original in ids:
        if len(original) <= 7 or original in aliases:
            continue
        value = int.from_bytes(hashlib.blake2s(original.encode(), key=salt, digest_size=4).digest(), "big")
        while True:
            alias = "".join(_ALPHABET[(value // power) % 62] for power in (3844, 62, 1))
            if alias not in taken and not alias.isdecimal():
                break
            value += 1
        aliases[original] = alias
        taken.add(alias)
    return aliases


def restore_event_refs(payload: Any, aliases: dict[str, str]) -> Any:
    """Decode typed citation fields only. Text, actor IDs and memory IDs are opaque."""
    if not aliases:
        return payload
    reverse = {short: original for original, short in aliases.items()}

    def decode(value: Any, field: str = "") -> Any:
        if isinstance(value, dict):
            return {key: decode(item, key) for key, item in value.items()}
        if isinstance(value, list):
            return [decode(item, field) for item in value]
        if field in _REFERENCE_KEYS and isinstance(value, str):
            return reverse.get(value.strip(), value)
        return value

    return decode(payload)


def relation_support(
    assertion: dict[str, Any],
    raw: dict[str, Any],
    sources: dict[int, tuple[int, dict[str, Any]]],
    cited: list[dict[str, Any]],
) -> tuple[list[int], list[int]]:
    """Map original fact positions to retained facts with the same speaker and citation."""
    subject = assertion.get("subject")
    speakers = {clean_text(row.get("subject_id"), 120) for row in cited}
    if not subject or speakers != {subject}:
        return [], []
    refs = set(assertion["refs"])
    indices = raw.get("relation_support_indices")
    if indices is None:
        indices = list(sources)
    if not isinstance(indices, list):
        return [], []
    original, retained = [], []
    for index in indices:
        if type(index) is not int or index not in sources:
            continue
        kept_index, fact = sources[index]
        if kept_index in retained or not refs.intersection(fact["refs"]):
            continue
        if fact.get("subject_ids") and subject not in fact["subject_ids"]:
            continue
        original.append(index)
        retained.append(kept_index)
    return original[:6], retained[:6]
