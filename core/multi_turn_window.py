"""Zero-LLM position-independent multi-turn window association (MIT Clean-Room).

Enables natural associative recall across the recent 3–5 conversation turns
without making any extra LLM or embedding API calls. Each turn in the active
window is matched independently against graph/entity anchors, lexical terms,
and lightweight local signed-hash subword vectors (plus any already-cached
dense vectors when available), then aggregated with position-independent MAX:

    assoc_score(m) = max_{t in W} match_score(turn_t, m)

Because there is no recency decay across turns inside the window, a topic or
entity mentioned 3–4 messages ago (e.g. "上次那家拉面") still fires at full
strength even when the latest message is brief conversational noise ("哈哈").
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import math
import re
import threading
from typing import Any

from .models import clean_text

DEFAULT_MULTI_TURN_WINDOW_SIZE = 5
MAX_MULTI_TURN_WINDOW_SIZE = 5
MIN_MULTI_TURN_WINDOW_SIZE = 1
DEFAULT_ANCHOR_VECTOR_DIM = 256
MULTI_TURN_ASSOC_THRESHOLD = 0.26
MAX_WINDOW_SEARCH_TERMS = 16

_PROTOCOL_TAG_RE = re.compile(r"\[(?:CQ|At|Reply|Image|File|Record|Video|Forward):[^\]]*\]", re.IGNORECASE)
_AT_HANDLE_RE = re.compile(r"@\S+")
_TOKEN_ASCII_RE = re.compile(r"[a-z0-9][a-z0-9_.-]{1,31}", re.IGNORECASE)
_CJK_RUN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]{2,}")
_STRIP_PUNCT_RE = re.compile(r"[\s\W_]+", re.UNICODE)

_ANCHOR_CACHE_MAX_ENTRIES = 16384
_ANCHOR_CACHE_LOCK = threading.Lock()
# Maps (tag, blake2b_16, n_dim) -> (hay_norm, hay_compact, anchor_tuple_or_none, anchor_np_f64_or_none).
_ANCHOR_CACHE: OrderedDict[
    tuple[bytes, bytes, int], tuple[str, str, tuple[float, ...] | None, Any]
] = OrderedDict()
# Secondary fast-path index for interned/cached raw_hay str objects:
# (id(raw_hay), n_dim) -> (raw_hay_strong_ref, anchor_cache_key).
_RAW_HAY_ID_INDEX: dict[tuple[int, int], tuple[str, tuple[bytes, bytes, int]]] = {}
_ANCHOR_KEY_TO_RAW_ID: dict[tuple[bytes, bytes, int], tuple[int, int]] = {}

_FEATURE_HASH_MAX_ENTRIES = 196608
_TOKEN_BIGRAM_HASH_MAX_ENTRIES = 65536
_FEATURE_HASH_LOCK = threading.Lock()
# Split hot token/2-gram hashes (high reuse, never evicted by 3-grams) from 3-gram hashes.
_TOKEN_BIGRAM_HASH_CACHE: dict[str, tuple[int, float]] = {}
_FEATURE_HASH_CACHE: dict[str, tuple[int, float]] = {}


def build_memory_haystack(memory: Any) -> str:
    """Build the canonical lowercase retrieval haystack string for a ``MemoryRecord``."""
    from .topic_segmentation import extract_association_search_parts

    metadata = memory.metadata if isinstance(getattr(memory, "metadata", None), dict) else {}
    content = getattr(memory, "content", "") or ""
    ps = clean_text(metadata.get("persona_summary", ""), 1000)
    metadata_text_parts = [
        metadata.get("canonical_summary", ""),
        ps if ps and ps != clean_text(content, 1000) else "",
        metadata.get("profile_dimension", ""),
        metadata.get("profile_value", ""),
        metadata.get("normalized_value", ""),
        " ".join(str(item) for item in metadata.get("key_facts", []) if item)
        if isinstance(metadata.get("key_facts"), list)
        else "",
        " ".join(str(item) for item in metadata.get("topics", []) if item)
        if isinstance(metadata.get("topics"), list)
        else "",
        " ".join(str(item) for item in metadata.get("participants", []) if item)
        if isinstance(metadata.get("participants"), list)
        else "",
        " ".join(extract_association_search_parts(metadata.get("associations"), max_items=8)),
    ]
    subj = getattr(memory, "subject", None)
    obj = getattr(memory, "object", None)
    return " ".join(
        [
            content,
            getattr(memory, "evidence", "") or "",
            " ".join(getattr(memory, "tags", None) or ()),
            " ".join(clean_text(part, 1000) for part in metadata_text_parts if clean_text(part, 1000)),
            getattr(subj, "name", "") or "" if subj is not None else "",
            getattr(subj, "id", "") or "" if subj is not None else "",
            getattr(obj, "name", "") or "" if obj is not None else "",
            getattr(obj, "id", "") or "" if obj is not None else "",
            getattr(memory, "group_id", "") or "",
        ]
    ).lower()


def prewarm_multi_turn_anchors(
    memories: Iterable[Any],
    *,
    haystack_cache: Any = None,
    max_entries: int = 16384,
    anchor_dim: int = DEFAULT_ANCHOR_VECTOR_DIM,
    cancelled: Any = None,
) -> int:
    """Background-warm haystack & anchor caches for the hottest active memories.

    Safe to run off-loop after ``prewarm_vector_corpus_sync`` publishes the corpus;
    checks ``cancelled`` every 64 records so shutdown stays immediate.
    """
    cap = max(0, min(_ANCHOR_CACHE_MAX_ENTRIES, int(max_entries or 0)))
    if cap <= 0:
        return 0
    np_mod = _try_numpy()
    n_dim = max(32, min(1024, int(anchor_dim or DEFAULT_ANCHOR_VECTOR_DIM)))
    mem_list = [m for m in memories if m is not None and getattr(m, "id", "")]
    if len(mem_list) > cap:
        mem_list.sort(
            key=lambda m: (
                float(getattr(m, "importance", 0.0) or 0.0),
                str(getattr(m, "updated_at", "") or ""),
            ),
            reverse=True,
        )
        mem_list = mem_list[:cap]
    warmed = 0
    for idx, mem in enumerate(mem_list):
        if (idx & 63) == 0 and cancelled is not None and cancelled.is_set():
            break
        cache_key = (getattr(mem, "id", ""), getattr(mem, "updated_at", ""))
        hay = haystack_cache.get(cache_key) if haystack_cache is not None else None
        if hay is None:
            hay = build_memory_haystack(mem)
            if haystack_cache is not None:
                haystack_cache.put(cache_key, hay)
        _cached_candidate_features(
            raw_hay=hay,
            raw_content="",
            tags_tuple=(),
            subj_raw="",
            n_dim=n_dim,
            np_mod=np_mod,
        )
        warmed += 1
    return warmed


@lru_cache(maxsize=1)
def _try_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except Exception:
        return None
    return np


@lru_cache(maxsize=8192)
def _normalize_local_entities(tags: tuple[str, ...], subj_name: str) -> tuple[str, ...]:
    local_entities: list[str] = []
    for tag in tags:
        tn = clean_text(tag, 64).casefold()
        if len(tn) >= 2 and not _is_repeated_char_noise(tn):
            local_entities.append(tn)
    if subj_name:
        sn = clean_text(subj_name, 64).casefold()
        if len(sn) >= 2 and not _is_repeated_char_noise(sn):
            local_entities.append(sn)
    return tuple(dict.fromkeys(local_entities))


def clear_multi_turn_anchor_cache() -> None:
    """Clear the process-scoped bounded LRU cache of candidate anchor vectors."""
    with _ANCHOR_CACHE_LOCK:
        _ANCHOR_CACHE.clear()
        _RAW_HAY_ID_INDEX.clear()
        _ANCHOR_KEY_TO_RAW_ID.clear()
    _normalize_local_entities.cache_clear()


def _cached_candidate_features(
    *,
    raw_hay: str | None,
    raw_content: str,
    tags_tuple: tuple[str, ...],
    subj_raw: str,
    n_dim: int,
    np_mod: Any,
) -> tuple[str, str, tuple[float, ...] | None, Any]:
    """Return ``(hay_norm, hay_compact, anchor_tuple_or_none, anchor_np_f64_or_none)`` from LRU cache.

    Keyed by a 128-bit BLAKE2b digest of the raw candidate text fields plus ``n_dim``,
    so any mutation to memory content, tags, subject name, or custom ``haystack_fn``
    output produces a clean cache miss without stale entries. Heavy text cleaning and
    hashing run outside ``_ANCHOR_CACHE_LOCK`` so concurrent callers never serialize on misses.
    """
    if raw_hay is not None:
        id_key = (id(raw_hay), n_dim)
        with _ANCHOR_CACHE_LOCK:
            fast_hit = _RAW_HAY_ID_INDEX.get(id_key)
            if fast_hit is not None and fast_hit[0] is raw_hay:
                cached = _ANCHOR_CACHE.get(fast_hit[1])
                if cached is not None:
                    _ANCHOR_CACHE.move_to_end(fast_hit[1])
                    hay_norm, hay_compact, vec_tuple, vec_np = cached
                    if np_mod is not None and vec_np is None and vec_tuple:
                        arr = np_mod.asarray(vec_tuple, dtype=np_mod.float64)
                        arr.setflags(write=False)
                        cached = (hay_norm, hay_compact, None, arr)
                        _ANCHOR_CACHE[fast_hit[1]] = cached
                        return cached
                    return cached
        digest = hashlib.blake2b(raw_hay.encode("utf-8", errors="ignore"), digest_size=16).digest()
        key = (b"H", digest, n_dim)
    else:
        id_key = None
        sep_tags = "\x1f".join(tags_tuple)
        payload = f"{raw_content}\x00{sep_tags}\x00{subj_raw}"
        digest = hashlib.blake2b(payload.encode("utf-8", errors="ignore"), digest_size=16).digest()
        key = (b"D", digest, n_dim)

    with _ANCHOR_CACHE_LOCK:
        cached = _ANCHOR_CACHE.get(key)
        if cached is not None:
            _ANCHOR_CACHE.move_to_end(key)
            if id_key is not None and raw_hay is not None:
                prev_id_key = _ANCHOR_KEY_TO_RAW_ID.get(key)
                if prev_id_key is not None and prev_id_key != id_key:
                    _RAW_HAY_ID_INDEX.pop(prev_id_key, None)
                _RAW_HAY_ID_INDEX[id_key] = (raw_hay, key)
                _ANCHOR_KEY_TO_RAW_ID[key] = id_key
            hay_norm, hay_compact, vec_tuple, vec_np = cached
            if np_mod is not None and vec_np is None and vec_tuple:
                arr = np_mod.asarray(vec_tuple, dtype=np_mod.float64)
                arr.setflags(write=False)
                cached = (hay_norm, hay_compact, None, arr)
                _ANCHOR_CACHE[key] = cached
                return cached
            return cached

    if raw_hay is not None:
        combined = raw_hay
    else:
        tags_str = " ".join(tags_tuple)
        subj_clean = clean_text(subj_raw, 80) if subj_raw else ""
        combined = f"{clean_text(raw_content, 1600)} {tags_str} {subj_clean}".strip()
    hay_norm = clean_text(combined, 2000).casefold()
    hay_compact = _compact_alnum_cjk(hay_norm)
    if not hay_compact:
        entry: tuple[str, str, tuple[float, ...] | None, Any] = (hay_norm, "", (), None)
    else:
        vec_tuple = lightweight_anchor_vector(hay_norm, dim=n_dim)
        if not vec_tuple:
            entry = (hay_norm, hay_compact, (), None)
        elif np_mod is not None:
            arr = np_mod.asarray(vec_tuple, dtype=np_mod.float64)
            arr.setflags(write=False)
            entry = (hay_norm, hay_compact, None, arr)
        else:
            entry = (hay_norm, hay_compact, vec_tuple, None)

    with _ANCHOR_CACHE_LOCK:
        _ANCHOR_CACHE[key] = entry
        _ANCHOR_CACHE.move_to_end(key)
        if id_key is not None and raw_hay is not None:
            prev_id_key = _ANCHOR_KEY_TO_RAW_ID.get(key)
            if prev_id_key is not None and prev_id_key != id_key:
                _RAW_HAY_ID_INDEX.pop(prev_id_key, None)
            _RAW_HAY_ID_INDEX[id_key] = (raw_hay, key)
            _ANCHOR_KEY_TO_RAW_ID[key] = id_key
        while len(_ANCHOR_CACHE) > _ANCHOR_CACHE_MAX_ENTRIES:
            evicted_key, _evicted_val = _ANCHOR_CACHE.popitem(last=False)
            evicted_id_key = _ANCHOR_KEY_TO_RAW_ID.pop(evicted_key, None)
            if evicted_id_key is not None:
                _RAW_HAY_ID_INDEX.pop(evicted_id_key, None)
    return entry


def clean_turn_text(raw: Any, *, max_chars: int = 400) -> str:
    """Normalize a single chat turn by removing protocol tags and excess space."""
    text = clean_text(raw, max_chars)
    if not text:
        return ""
    text = _PROTOCOL_TAG_RE.sub(" ", text)
    text = _AT_HANDLE_RE.sub(" ", text)
    return clean_text(text, max_chars)


def _compact_alnum_cjk(text: str) -> str:
    return _STRIP_PUNCT_RE.sub("", text.casefold())


def _is_repeated_char_noise(compact: str) -> bool:
    """Detect pure single-character repetition (e.g. '哈哈哈哈', '嗯嗯', '....')."""
    if len(compact) < 2:
        return True
    unique_chars = set(compact)
    return len(unique_chars) == 1


def _tokenize_cleaned_text(cleaned: str, *, max_tokens: int = 0) -> list[str]:
    """Fast exact core of ``default_turn_tokenize`` with optional early stop at ``max_tokens``."""
    if not cleaned:
        return []
    lowered = cleaned.casefold()
    tokens: list[str] = []
    seen: set[str] = set()
    limit = max_tokens if max_tokens > 0 else 10**9

    for match in _TOKEN_ASCII_RE.finditer(lowered):
        norm = match.group(0)
        n_len = len(norm)
        if n_len < 2 or norm in seen:
            continue
        if (n_len == 2 and norm[0] == norm[1]) or (n_len == 3 and norm[0] == norm[1] == norm[2]) or (n_len > 3 and len(set(norm)) == 1):
            continue
        seen.add(norm)
        tokens.append(norm)
        if len(tokens) >= limit:
            return tokens

    for match in _CJK_RUN_RE.finditer(lowered):
        run = match.group(0)
        r_len = len(run)
        if r_len <= 6 and run not in seen:
            if not ((r_len == 2 and run[0] == run[1]) or (r_len == 3 and run[0] == run[1] == run[2]) or (r_len > 3 and len(set(run)) == 1)):
                seen.add(run)
                tokens.append(run)
                if len(tokens) >= limit:
                    return tokens
        if r_len >= 2:
            for i in range(r_len - 1):
                bg = run[i : i + 2]
                if bg[0] != bg[1] and bg not in seen:
                    seen.add(bg)
                    tokens.append(bg)
                    if len(tokens) >= limit:
                        return tokens
        if r_len >= 3:
            for i in range(r_len - 2):
                tg = run[i : i + 3]
                if not (tg[0] == tg[1] == tg[2]) and tg not in seen:
                    seen.add(tg)
                    tokens.append(tg)
                    if len(tokens) >= limit:
                        return tokens
    return tokens


def default_turn_tokenize(text: str) -> list[str]:
    """Script-based zero-wordlist tokenizer for ASCII tokens and CJK runs/bigrams."""
    cleaned = clean_turn_text(text, max_chars=400)
    return _tokenize_cleaned_text(cleaned)


def lightweight_anchor_vector(
    text: str,
    *,
    tokens: Sequence[str] | None = None,
    dim: int = DEFAULT_ANCHOR_VECTOR_DIM,
) -> tuple[float, ...]:
    """Build a deterministic L2-normalized local signed-hash subword vector.

    Zero network calls, zero LLM calls, and zero external dependencies.
    """
    n_dim = max(32, min(1024, int(dim or DEFAULT_ANCHOR_VECTOR_DIM)))
    cleaned = clean_turn_text(text, max_chars=600)
    compact = _compact_alnum_cjk(cleaned)
    if len(compact) < 2 or _is_repeated_char_noise(compact):
        return ()

    vec = [0.0] * n_dim
    has_feature = False
    tb_get = _TOKEN_BIGRAM_HASH_CACHE.get
    f_get = _FEATURE_HASH_CACHE.get
    new_tb: dict[str, tuple[int, float]] = {}
    new_tb_get = new_tb.get
    new_hashes: dict[str, tuple[int, float]] = {}
    new_get = new_hashes.get
    blake2b = hashlib.blake2b
    from_bytes = int.from_bytes
    dim_mask = (n_dim - 1) if (n_dim & (n_dim - 1)) == 0 else 0

    if tokens is not None:
        tok_iter: Sequence[str] = tokens[:48]
    else:
        tok_cleaned = cleaned if len(cleaned) <= 400 else clean_turn_text(cleaned, max_chars=400)
        tok_iter = _tokenize_cleaned_text(tok_cleaned, max_tokens=48)

    for tok in tok_iter:
        norm = tok.casefold()
        n_len = len(norm)
        if n_len < 2:
            continue
        if (n_len == 2 and norm[0] == norm[1]) or (n_len == 3 and norm[0] == norm[1] == norm[2]) or (n_len > 3 and len(set(norm)) == 1):
            continue
        has_feature = True
        feat = "t:" + norm
        pair = tb_get(feat)
        if pair is None:
            pair = new_tb_get(feat)
            if pair is None:
                digest = blake2b(feat.encode("utf-8", errors="ignore"), digest_size=8).digest()
                pair = (from_bytes(digest[:4], "little"), 1.0 if (digest[4] & 1) == 0 else -1.0)
                new_tb[feat] = pair
        weight = 1.45 if n_len >= 3 else 1.15
        vec[(pair[0] & dim_mask) if dim_mask else (pair[0] % n_dim)] += pair[1] * weight

    # Add contiguous character 2-grams and 3-grams for fuzzy CJK/Latin subword recall.
    capped = compact[:240]
    n_cap = len(capped)
    for i in range(n_cap - 1):
        bg = capped[i : i + 2]
        if bg[0] != bg[1]:
            has_feature = True
            feat = "2:" + bg
            pair = tb_get(feat)
            if pair is None:
                pair = new_tb_get(feat)
                if pair is None:
                    digest = blake2b(feat.encode("utf-8", errors="ignore"), digest_size=8).digest()
                    pair = (from_bytes(digest[:4], "little"), 1.0 if (digest[4] & 1) == 0 else -1.0)
                    new_tb[feat] = pair
            vec[(pair[0] & dim_mask) if dim_mask else (pair[0] % n_dim)] += pair[1] * 0.85
    for i in range(n_cap - 2):
        tg = capped[i : i + 3]
        if not (tg[0] == tg[1] == tg[2]):
            has_feature = True
            feat = "3:" + tg
            pair = f_get(feat)
            if pair is None:
                pair = new_get(feat)
                if pair is None:
                    digest = blake2b(feat.encode("utf-8", errors="ignore"), digest_size=8).digest()
                    pair = (from_bytes(digest[:4], "little"), 1.0 if (digest[4] & 1) == 0 else -1.0)
                    new_hashes[feat] = pair
            vec[(pair[0] & dim_mask) if dim_mask else (pair[0] % n_dim)] += pair[1] * 1.05

    if new_tb or new_hashes:
        with _FEATURE_HASH_LOCK:
            if new_tb:
                if len(_TOKEN_BIGRAM_HASH_CACHE) + len(new_tb) > _TOKEN_BIGRAM_HASH_MAX_ENTRIES:
                    _TOKEN_BIGRAM_HASH_CACHE.clear()
                _TOKEN_BIGRAM_HASH_CACHE.update(new_tb)
            if new_hashes:
                if len(_FEATURE_HASH_CACHE) + len(new_hashes) > _FEATURE_HASH_MAX_ENTRIES:
                    _FEATURE_HASH_CACHE.clear()
                _FEATURE_HASH_CACHE.update(new_hashes)

    if not has_feature:
        return ()

    norm_sq = math.fsum(v * v for v in vec)
    if norm_sq <= 1e-12:
        return ()
    inv_norm = 1.0 / math.sqrt(norm_sq)
    return tuple(v * inv_norm for v in vec)


def cosine_similarity_vectors(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute bounded cosine similarity for equal-length L2-normalized vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = math.fsum(x * y for x, y in zip(a, b))
    if not math.isfinite(dot):
        return 0.0
    return max(-1.0, min(1.0, dot))


@dataclass(frozen=True, slots=True)
class WindowTurn:
    """One normalized message slot inside the multi-turn associative window."""

    index: int  # 0 = current query, 1..N-1 = earlier turns (no positional decay)
    text: str
    normalized: str
    compact: str
    terms: tuple[str, ...]
    anchor_vector: tuple[float, ...]
    dense_vector: tuple[float, ...] = ()
    is_current: bool = False


@dataclass(frozen=True, slots=True)
class MultiTurnWindowPlan:
    """Prepared multi-turn window ready for candidate expansion & max scoring."""

    turns: tuple[WindowTurn, ...]
    earlier_search_terms: tuple[str, ...]
    all_search_terms: tuple[str, ...]

    @property
    def has_earlier_turns(self) -> bool:
        return any(not turn.is_current for turn in self.turns)

    def as_diagnostics(self) -> dict[str, Any]:
        return {
            "turn_count": len(self.turns),
            "earlier_turn_count": sum(1 for t in self.turns if not t.is_current),
            "earlier_search_terms": list(self.earlier_search_terms[:10]),
            "zero_llm_calls": True,
        }


@dataclass(frozen=True, slots=True)
class MultiTurnAssociation:
    """Position-independent MAX associative hit for a single memory candidate."""

    memory_id: str
    score: float
    best_turn_index: int
    best_turn_preview: str
    entity_hits: tuple[str, ...] = ()
    matched_terms: tuple[str, ...] = ()
    lexical_score: float = 0.0
    anchor_cosine: float = 0.0
    dense_cosine: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "score": round(self.score, 4),
            "best_turn_index": self.best_turn_index,
            "best_turn_preview": self.best_turn_preview,
            "entity_hits": list(self.entity_hits[:6]),
            "matched_terms": list(self.matched_terms[:6]),
            "lexical_score": round(self.lexical_score, 4),
            "anchor_cosine": round(self.anchor_cosine, 4),
            "dense_cosine": round(self.dense_cosine, 4),
        }


def extract_recent_turns_from_context(
    *,
    req_contexts: Sequence[Any] | None = None,
    timeline_rows: Sequence[Mapping[str, Any]] | None = None,
    current_query: str = "",
    max_turns: int = DEFAULT_MULTI_TURN_WINDOW_SIZE,
    clean_history_fn: Callable[[Any], str] | None = None,
    skip_item_fn: Callable[[Any], bool] | None = None,
) -> list[str]:
    """Extract up to ``max_turns`` recent non-empty conversation turns (oldest to newest).

    Returns chronological order ``[t-k, ..., t-2, t-1]`` matching ``build_multi_turn_window``
    so the immediately preceding turn ``t-1`` is always retained at ``turn.index == 1``.
    Pure helper for thin service wiring; never performs DB I/O or LLM calls.
    """
    cap = max(MIN_MULTI_TURN_WINDOW_SIZE, min(MAX_MULTI_TURN_WINDOW_SIZE, int(max_turns or DEFAULT_MULTI_TURN_WINDOW_SIZE)))
    current_compact = _compact_alnum_cjk(clean_turn_text(current_query, max_chars=400))
    collected: list[str] = []
    seen_compact: set[str] = set()
    if current_compact:
        seen_compact.add(current_compact)

    def _try_push(raw_content: Any) -> None:
        if len(collected) >= cap:
            return
        extracted = clean_history_fn(raw_content) if callable(clean_history_fn) else raw_content
        cleaned = clean_turn_text(extracted, max_chars=400)
        if not cleaned:
            return
        comp = _compact_alnum_cjk(cleaned)
        if not comp or comp in seen_compact:
            return
        seen_compact.add(comp)
        collected.append(cleaned)

    if req_contexts:
        for item in reversed(list(req_contexts)[-max(cap * 3, 12) :]):
            if callable(skip_item_fn) and skip_item_fn(item):
                continue
            role = item.get("role") if isinstance(item, Mapping) else getattr(item, "role", "")
            if str(role or "").strip().lower() not in {"user", "assistant"}:
                continue
            content = item.get("content") if isinstance(item, Mapping) else getattr(item, "content", None)
            _try_push(content)
            if len(collected) >= cap:
                break

    if len(collected) < cap and timeline_rows:
        t_rows = [r for r in timeline_rows if isinstance(r, Mapping)]
        # Walk newest-first regardless of whether caller passed ascending or descending rows.
        if len(t_rows) >= 2:
            first_ts = str(t_rows[0].get("occurred_at") or t_rows[0].get("created_at") or "")
            last_ts = str(t_rows[-1].get("occurred_at") or t_rows[-1].get("created_at") or "")
            if first_ts and last_ts and first_ts <= last_ts:
                t_rows = list(reversed(t_rows))
        for row in t_rows:
            ev_type = str(row.get("event_type") or "").strip().lower()
            if ev_type and ev_type not in {"user_message", "bot_response"}:
                continue
            _try_push(row.get("content"))
            if len(collected) >= cap:
                break

    collected.reverse()
    return collected


def build_multi_turn_window(
    query: str,
    recent_turns: Sequence[str] | None,
    *,
    max_turns: int = DEFAULT_MULTI_TURN_WINDOW_SIZE,
    tokenize: Callable[[str], Sequence[str]] | None = None,
    turn_dense_vectors: Mapping[str, Sequence[float]] | None = None,
    anchor_dim: int = DEFAULT_ANCHOR_VECTOR_DIM,
) -> MultiTurnWindowPlan:
    """Build a position-independent multi-turn window from ``query`` + ``recent_turns``.

    Accepts ``recent_turns`` ordered either oldest-to-newest or newest-to-oldest
    (since aggregation is position-independent MAX, relative order inside the
    recent window never suppresses an older turn). Duplicate texts matching
    ``query`` are deduplicated cleanly.
    """
    cap = max(MIN_MULTI_TURN_WINDOW_SIZE, min(MAX_MULTI_TURN_WINDOW_SIZE, int(max_turns or DEFAULT_MULTI_TURN_WINDOW_SIZE)))
    tok_fn = tokenize if callable(tokenize) else default_turn_tokenize
    dense_lookup = turn_dense_vectors or {}

    raw_candidates: list[tuple[str, bool]] = []
    q_clean = clean_turn_text(query, max_chars=400)
    if q_clean:
        raw_candidates.append((q_clean, True))

    earlier_clean: list[str] = []
    for raw in recent_turns or ():
        cleaned = clean_turn_text(raw, max_chars=400)
        if cleaned:
            earlier_clean.append(cleaned)
    # Keep up to ``cap`` most-recent turns if caller passed a longer history.
    if len(earlier_clean) > cap:
        earlier_clean = earlier_clean[-cap:]
    for text in reversed(earlier_clean):
        raw_candidates.append((text, False))

    turns: list[WindowTurn] = []
    seen_compacts: set[str] = set()
    current_term_set: set[str] = set()
    earlier_terms: list[str] = []
    all_terms: list[str] = []
    seen_all_terms: set[str] = set()

    for text, is_current in raw_candidates:
        if len(turns) >= cap:
            break
        norm = text.casefold()
        comp = _compact_alnum_cjk(text)
        if not comp:
            continue
        if comp in seen_compacts:
            continue
        seen_compacts.add(comp)

        merged_tokens: list[str] = []
        seen_tok: set[str] = set()
        for raw_tok in (*tok_fn(text), *default_turn_tokenize(text)):
            tok = clean_text(raw_tok, 64).casefold()
            if len(tok) < 2 or tok in seen_tok or _is_repeated_char_noise(tok):
                continue
            seen_tok.add(tok)
            merged_tokens.append(tok)

        anchor_vec = lightweight_anchor_vector(text, tokens=merged_tokens, dim=anchor_dim)
        raw_dense = dense_lookup.get(text) or dense_lookup.get(norm)
        dense_vec: tuple[float, ...] = ()
        if raw_dense:
            vals = [float(v) for v in raw_dense]
            if all(math.isfinite(v) for v in vals):
                norm_sq = math.fsum(v * v for v in vals)
                if math.isfinite(norm_sq) and norm_sq > 1e-12:
                    inv = 1.0 / math.sqrt(norm_sq)
                    dense_vec = tuple(v * inv for v in vals)

        turn = WindowTurn(
            index=len(turns),
            text=text,
            normalized=norm,
            compact=comp,
            terms=tuple(merged_tokens[:24]),
            anchor_vector=anchor_vec,
            dense_vector=dense_vec,
            is_current=is_current,
        )
        turns.append(turn)

        if is_current:
            current_term_set.update(turn.terms)
        for tok in turn.terms:
            if tok not in seen_all_terms:
                seen_all_terms.add(tok)
                all_terms.append(tok)

    seen_earlier: set[str] = set()
    for turn in turns:
        if turn.is_current:
            continue
        for tok in turn.terms:
            if tok in current_term_set or tok in seen_earlier:
                continue
            seen_earlier.add(tok)
            earlier_terms.append(tok)
            if len(earlier_terms) >= MAX_WINDOW_SEARCH_TERMS:
                break
        if len(earlier_terms) >= MAX_WINDOW_SEARCH_TERMS:
            break

    return MultiTurnWindowPlan(
        turns=tuple(turns),
        earlier_search_terms=tuple(earlier_terms),
        all_search_terms=tuple(all_terms[: MAX_WINDOW_SEARCH_TERMS * 2]),
    )


def extract_window_search_terms(
    plan: MultiTurnWindowPlan,
    *,
    exclude_terms: Iterable[str] = (),
    max_terms: int = MAX_WINDOW_SEARCH_TERMS,
) -> list[str]:
    """Return informative anchor terms from earlier turns for FTS/graph candidate fetch."""
    excluded = {clean_text(t, 80).casefold() for t in (exclude_terms or ()) if clean_text(t, 80)}
    cap = max(0, int(max_terms or 0))
    if cap <= 0:
        return []
    # Prefer longer, more specific multi-character tokens first while preserving diversity.
    ordered = sorted(
        (t for t in plan.earlier_search_terms if t not in excluded),
        key=lambda tok: (-min(len(tok), 8), tok),
    )
    return ordered[:cap]


def score_candidates_across_turns(
    plan: MultiTurnWindowPlan,
    candidates: Sequence[Any],
    *,
    haystack_fn: Callable[[Any], str] | None = None,
    entity_labels: Iterable[str] = (),
    memory_dense_vectors: Mapping[str, Sequence[float]] | None = None,
    min_score: float = MULTI_TURN_ASSOC_THRESHOLD,
    earlier_turns_only: bool = False,
    anchor_dim: int = DEFAULT_ANCHOR_VECTOR_DIM,
) -> dict[str, MultiTurnAssociation]:
    """Score candidate memories with position-independent MAX across all window turns.

    Every turn in ``plan.turns`` is evaluated on equal footing (zero turn-age
    penalty). The final association score for each memory is the strict maximum
    over turns, ensuring an entity or topic raised 3–4 messages earlier wakes
    relevant memories at full strength even when the latest turn is pure noise.
    """
    active_turns = [
        turn
        for turn in plan.turns
        if (not earlier_turns_only or not turn.is_current)
        and (turn.terms or turn.anchor_vector or turn.dense_vector)
    ]
    if not active_turns or not candidates:
        return {}

    # Normalize global graph entity labels (length >= 2)
    global_entities: tuple[str, ...] = tuple(
        dict.fromkeys(
            norm
            for raw in (entity_labels or ())
            if len(norm := clean_text(raw, 80).casefold()) >= 2 and not _is_repeated_char_noise(norm)
        )
    )

    # Precompute candidate haystacks, tags, subject labels, and lightweight vectors once.
    n_dim = max(32, min(1024, int(anchor_dim or DEFAULT_ANCHOR_VECTOR_DIM)))
    np_mod = _try_numpy()
    use_custom_hay = callable(haystack_fn)
    term_df: dict[str, int] = {}
    all_turn_terms: set[str] = set()
    for turn in active_turns:
        all_turn_terms.update(turn.terms)

    # Punctuation-free terms appearing in hay_norm are guaranteed to appear contiguously
    # in hay_compact, so scanning hay_compact alone is 100% logically equivalent and 2x faster.
    compact_only_terms = tuple(tok for tok in all_turn_terms if _STRIP_PUNCT_RE.search(tok) is None)
    dual_scan_terms = tuple(tok for tok in all_turn_terms if _STRIP_PUNCT_RE.search(tok) is not None)

    # Pre-match global graph entities per turn so inner loop stays O(1) per entity.
    turn_global_entities: dict[int, tuple[str, ...]] = {}
    active_global_entities_set: set[str] = set()
    for turn in active_turns:
        matched_g = tuple(
            ent
            for ent in global_entities
            if ent in turn.normalized or ent in turn.compact
        )
        turn_global_entities[turn.index] = matched_g
        active_global_entities_set.update(matched_g)
    compact_global_ents = tuple(
        ent for ent in active_global_entities_set if _STRIP_PUNCT_RE.search(ent) is None
    )
    dual_global_ents = tuple(
        ent for ent in active_global_entities_set if _STRIP_PUNCT_RE.search(ent) is not None
    )

    mem_entries: list[
        tuple[
            str,
            tuple[str, ...],
            frozenset[str],
            frozenset[str],
            tuple[float, ...] | None,
            Any,
        ]
    ] = []

    for mem in candidates:
        raw_mid = getattr(mem, "id", "")
        mid = raw_mid if (isinstance(raw_mid, str) and raw_mid and len(raw_mid) <= 120 and raw_mid.strip() == raw_mid and " " not in raw_mid) else clean_text(raw_mid, 120)
        if not mid:
            continue
        raw_tags = getattr(mem, "tags", None)
        tags_tuple = tuple(str(t) for t in raw_tags) if raw_tags else ()
        subj = getattr(mem, "subject", None)
        subj_raw = str(getattr(subj, "name", "") or "") if subj is not None else ""
        if use_custom_hay:
            raw_hay_val = haystack_fn(mem)
            hay_norm, hay_compact, mem_vec_tuple, mem_vec_np = _cached_candidate_features(
                raw_hay=raw_hay_val if isinstance(raw_hay_val, str) else str(raw_hay_val or ""),
                raw_content="",
                tags_tuple=(),
                subj_raw="",
                n_dim=n_dim,
                np_mod=np_mod,
            )
        else:
            raw_content = getattr(mem, "content", "")
            hay_norm, hay_compact, mem_vec_tuple, mem_vec_np = _cached_candidate_features(
                raw_hay=None,
                raw_content=raw_content if isinstance(raw_content, str) else str(raw_content or ""),
                tags_tuple=tags_tuple,
                subj_raw=subj_raw,
                n_dim=n_dim,
                np_mod=np_mod,
            )
        if not hay_compact:
            continue

        local_entities = _normalize_local_entities(tags_tuple, subj_raw)

        matched_toks: set[str] = set()
        for tok in compact_only_terms:
            if tok in hay_compact:
                matched_toks.add(tok)
                term_df[tok] = term_df.get(tok, 0) + 1
        for tok in dual_scan_terms:
            if tok in hay_norm or tok in hay_compact:
                matched_toks.add(tok)
                term_df[tok] = term_df.get(tok, 0) + 1

        matched_global: set[str] = set()
        for ent in compact_global_ents:
            if ent in hay_compact:
                matched_global.add(ent)
        for ent in dual_global_ents:
            if ent in hay_norm or ent in hay_compact:
                matched_global.add(ent)

        mem_entries.append(
            (
                mid,
                local_entities,
                frozenset(matched_toks),
                frozenset(matched_global),
                mem_vec_tuple,
                mem_vec_np,
            )
        )

    if not mem_entries:
        return {}

    # Vectorize all (N candidates x K turns) anchor cosine similarities in one BLAS matmul.
    anchor_sim_matrix: Any = None
    mem_row_idx: dict[int, int] = {}
    turn_col_idx: dict[int, int] = {}
    if np_mod is not None:
        valid_turn_vecs: list[tuple[float, ...]] = []
        for t_pos, turn in enumerate(active_turns):
            if turn.anchor_vector and len(turn.anchor_vector) == n_dim:
                turn_col_idx[t_pos] = len(valid_turn_vecs)
                valid_turn_vecs.append(turn.anchor_vector)
        if valid_turn_vecs:
            valid_mem_vecs: list[Any] = []
            for m_pos, entry in enumerate(mem_entries):
                vec_np = entry[5]
                if vec_np is not None and int(vec_np.shape[0]) == n_dim:
                    mem_row_idx[m_pos] = len(valid_mem_vecs)
                    valid_mem_vecs.append(vec_np)
            if valid_mem_vecs:
                mat_m = np_mod.vstack(valid_mem_vecs)
                mat_t = np_mod.asarray(valid_turn_vecs, dtype=np_mod.float64)
                anchor_sim_matrix = mat_m @ mat_t.T

    corpus_n = len(mem_entries)
    term_idf: dict[str, float] = {
        tok: math.log((corpus_n + 1.5) / (df + 0.5)) + 1.0
        for tok, df in term_df.items()
    }
    max_idf = max(term_idf.values(), default=1.0)
    inv_max_idf = 1.0 / max(1.0, max_idf)

    # Pre-sort each turn's terms by weighted IDF descending so pass 2 never sorts per memory.
    turn_previews = [clean_text(turn.text, 48) for turn in active_turns]
    turn_weighted_terms: list[tuple[tuple[float, str], ...]] = []
    for turn in active_turns:
        weighted = [
            (term_idf.get(tok, 1.0) * (1.25 if len(tok) >= 3 else 1.0), tok)
            for tok in turn.terms
        ]
        weighted.sort(key=lambda item: (-item[0], -len(item[1]), item[1]))
        turn_weighted_terms.append(tuple(weighted))

    dense_map = memory_dense_vectors or {}
    threshold = max(0.05, float(min_score))
    results: dict[str, MultiTurnAssociation] = {}
    turn_globals = [turn_global_entities.get(turn.index, ()) for turn in active_turns]
    local_ent_turn_cache: list[dict[tuple[str, ...], tuple[str, ...]]] = [{} for _ in active_turns]

    for m_pos, (mid, local_entities, mem_matched_toks, mem_matched_global, mem_vec_tuple, mem_vec_np) in enumerate(mem_entries):
        mem_dense = dense_map.get(mid)
        best_assoc: MultiTurnAssociation | None = None
        row_i = mem_row_idx.get(m_pos)
        py_mem_vec: tuple[float, ...] | None = None

        for t_pos, turn in enumerate(active_turns):
            # 1) Entity / tag anchor hits (shared between this turn and this memory)
            ent_hits: list[str] = []
            seen_ent: set[str] = set()
            if mem_matched_global:
                for ent in turn_globals[t_pos]:
                    if ent in mem_matched_global and ent not in seen_ent:
                        seen_ent.add(ent)
                        ent_hits.append(ent)
            if local_entities:
                l_cache = local_ent_turn_cache[t_pos]
                matched_local = l_cache.get(local_entities)
                if matched_local is None:
                    t_norm = turn.normalized
                    t_comp = turn.compact
                    matched_local = tuple(ent for ent in local_entities if ent in t_norm or ent in t_comp)
                    l_cache[local_entities] = matched_local
                for ent in matched_local:
                    if ent not in seen_ent:
                        seen_ent.add(ent)
                        ent_hits.append(ent)

            entity_score = 0.0
            if ent_hits:
                entity_score = min(1.0, 0.62 + 0.14 * (len(ent_hits) - 1))

            # 2) IDF-weighted lexical term overlap for this turn (saturated so a concise
            #    shared topic anchor in a longer conversational sentence still fires cleanly)
            salient_terms: list[str] = []
            salient_idf_sum = 0.0
            if mem_matched_toks:
                for weighted_idf, tok in turn_weighted_terms[t_pos]:
                    if tok not in mem_matched_toks:
                        continue
                    if any(tok in kept for kept in salient_terms):
                        continue
                    salient_terms.append(tok)
                    salient_idf_sum += weighted_idf
                    if len(salient_terms) >= 3:
                        break

            lexical_score = 0.0
            if salient_idf_sum > 0.0:
                norm_idf_sum = salient_idf_sum * inv_max_idf
                lexical_score = norm_idf_sum / (norm_idf_sum + 0.85)
                # Guard against ubiquitous high-DF filler words when corpus is large
                top_tok = salient_terms[0]
                top_df = term_df.get(top_tok, 0)
                if corpus_n >= 8 and top_df > max(2, int(corpus_n * 0.65)) and len(salient_terms) == 1 and not ent_hits:
                    lexical_score *= 0.30

            # 3) Lightweight local signed-hash vector cosine
            anchor_cos = 0.0
            if turn.anchor_vector:
                col_j = turn_col_idx.get(t_pos)
                if anchor_sim_matrix is not None and row_i is not None and col_j is not None:
                    raw_val = float(anchor_sim_matrix[row_i, col_j])
                    if math.isfinite(raw_val) and raw_val > 0.0:
                        anchor_cos = min(1.0, raw_val)
                else:
                    if py_mem_vec is None:
                        if mem_vec_tuple is not None:
                            py_mem_vec = mem_vec_tuple
                        elif mem_vec_np is not None:
                            py_mem_vec = tuple(float(v) for v in mem_vec_np.tolist())
                        else:
                            py_mem_vec = ()
                    if py_mem_vec:
                        raw_cos = cosine_similarity_vectors(turn.anchor_vector, py_mem_vec)
                        if raw_cos > 0.0:
                            anchor_cos = raw_cos

            # 4) Optional pre-cached dense embedding cosine (zero extra API calls)
            dense_cos = 0.0
            if turn.dense_vector and mem_dense:
                raw_dense_cos = cosine_similarity_vectors(turn.dense_vector, mem_dense)
                if raw_dense_cos > 0.0:
                    dense_cos = raw_dense_cos

            # Combine signals for THIS turn (strictly independent of turn.index!)
            has_corroboration = bool(ent_hits or salient_terms or dense_cos >= 0.35 or anchor_cos >= 0.30)
            if not has_corroboration:
                continue

            blended = (
                0.50 * lexical_score
                + 0.32 * max(anchor_cos, dense_cos)
                + 0.18 * entity_score
            )
            turn_score = max(entity_score * 0.90, dense_cos * 0.95, blended)
            turn_score = max(0.0, min(1.0, turn_score))

            if best_assoc is None or turn_score > best_assoc.score:
                best_assoc = MultiTurnAssociation(
                    memory_id=mid,
                    score=round(turn_score, 6),
                    best_turn_index=turn.index,
                    best_turn_preview=turn_previews[t_pos],
                    entity_hits=tuple(ent_hits[:6]),
                    matched_terms=tuple(salient_terms[:6]),
                    lexical_score=round(lexical_score, 6),
                    anchor_cosine=round(anchor_cos, 6),
                    dense_cosine=round(dense_cos, 6),
                )

        if best_assoc is not None and best_assoc.score >= threshold:
            results[mid] = best_assoc

    return results


__all__ = [
    "DEFAULT_ANCHOR_VECTOR_DIM",
    "DEFAULT_MULTI_TURN_WINDOW_SIZE",
    "MAX_MULTI_TURN_WINDOW_SIZE",
    "MAX_WINDOW_SEARCH_TERMS",
    "MIN_MULTI_TURN_WINDOW_SIZE",
    "MULTI_TURN_ASSOC_THRESHOLD",
    "MultiTurnAssociation",
    "MultiTurnWindowPlan",
    "WindowTurn",
    "build_memory_haystack",
    "build_multi_turn_window",
    "clean_turn_text",
    "clear_multi_turn_anchor_cache",
    "cosine_similarity_vectors",
    "default_turn_tokenize",
    "extract_recent_turns_from_context",
    "extract_window_search_terms",
    "lightweight_anchor_vector",
    "prewarm_multi_turn_anchors",
    "score_candidates_across_turns",
]
