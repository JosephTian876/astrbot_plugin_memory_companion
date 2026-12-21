"""Fast off-loop near-duplicate content collapsing for retrieval candidates.

Precomputes whitespace-stripped text once, short-circuits exact duplicates in
O(1) across the entire pool, and bounds fuzzy ``SequenceMatcher`` work to the
top ``max_fuzzy_candidates`` entries via exact length-ratio pruning, a
stop-shingle-bounded character-trigram inverted index, and ``quick_ratio``.
"""

from __future__ import annotations

import asyncio
import difflib
import re
from typing import Any

_DEDUPE_WHITESPACE_RE = re.compile(r"\s+")
DEDUPE_OFFLOAD_MIN_ITEMS = 32
DEDUPE_MAX_FUZZY_CANDIDATES = 120
DEDUPE_MAX_POSTING_LIST = 12
DEDUPE_MAX_FUZZY_COMPARISONS_PER_ITEM = 8
DEDUPE_MAX_TOTAL_FUZZY_COMPARISONS = 1024
DEDUPE_MAX_SHINGLE_CHARS = 360


def content_dedupe_shingles(text: str) -> set[str]:
    """Build character trigrams for fast candidate pre-filtering."""
    sample = text if len(text) <= DEDUPE_MAX_SHINGLE_CHARS else text[:DEDUPE_MAX_SHINGLE_CHARS]
    length = len(sample)
    if length < 4:
        return set()
    return {sample[i : i + 3] for i in range(length - 2)}


def dedupe_by_content(
    ranked: list[Any],
    ratio_threshold: float,
    *,
    max_fuzzy_candidates: int = DEDUPE_MAX_FUZZY_CANDIDATES,
) -> list[Any]:
    """Collapse near-identical memory contents, keeping the highest-scoring item in-place."""
    if len(ranked) < 2 or ratio_threshold <= 0:
        return ranked

    threshold = min(1.0, float(ratio_threshold))
    exact_only = threshold >= 1.0
    use_shingle_index = not exact_only and threshold > 0.45
    fuzzy_limit = max(0, int(max_fuzzy_candidates or 0))
    min_jaccard = max(0.15, (2.5 * threshold) - 1.65) if use_shingle_index else 0.0

    kept: list[Any] = []
    kept_texts: list[str] = []
    kept_lens: list[int] = []
    kept_shingles: list[set[str]] = []
    exact_index: dict[str, int] = {}
    shingle_postings: dict[str, list[int] | None] = {}
    short_indices: list[int] = []
    total_fuzzy_checks = 0
    ws_sub = _DEDUPE_WHITESPACE_RE.sub
    _MISSING: Any = object()

    def _index_kept(idx: int, content: str, length: int, shingles: set[str]) -> None:
        exact_index[content] = idx
        if not use_shingle_index or idx >= fuzzy_limit:
            return
        if length < 4:
            short_indices.append(idx)
            return
        for shingle in shingles:
            posting = shingle_postings.get(shingle, _MISSING)
            if posting is _MISSING:
                shingle_postings[shingle] = [idx]
            elif posting is not None:
                if len(posting) >= DEDUPE_MAX_POSTING_LIST:
                    shingle_postings[shingle] = None
                else:
                    posting.append(idx)

    for rank_pos, item in enumerate(ranked):
        raw_content = getattr(item.memory, "content", "") or ""
        content = ws_sub("", raw_content)
        if not content:
            if rank_pos < fuzzy_limit:
                kept_texts.append("")
                kept_lens.append(0)
                kept_shingles.append(set())
            kept.append(item)
            continue

        dup_idx = exact_index.get(content)
        if dup_idx is not None:
            if (item.score or 0.0) > (kept[dup_idx].score or 0.0):
                kept[dup_idx] = item
            continue

        if exact_only or rank_pos >= fuzzy_limit:
            exact_index[content] = len(kept)
            kept.append(item)
            continue

        if not kept:
            length = len(content)
            shingles = content_dedupe_shingles(content) if use_shingle_index else set()
            kept.append(item)
            kept_texts.append(content)
            kept_lens.append(length)
            kept_shingles.append(shingles)
            _index_kept(0, content, length, shingles)
            continue

        length = len(content)
        shingles = content_dedupe_shingles(content) if use_shingle_index else set()
        matched_idx: int | None = None

        if total_fuzzy_checks < DEDUPE_MAX_TOTAL_FUZZY_COMPARISONS:
            candidates: list[int]
            if use_shingle_index:
                if length < 4:
                    candidates = short_indices
                else:
                    hit_counts: dict[int, int] = {}
                    for shingle in shingles:
                        posting = shingle_postings.get(shingle)
                        if not posting:
                            continue
                        for kept_idx in posting:
                            hit_counts[kept_idx] = hit_counts.get(kept_idx, 0) + 1
                    if hit_counts:
                        min_hits = 2 if len(shingles) >= 10 else 1
                        filtered_hits = (
                            [pair for pair in hit_counts.items() if pair[1] >= min_hits]
                            if min_hits > 1
                            else list(hit_counts.items())
                        )
                        if len(filtered_hits) > DEDUPE_MAX_FUZZY_COMPARISONS_PER_ITEM:
                            filtered_hits.sort(key=lambda pair: (-pair[1], pair[0]))
                            filtered_hits = filtered_hits[:DEDUPE_MAX_FUZZY_COMPARISONS_PER_ITEM]
                        else:
                            filtered_hits.sort(key=lambda pair: pair[0])
                        candidates = [kept_idx for kept_idx, _hits in filtered_hits]
                    else:
                        candidates = []
            else:
                candidates = list(range(min(len(kept), fuzzy_limit)))

            matcher: difflib.SequenceMatcher[str] | None = None
            shingle_len = len(shingles)
            for kept_idx in candidates:
                if total_fuzzy_checks >= DEDUPE_MAX_TOTAL_FUZZY_COMPARISONS:
                    break
                other_len = kept_lens[kept_idx]
                if other_len <= 0:
                    continue
                min_len = length if length < other_len else other_len
                if (2.0 * min_len) < threshold * (length + other_len):
                    continue
                if use_shingle_index and length >= 4 and other_len >= 4:
                    other_shingles = kept_shingles[kept_idx]
                    if shingle_len and other_shingles:
                        overlap = len(shingles & other_shingles)
                        union = shingle_len + len(other_shingles) - overlap
                        if union > 0 and (overlap / union) < min_jaccard:
                            continue
                other_content = kept_texts[kept_idx]
                try:
                    if matcher is None:
                        matcher = difflib.SequenceMatcher(None, other_content, content)
                    else:
                        matcher.set_seq1(other_content)
                    if matcher.quick_ratio() < threshold:
                        continue
                    total_fuzzy_checks += 1
                    ratio = matcher.ratio()
                except Exception:
                    ratio = 0.0
                if ratio >= threshold:
                    matched_idx = kept_idx
                    break

        if matched_idx is None:
            new_idx = len(kept)
            kept.append(item)
            kept_texts.append(content)
            kept_lens.append(length)
            kept_shingles.append(shingles)
            _index_kept(new_idx, content, length, shingles)
        elif (item.score or 0.0) > (kept[matched_idx].score or 0.0):
            old_content = kept_texts[matched_idx]
            if exact_index.get(old_content) == matched_idx:
                exact_index.pop(old_content, None)
            kept[matched_idx] = item
            kept_texts[matched_idx] = content
            kept_lens[matched_idx] = length
            kept_shingles[matched_idx] = shingles
            _index_kept(matched_idx, content, length, shingles)
    return kept


async def dedupe_by_content_async(
    ranked: list[Any],
    ratio_threshold: float,
    *,
    max_fuzzy_candidates: int = DEDUPE_MAX_FUZZY_CANDIDATES,
) -> list[Any]:
    """Run content deduplication off the event loop for non-trivial candidate pools."""
    if len(ranked) < 2 or ratio_threshold <= 0:
        return ranked
    if len(ranked) < DEDUPE_OFFLOAD_MIN_ITEMS:
        return dedupe_by_content(ranked, ratio_threshold, max_fuzzy_candidates=max_fuzzy_candidates)
    return await asyncio.to_thread(
        dedupe_by_content,
        list(ranked),
        ratio_threshold,
        max_fuzzy_candidates=max_fuzzy_candidates,
    )
