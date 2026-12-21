"""Lossless exact-math acceleration helpers for vector view scoring and selection patching."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

MAX_INCREMENTAL_SELECTION_PATCH_ROWS = 256


def score_view_block_array(
    np: Any,
    parent_mat: Any,
    parent_dtype: str,
    indices: Any,
    count: int,
    query: Sequence[float],
    strip_rows: int,
) -> Any:
    """Score a ``VectorBlock`` view over ``parent_mat`` without lossy approximations.

    For dense non-slice views (>=35% of parent rows), multiplying the contiguous
    parent matrix directly and indexing the tiny 1D result vector avoids copying
    ``O(count * dim)`` matrix rows on every query while remaining mathematically
    equivalent to row-gathered dot products.
    """
    parent_rows = int(parent_mat.shape[0])
    dense_view = (not isinstance(indices, slice)) and parent_rows > 0 and (count * 100 >= parent_rows * 35)
    if parent_dtype == "<f8":
        q64 = np.asarray(query, dtype=np.float64)
        if dense_view:
            return (parent_mat @ q64)[indices]
        if isinstance(indices, slice) or count <= strip_rows:
            return parent_mat[indices] @ q64
        out64 = np.empty(count, dtype=np.float64)
        for start in range(0, count, strip_rows):
            end = min(count, start + strip_rows)
            out64[start:end] = parent_mat[indices[start:end]] @ q64
        return out64

    q32 = np.asarray(query, dtype=np.float32)
    if isinstance(indices, slice):
        sub = parent_mat[indices]
        if sub.dtype == np.float32:
            return sub @ q32
        if count <= strip_rows:
            return sub.astype(np.float32, copy=False) @ q32
        out32 = np.empty(count, dtype=np.float32)
        for start in range(0, count, strip_rows):
            end = min(count, start + strip_rows)
            out32[start:end] = sub[start:end].astype(np.float32, copy=False) @ q32
        return out32

    if dense_view and parent_mat.dtype == np.float32:
        return (parent_mat @ q32)[indices]
    if count <= strip_rows:
        strip = parent_mat[indices]
        if strip.dtype != np.float32:
            strip = strip.astype(np.float32, copy=False)
        return strip @ q32
    out32 = np.empty(count, dtype=np.float32)
    for start in range(0, count, strip_rows):
        end = min(count, start + strip_rows)
        strip = parent_mat[indices[start:end]]
        if strip.dtype != np.float32:
            strip = strip.astype(np.float32, copy=False)
        out32[start:end] = strip @ q32
    return out32


def patch_selection_cache_entry(
    corpus: Any,
    prev_entry: Any,
    changed_ids: Sequence[str],
    eligible: Callable[[Any], bool],
    selection_time: float,
    *,
    entry_cls: type[Any],
    next_boundary_fn: Callable[[Any, float], float],
) -> Any:
    """Incrementally update a cached scope selection for a small corpus delta.

    Soundness contract: caller MUST verify ``acl_rev`` is unchanged and
    ``prev_entry.built_at <= selection_time < prev_entry.valid_until`` so every
    unchanged entry's eligibility and bitemporal validity remain mathematically
    invariant.
    """
    changed_set = set(changed_ids)
    kept: list[str] = [
        mid
        for mid in prev_entry.selected_ids
        if mid not in changed_set and mid in corpus.entries
    ]
    valid_until = prev_entry.valid_until
    seen_changed: set[str] = set()
    for mid in changed_ids:
        if not mid or mid in seen_changed:
            continue
        seen_changed.add(mid)
        entry = corpus.entries.get(mid)
        if entry is None:
            continue
        valid_until = min(valid_until, next_boundary_fn(entry, selection_time))
        if eligible(entry.memory):
            kept.append(mid)
    total_entries = len(corpus.entries)
    unauthorized = max(0, total_entries - len(kept))
    return entry_cls(
        built_at=selection_time,
        valid_until=valid_until,
        selected_ids=tuple(kept),
        candidates_count=len(kept),
        unauthorized_count=unauthorized,
    )


__all__ = [
    "MAX_INCREMENTAL_SELECTION_PATCH_ROWS",
    "patch_selection_cache_entry",
    "score_view_block_array",
]
