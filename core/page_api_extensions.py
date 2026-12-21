"""Modular extensions for page_api search aliases and core-memory panel endpoints."""

from __future__ import annotations

EXTRA_CONFIG_SEARCH_ALIASES: dict[str, tuple[str, ...]] = {
    "memory_summary.private_coalesce_quiet_seconds": (
        "私聊合批",
        "连发气泡合批",
        "私聊静默合批",
        "private_coalesce",
        "private_coalesce_quiet_seconds",
    ),
    "memory_summary.topic_segmentation_enabled": (
        "主题分段",
        "话题分段",
        "穿插话题拆分",
        "topic_segments",
        "topic_segmentation_enabled",
    ),
}
