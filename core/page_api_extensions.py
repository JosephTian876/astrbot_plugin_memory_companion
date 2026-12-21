"""Modular extensions for page_api search aliases and core-memory panel endpoints."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from typing import Any

from .astrbot_compat import logger
from .models import clean_text
from .store import MemoryStoreUnavailableError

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
    "memory_summary.failure_circuit_threshold": (
        "总结接口熔断阈值",
        "总结熔断",
        "全局熔断",
        "402熔断",
        "惊群保护",
        "failure_circuit_threshold",
    ),
    "memory_summary.max_transient_retries": (
        "单批瞬时故障重试上限",
        "瞬时重试上限",
        "防无限重试",
        "max_transient_retries",
    ),
    "memory_summary.quarantine_max_auto_requeues": (
        "隔离批次最大自动重排轮次",
        "自动重排上限",
        "毒丸批次",
        "quarantine_max_auto_requeues",
    ),
    "memory_summary.daily_max_calls": (
        "全局每日总结调用上限",
        "每日调用上限",
        "每日次数上限",
        "防烧额度",
        "daily_max_calls",
    ),
    "memory_summary.daily_max_tokens": (
        "全局每日总结 Token 上限",
        "每日Token上限",
        "每日预算刹车",
        "防烧Token",
        "daily_max_tokens",
    ),
}


def core_memory_time_flags(record: Any) -> tuple[bool, bool]:
    """Return ``(expired, not_yet_active)`` from valid_from / valid_to / expires_at."""
    metadata = record.metadata if isinstance(record.metadata, dict) else {}
    now = datetime.now(timezone.utc)
    expired = False
    not_yet_active = False
    for raw, is_end in (
        (getattr(record, "valid_from", ""), False),
        (getattr(record, "valid_to", ""), True),
        (metadata.get("expires_at", ""), True),
    ):
        text = clean_text(raw, 80)
        if not text:
            continue
        try:
            bound = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            continue
        if bound.tzinfo is None:
            bound = bound.replace(tzinfo=timezone.utc)
        if is_end and now >= bound:
            expired = True
        elif not is_end and now < bound:
            not_yet_active = True
    return expired, not_yet_active


def build_core_memory_payload(record: Any) -> dict[str, Any]:
    metadata = record.metadata if isinstance(record.metadata, dict) else {}
    owner_bot_id = clean_text(metadata.get("owner_bot_id") or record.owner_bot_id, 120)
    try:
        priority = max(0, min(100, int(metadata.get("core_priority", 50))))
    except (TypeError, ValueError):
        priority = 50
    try:
        revision = max(0, int(metadata.get("core_revision") or 0))
    except (TypeError, ValueError):
        revision = 0
    expired, not_yet_active = core_memory_time_flags(record)
    return {
        "id": clean_text(record.id, 120),
        "label": clean_text(metadata.get("core_label"), 80),
        "content": record.content,
        "kind": clean_text(metadata.get("core_kind"), 32) or "fact",
        "scope": clean_text(metadata.get("core_scope"), 24) or "global",
        "target_id": clean_text(metadata.get("target_id"), 160),
        "target_name": clean_text(getattr(record.subject, "name", ""), 80),
        "bot_id": "" if owner_bot_id == "self" else owner_bot_id,
        "persona_id": clean_text(metadata.get("persona_id"), 120),
        "platform": clean_text(record.platform, 80),
        "session_id": clean_text(record.session_id, 220),
        "priority": priority,
        "enabled": metadata.get("core_enabled", True) is True,
        "revision": revision,
        "managed_by": clean_text(metadata.get("managed_by"), 48),
        "source_plugin": clean_text(getattr(record, "source_plugin", ""), 80),
        "expired": expired,
        "not_yet_active": not_yet_active,
        "valid_from": clean_text(record.valid_from, 80),
        "valid_to": clean_text(record.valid_to, 80),
        "updated_at": clean_text(record.updated_at, 80),
    }


async def handle_core_memory_list(api: Any, req: Any):
    try:
        records = await api.plugin.service.list_core_memory_blocks(include_expired=True)
    except TypeError:
        records = await api.plugin.service.list_core_memory_blocks()
    scope = clean_text(req.args.get("scope", ""), 24).lower()
    target_id = clean_text(req.args.get("target_id", ""), 160)
    blocks = [api._core_memory_payload(record) for record in records]
    if scope:
        blocks = [block for block in blocks if block["scope"] == scope]
    if target_id:
        blocks = [block for block in blocks if block["target_id"] == target_id]
    return api._ok({"blocks": blocks})


async def handle_core_memory_distill_preview(api: Any, req: Any):
    raw_max = req.args.get("max_blocks", "") if hasattr(req, "args") else ""
    raw_sal = req.args.get("min_salience", "") if hasattr(req, "args") else ""
    kwargs: dict[str, Any] = {}
    if clean_text(raw_max, 16):
        try:
            kwargs["max_blocks"] = max(1, min(50, int(raw_max)))
        except (TypeError, ValueError):
            return api._err("invalid_max_blocks", 400)
    if clean_text(raw_sal, 16):
        try:
            kwargs["min_salience"] = max(0.0, min(1.0, float(raw_sal)))
        except (TypeError, ValueError):
            return api._err("invalid_min_salience", 400)
    try:
        result = await api.plugin.service.preview_core_memory_distillation(**kwargs)
    except MemoryStoreUnavailableError as exc:
        logger.warning("[MemoryCompanion] 预览核心记忆提炼时记忆库不可读 reason=%s", exc.reason or "unknown")
        return api._err(
            f"预览失败：{api._database_unavailable_message(exc)}",
            503,
            extra={"code": "database_unavailable", "reason": exc.reason or "database_unavailable", "detail": exc.diagnostics},
        )
    except sqlite3.Error as exc:
        logger.exception("[MemoryCompanion] 预览核心记忆提炼时 SQLite 读取异常")
        return api._err(f"预览失败：记忆库读取异常（{clean_text(exc, 300)}）", 503, extra={"code": "database_error"})
    if result.get("ok"):
        return api._ok(result)
    code = clean_text(result.get("code"), 80) or "core_memory_distill_preview_failed"
    return api._err(code, 400)


async def handle_core_memory_distill(api: Any):
    payload = await api._json()
    kwargs: dict[str, Any] = {}
    if isinstance(payload, dict):
        if payload.get("max_blocks") not in (None, ""):
            try:
                kwargs["max_blocks"] = max(1, min(50, int(payload.get("max_blocks"))))
            except (TypeError, ValueError):
                return api._err("invalid_max_blocks", 400)
        if payload.get("min_salience") not in (None, ""):
            try:
                kwargs["min_salience"] = max(0.0, min(1.0, float(payload.get("min_salience"))))
            except (TypeError, ValueError):
                return api._err("invalid_min_salience", 400)
    try:
        result = await api.plugin.service.distill_core_memory_blocks(**kwargs)
    except MemoryStoreUnavailableError as exc:
        logger.warning("[MemoryCompanion] 提炼核心记忆时记忆库不可写 reason=%s", exc.reason or "unknown")
        return api._err(
            f"提炼失败：{api._database_unavailable_message(exc)}",
            503,
            extra={"code": "database_unavailable", "reason": exc.reason or "database_unavailable", "detail": exc.diagnostics},
        )
    except sqlite3.Error as exc:
        logger.exception("[MemoryCompanion] 提炼核心记忆时 SQLite 写入异常")
        return api._err(f"提炼失败：记忆库写入异常（{clean_text(exc, 300)}）", 503, extra={"code": "database_error"})
    if result.get("ok"):
        return api._ok(result)
    code = clean_text(result.get("code"), 80) or "core_memory_distill_failed"
    status = 409 if code in {"revision_conflict", "memory_type_conflict", "label_conflict"} else 400
    return api._err(code, status)


async def handle_core_memory_upsert(api: Any):
    payload = await api._json()
    if isinstance(payload, dict):
        payload = dict(payload)
        payload["managed_by"] = "memory_panel"
    try:
        result = await api.plugin.service.save_core_memory_block(payload)
    except MemoryStoreUnavailableError as exc:
        logger.warning("[MemoryCompanion] 保存核心记忆时记忆库不可写 reason=%s", exc.reason or "unknown")
        return api._err(
            f"保存失败：{api._database_unavailable_message(exc)}",
            503,
            extra={"code": "database_unavailable", "reason": exc.reason or "database_unavailable", "detail": exc.diagnostics},
        )
    except sqlite3.Error as exc:
        logger.exception("[MemoryCompanion] 保存核心记忆时 SQLite 写入异常")
        return api._err(f"保存失败：记忆库写入异常（{clean_text(exc, 300)}）", 503, extra={"code": "database_error"})
    if result.get("ok"):
        return api._ok(result)
    code = clean_text(result.get("code"), 80) or "core_memory_save_failed"
    status = 409 if code in {"revision_conflict", "memory_type_conflict", "label_conflict"} else 400
    return api._err(code, status)
