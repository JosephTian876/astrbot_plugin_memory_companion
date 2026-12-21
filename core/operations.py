from __future__ import annotations

import asyncio
import json
import threading
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from . import portable_stream
from .config import ConfigView
from .models import EntityRef, MemoryRecord, clean_text, json_loads
from .sensitive_data import redact_sensitive_value


PORTABLE_FORMAT = "astrbot-memory-jsonl"
PORTABLE_VERSION = 2
MAX_PORTABLE_BYTES = 64 * 1024 * 1024
MAX_PORTABLE_RECORDS = 200_000
PORTABLE_EXPORT_PAGE_SIZE = 500
PORTABLE_IMPORT_BATCH_SIZE = 200


PRESETS: dict[str, dict[str, Any]] = {
    "light": {
        "retrieval.mode": "basic",
        "retrieval.embedding_enabled": False,
        "retrieval_advanced.embedding_backfill_enabled": False,
        "knowledge_graph.enabled": False,
        "knowledge_graph.retrieval_expansion_enabled": False,
        "memory_injection.top_k": 4,
        "memory_injection.max_chars": 1400,
        "memory_injection.max_item_chars": 240,
        "context_orchestration.query_mode": "current_message",
        "memory_summary.min_events": 12,
        "memory_summary.trigger_event_count": 24,
    },
    "standard": {
        "retrieval.mode": "auto",
        "retrieval.embedding_enabled": False,
        "retrieval_advanced.embedding_backfill_enabled": True,
        "knowledge_graph.enabled": True,
        "knowledge_graph.retrieval_expansion_enabled": True,
        "memory_injection.top_k": 4,
        "memory_injection.max_chars": 1800,
        "memory_injection.max_item_chars": 240,
        "context_orchestration.query_mode": "current_message",
        "memory_summary.min_events": 8,
        "memory_summary.trigger_event_count": 12,
        "maintenance.memory_decay_enabled": True,
    },
    "companion": {
        "retrieval.mode": "auto",
        "retrieval.embedding_enabled": False,
        "retrieval_advanced.embedding_backfill_enabled": True,
        "knowledge_graph.enabled": True,
        "knowledge_graph.retrieval_expansion_enabled": True,
        "memory_injection.top_k": 8,
        "memory_injection.max_chars": 2400,
        "memory_injection.max_item_chars": 240,
        "context_orchestration.query_mode": "current_message",
        "context_orchestration_advanced.self_timeline_limit": 4,
        "context_orchestration_advanced.user_profile_limit": 2,
        "context_orchestration_advanced.current_window_limit": 3,
        "context_orchestration_advanced.conversation_summary_limit": 3,
        "context_orchestration_advanced.stable_memory_limit": 4,
        "memory_summary.min_events": 8,
        "memory_summary.trigger_event_count": 12,
        "private_companion_bridge.enabled": True,
        "private_companion_bridge.schedule_fast_context_enabled": True,
        "private_companion_bridge.outfit_fast_context_enabled": True,
        "private_companion_bridge.dedupe_prompt_context": True,
        "private_companion_bridge.prefer_memory_companion_memory": True,
        "private_companion_bridge.suppress_self_timeline_when_companion_seen": True,
        "private_companion_bridge.suppress_user_context_when_companion_seen": True,
        "maintenance.memory_decay_enabled": True,
    },
}


PRESET_LABELS = {
    "light": "轻量",
    "standard": "标准",
    "companion": "陪伴",
    "custom": "自定义",
}


CONFLICT_PLUGINS: dict[str, dict[str, str]] = {
    "astrbot_plugin_private_companion": {
        "level": "coordinated",
        "label": "PrivateCompanion",
        "reason": "已提供专用桥接和重复上下文抑制。",
    },
    "astrbot_plugin_livingmemory": {
        "level": "high",
        "label": "LivingMemory",
        "reason": "可能重复捕获、检索并注入长期记忆。",
    },
    "astrbot_plugin_memorix": {
        "level": "high",
        "label": "Memorix",
        "reason": "可能重复维护图谱、向量记忆和提示词注入。",
    },
    "astrbot_plugin_iris_memory": {
        "level": "high",
        "label": "Iris Memory",
        "reason": "可能重复生成画像、图谱和长期记忆注入。",
    },
    "astrbot_plugin_iris_chat_memory": {
        "level": "high",
        "label": "Iris 聊天记忆",
        "reason": "可能重复生成群聊画像和陪伴记忆。",
    },
    "astrbot_plugin_simple_memory": {
        "level": "high",
        "label": "LLM 简单记忆",
        "reason": "可能重复总结并注入长、中、短期记忆。",
    },
    "astrbot_plugin_simple_long_memory": {
        "level": "high",
        "label": "简单长期记忆",
        "reason": "可能重复写入和召回 AstrBot 知识库记忆。",
    },
    "astrbot_plugin_mnemosyne": {
        "level": "high",
        "label": "Mnemosyne",
        "reason": "可能重复执行向量召回和长期记忆注入。",
    },
    "astrbot_plugin_memos_integrator": {
        "level": "high",
        "label": "MemOS 集成",
        "reason": "可能重复捕获和注入持久化对话记忆。",
    },
    "astrbot_plugin_openviking_memory": {
        "level": "high",
        "label": "OpenViking Memory",
        "reason": "可能重复自动捕获、语义召回和跨空间注入。",
    },
    "astrbot_plugin_memory": {
        "level": "high",
        "label": "astrbot_plugin_memory",
        "reason": "可能重复维护画像、历史、备忘录和持久记忆。",
    },
    "astrbot_plugin_engram": {
        "level": "high",
        "label": "Engram",
        "reason": "可能重复运行长期记忆捕获和注入链。",
    },
    "astrbot_plugin_livelystate": {
        "level": "medium",
        "label": "角色状态记忆",
        "reason": "角色状态可能与 Bot 自我时间线或当前状态提示重复。",
    },
    "emotionai-pro": {
        "level": "medium",
        "label": "EmotionAI-Pro",
        "reason": "情绪和关系阶段可能被两个插件同时注入。",
    },
    "astrbot_plugin_angel_memory": {
        "level": "medium",
        "label": "天使之魂",
        "reason": "人格演化与自主记忆可能和陪伴记忆重复。",
    },
    "astrbot_plugin_self_evolution": {
        "level": "medium",
        "label": "自我进化",
        "reason": "人格演化和记忆沉淀可能重复进入提示词。",
    },
    "astrbot_plugin_xnbot": {
        "level": "medium",
        "label": "XNBot",
        "reason": "自带聊天流、记忆和状态系统，可能接管同一回复链。",
    },
}


def apply_preset(raw: dict[str, Any], name: str) -> dict[str, Any]:
    preset = clean_text(name, 40).lower()
    values = PRESETS.get(preset)
    if values is None:
        raise ValueError("preset must be light, standard or companion")
    for dotted, value in values.items():
        _set_dotted(raw, dotted, value)
    return {
        "preset": preset,
        "label": PRESET_LABELS[preset],
        "changed": dict(values),
        "preserved": [
            "memory_summary.provider_id",
            "memory_summary.fallback_provider_id",
            "memory_summary.private_provider_id",
            "memory_summary.private_fallback_provider_id",
            "memory_summary.group_provider_id",
            "memory_summary.group_fallback_provider_id",
            "retrieval.embedding_provider_id",
            "retrieval.rerank_provider_id",
        ],
    }


def detect_preset(config: ConfigView) -> str:
    for name, values in PRESETS.items():
        if all(config.get(dotted, object()) == expected for dotted, expected in values.items()):
            return name
    return "custom"


def persist_runtime_config(raw: dict[str, Any], updates: dict[str, Any]) -> str:
    save_config = getattr(raw, "save_config", None)
    if not callable(save_config):
        raise RuntimeError("AstrBot plugin configuration saving is unavailable")

    previous = dict(raw)
    raw.update(updates)
    try:
        save_config()
    except Exception:
        raw.clear()
        raw.update(previous)
        raise
    return str(getattr(raw, "config_path", ""))


async def persist_runtime_config_async(raw: dict[str, Any], updates: dict[str, Any]) -> str:
    """Persist runtime config off the event loop via save_config_async() or asyncio.to_thread()."""
    save_config_async = getattr(raw, "save_config_async", None)
    save_config = getattr(raw, "save_config", None)
    if not callable(save_config_async) and not callable(save_config):
        raise RuntimeError("AstrBot plugin configuration saving is unavailable")

    previous = dict(raw)
    raw.update(updates)
    try:
        if callable(save_config_async):
            await save_config_async()
        else:
            await asyncio.to_thread(save_config)
    except Exception:
        raw.clear()
        raw.update(previous)
        raise
    return str(getattr(raw, "config_path", ""))


def scan_plugin_conflicts(plugin_root: Path) -> list[dict[str, Any]]:
    plugins_dir = Path(plugin_root).resolve().parent
    if not plugins_dir.exists():
        return []
    found: list[dict[str, Any]] = []
    for path in plugins_dir.iterdir():
        if not path.is_dir():
            continue
        key = path.name.lower()
        definition = CONFLICT_PLUGINS.get(key)
        if definition is None:
            continue
        found.append(
            {
                "plugin_dir": path.name,
                "label": definition["label"],
                "level": definition["level"],
                "reason": definition["reason"],
                "enabled": None,
                "note": "检测到插件目录，未确认 AstrBot 运行时是否已启用。",
            }
        )
    rank = {"high": 0, "medium": 1, "coordinated": 2}
    found.sort(key=lambda item: (rank.get(str(item.get("level")), 9), str(item.get("label"))))
    return found


async def build_operational_report(service: Any) -> dict[str, Any]:
    stats = await service.store.stats()
    token = service.token_usage_summary()
    totals = token.get("totals") if isinstance(token.get("totals"), dict) else {}
    cache = dict(getattr(service, "_retrieval_result_cache_stats", {}) or {})
    hits = _int(cache.get("hits"))
    misses = _int(cache.get("misses"))
    requests = hits + misses
    calls = _int(totals.get("calls"))
    elapsed_ms = _int(totals.get("elapsed_ms"))
    conflicts = scan_plugin_conflicts(service.plugin_root)
    high_conflicts = [item for item in conflicts if item.get("level") == "high"]
    mode = clean_text(service.config.get("retrieval.mode", "auto"), 40) or "auto"
    embedding_enabled = service.config.bool("retrieval.embedding_enabled", False)
    rerank_diag: dict[str, Any] = {}
    diagnose_rerank = getattr(service, "diagnose_rerank_provider_status", None)
    if callable(diagnose_rerank):
        try:
            rerank_diag = dict(await diagnose_rerank() or {})
        except Exception:
            rerank_diag = {}
    rerank_reason = clean_text(rerank_diag.get("reason"), 60)
    configured_rerank_id = clean_text(service.config.get("retrieval.rerank_provider_id", ""), 160)
    warnings: list[str] = []
    if high_conflicts:
        warnings.append(f"检测到 {len(high_conflicts)} 个高风险记忆插件目录，请确认未重复启用注入。")
    if rerank_reason == "no_rerank_configured":
        warnings.append("当前检索模式启用了 Rerank，但 AstrBot 尚未配置任何可用重排 Provider；召回将回退 basic。")
    elif rerank_reason == "rerank_disabled_in_astrbot":
        warnings.append("指定的 Rerank Provider 在 AstrBot 模型配置中处于未启用状态（enable=false）；召回将回退 basic。")
    elif rerank_reason == "rerank_session_terminated":
        warnings.append("检测到已失效的旧 Rerank Provider 会话（热重载残留），当前无存活重排实例；请检查 AstrBot 重排 Provider 状态。")
    elif rerank_reason == "rerank_id_not_found":
        warnings.append(f"配置的重排 Provider ID（{configured_rerank_id}）未匹配任何存活实例；请在记忆面板下拉列表中选择正式 Provider ID。")
    elif rerank_reason == "rerank_model_ambiguous":
        warnings.append(f"配置的重排标识（{configured_rerank_id}）同时匹配到多个重排模型，请改填唯一的 Provider ID。")
    elif rerank_reason == "ready_via_model_name":
        resolved_id = clean_text(rerank_diag.get("resolved_provider_id"), 160)
        warnings.append(f"当前通过模型名兼容命中了重排 Provider（{resolved_id}），建议将 rerank_provider_id 改为正式 ID。")
    elif mode == "rerank" and not configured_rerank_id and not rerank_diag:
        warnings.append("当前强制 rerank 但未指定 Provider；将尝试自动探测，失败时回退 basic。")
    if embedding_enabled and not clean_text(service.config.get("retrieval.embedding_provider_id", ""), 160):
        warnings.append("Embedding 已启用但未指定 Provider，将依赖自动发现。")
    if calls <= 0:
        warnings.append("还没有模型调用统计，Token 与耗时结论暂无样本。")
    recovery_failure = (stats.get("wal") or {}).get("last_recovery_failure") or {}
    if isinstance(recovery_failure, dict) and recovery_failure:
        diagnostics = recovery_failure.get("diagnostics") or {}
        hint = clean_text(diagnostics.get("hint"), 400)
        reason = clean_text(recovery_failure.get("reason"), 80) or "database_unavailable"
        warnings.append(
            "记忆库最近一次写入被拒绝（原因码：%s）。%s"
            % (reason, hint or "请在面板重试，或检查数据目录权限与占用情况。")
        )
    return {
        "preset": detect_preset(service.config),
        "preset_label": PRESET_LABELS[detect_preset(service.config)],
        "retrieval": {
            "mode": mode,
            "embedding_enabled": embedding_enabled,
            "zero_external_retrieval_calls": mode == "basic" and not embedding_enabled,
            "last_path": dict(getattr(service, "_last_retrieval_path_info", {}) or {}),
            "rerank_diagnostics": rerank_diag,
        },
        "cache": {
            **cache,
            "requests": requests,
            "hit_rate": round(hits / requests, 4) if requests else None,
            "entries": len(getattr(service, "_retrieval_result_cache", {}) or {}),
        },
        "model_usage": {
            "calls": calls,
            "success": _int(totals.get("success")),
            "errors": _int(totals.get("errors")),
            "total_tokens": _int(totals.get("total_tokens")),
            "reported_tokens": _int(totals.get("reported_tokens")),
            "estimated_tokens": _int(totals.get("estimated_tokens")),
            "estimated_calls": _int(totals.get("estimated_calls")),
            "average_elapsed_ms": round(elapsed_ms / calls, 2) if calls else None,
            "by_task": token.get("by_task") if isinstance(token.get("by_task"), dict) else {},
        },
        "memory": stats,
        "conflicts": conflicts,
        "warnings": warnings,
        "benchmark_note": "不同插件尚未在同一模型、数据集和硬件下比较。",
    }


class PortableMemoryArchive:
    """Export/import portable JSONL archives.

    P5: import/export entry points accept a caller supplied path.  Until now
    only the config writer constrained paths, so a page API caller could point
    the importer at any file on disk.  allowed_roots keeps archives inside the
    plugin data directory (and its parent, so a backup exported to a sibling
    directory stays importable) while still allowing callers to widen the set
    explicitly.
    """

    def __init__(
        self,
        store: Any,
        data_dir: Path,
        allowed_roots: tuple[Path, ...] | None = None,
    ):
        self.store = store
        self.data_dir = Path(data_dir)
        self.export_dir = self.data_dir / "exports"
        if allowed_roots is None:
            allowed_roots = (self.data_dir, self.data_dir.parent)
        self.allowed_roots = tuple(Path(root).expanduser() for root in allowed_roots)

    def _resolved_root(self, root: Path) -> Path | None:
        try:
            return Path(root).expanduser().resolve(strict=False)
        except OSError:
            return None

    def _is_inside_allowed_roots(self, resolved: Path) -> bool:
        for root in self.allowed_roots:
            base = self._resolved_root(root)
            if base is None:
                continue
            if resolved == base or base in resolved.parents:
                return True
        return False

    @staticmethod
    def _clean_path_input(path: str) -> str:
        raw = clean_text(path, 1024)
        while len(raw) >= 2 and (
            (raw[0] == raw[-1] and raw[0] in {'"', "'"})
            or (raw[0] == "“" and raw[-1] == "”")
            or (raw[0] == "‘" and raw[-1] == "’")
        ):
            raw = raw[1:-1].strip()
        return raw

    def _allowed_roots_hint(self) -> str:
        roots: list[str] = []
        for root in self.allowed_roots:
            resolved = self._resolved_root(root)
            if resolved is None:
                continue
            label = str(resolved)
            if label not in roots:
                roots.append(label)
        return "；".join(roots[:2]) or str(self.data_dir)

    def _resolve_source_path(self, path: str) -> Path:
        """Resolve an archive path and refuse anything outside allowed roots."""
        raw = self._clean_path_input(path)
        if not raw:
            raise ValueError("请填写可移植档案路径（portable archive path is required）")
        if ".." in Path(raw.replace(chr(92), "/")).parts:
            raise ValueError("路径不能包含上级目录跳转（.. / two dots）")
        candidate = Path(raw).expanduser()
        if not candidate.is_absolute():
            # Relative archive paths are resolved against the plugin data dir,
            # never against whatever cwd the bot process happens to run in.
            candidate = self.data_dir / candidate
        try:
            resolved = candidate.resolve(strict=False)
        except OSError as exc:
            raise ValueError(
                f"路径无法解析（portable archive path cannot be resolved）: {clean_text(exc, 120)}"
            ) from exc
        if not self._is_inside_allowed_roots(resolved):
            raise ValueError(
                f"路径超出允许的插件数据目录范围（outside the plugin data directory），请将档案放到以下目录后重试：{self._allowed_roots_hint()}"
            )
        return resolved

    @staticmethod
    def _limits():
        return PORTABLE_FORMAT, PORTABLE_VERSION, MAX_PORTABLE_BYTES, MAX_PORTABLE_RECORDS

    async def export(self) -> dict[str, Any]:
        if not self._is_inside_allowed_roots(self.export_dir.resolve()):
            raise ValueError("导出目录不在允许的范围内。")
        if callable(getattr(self.store, "_read_conn_sync", None)):
            return await self.store._run_sync(self._export_snapshot)
        # Compatibility with hosts exposing only the paged public store API.
        with portable_stream.Writer(self.export_dir, *self._limits()) as writer:
            for kind, loader in (
                ("memory", self.store.list_memories), ("identity", self.store.list_identities),
                ("relationship", self.store.list_relationships), ("timeline", self.store.recent_timeline),
            ):
                offset = 0
                while True:
                    rows = await loader(limit=PORTABLE_EXPORT_PAGE_SIZE, offset=offset)
                    for row in rows:
                        writer.append(kind, self._memory_payload(row) if kind=="memory" else self._normalized_row(row))
                    offset += len(rows)
                    if len(rows) < PORTABLE_EXPORT_PAGE_SIZE:
                        break
            for kind, loader in (("acl_rule", self.store.list_acl_rules), ("acl_policy", self.store.list_acl_policies)):
                for row in await loader():
                    writer.append(kind, self._normalized_row(row))
            return writer.finish()

    def _export_snapshot(self):
        with portable_stream.Writer(self.export_dir, *self._limits()) as writer:
            return writer.snapshot(self)

    def preview(self, path: str) -> dict[str, Any]:
        resolved = self._resolve_source_path(path)
        header, counts, digest, uncertain = portable_stream.validate(resolved, *self._limits())
        return {
            "path": str(resolved), "format": header["format"], "version": header["version"],
            "exported_at": header.get("exported_at"), "counts": counts, "total_records": sum(counts.values()),
            "parts": len(header.get("parts", ())), "needs_review": uncertain, "digest": digest, "valid": True,
        }

    async def import_data(self, path: str, *, expected_digest: str = "") -> dict[str, Any]:
        resolved = self._resolve_source_path(path)
        if callable(getattr(self.store, "_transaction_sync", None)):
            cancel = threading.Event()
            try:
                return await self.store._run_sync(
                    portable_stream.import_snapshot, self, resolved, self._limits(), cancel, expected_digest
                )
            except asyncio.CancelledError:
                cancel.set()
                raise
        # Alternate public stores keep their own batch transaction contract.
        header, records = await asyncio.to_thread(self._read, str(resolved))
        backup = await self.store.backup_async(".before_portable_import")
        batch_id = await self.store.add_import_batch(
            source_plugin="portable_jsonl", source_path=str(resolved),
            mode=f"portable_v{header['version']}", stats={"preview_counts": header.get("counts", {})},
        )
        imported, skipped = Counter(), Counter()
        for start in range(0, len(records), PORTABLE_IMPORT_BATCH_SIZE):
            ops = []
            for item in records[start:start+PORTABLE_IMPORT_BATCH_SIZE]:
                kind = item["record_type"]
                op = self._import_operation(kind, item["data"], batch_id)
                if not op or (header["version"] == 1 and kind != "memory"):
                    skipped[kind] += 1
                    continue
                if header["version"] == 1:
                    op["record"].visibility = "internal"
                    op["record"].review_status = "pending"
                ops.append(op)
            for op, result in zip(ops, await self.store.import_batch_ops(ops), strict=True):
                (imported if result.get("ok") else skipped)[op["kind"]] += 1
        return {"path":str(resolved), "backup":str(backup), "batch_id":batch_id,
                "imported":dict(imported), "skipped":dict(skipped), "errors":[]}

    def _import_operation(
        self, kind: str, data: dict[str, Any], batch_id: str
    ) -> dict[str, Any] | None:
        """把一条导入记录转换为批量写入 op；无法导入的记录返回 None。"""
        if kind == "memory":
            record = self._memory_record(data, batch_id)
            if not record.content:
                return None
            return {"kind": "memory", "record": record}
        if kind == "identity":
            return {
                "kind": "identity",
                "params": {
                    "platform": clean_text(data.get("platform"), 80),
                    "entity": EntityRef(
                        kind=clean_text(data.get("entity_kind"), 40) or "user",
                        id=clean_text(data.get("entity_id"), 120),
                        name=clean_text(data.get("display_name"), 80),
                        role=clean_text(data.get("role"), 80) or "unknown",
                    ),
                    "aliases": self._list(data.get("aliases")),
                    "profile": self._dict(data.get("profile")),
                    "confidence": self._float(data.get("confidence"), 0.6),
                },
            }
        if kind == "relationship":
            return {
                "kind": "relationship",
                "params": {
                    "subject": EntityRef(
                        kind=clean_text(data.get("subject_kind"), 40),
                        id=clean_text(data.get("subject_id"), 120),
                        name=clean_text(data.get("subject_name"), 80),
                    ),
                    "object": EntityRef(
                        kind=clean_text(data.get("object_kind"), 40),
                        id=clean_text(data.get("object_id"), 120),
                        name=clean_text(data.get("object_name"), 80),
                    ),
                    "relation_type": clean_text(data.get("relation_type"), 80),
                    "scope": clean_text(data.get("scope"), 40),
                    "session_id": clean_text(data.get("session_id"), 200),
                    "group_id": clean_text(data.get("group_id"), 120),
                    "visibility": clean_text(data.get("visibility"), 40) or "internal",
                    "evidence": clean_text(data.get("evidence"), 1000),
                    "confidence": self._float(data.get("confidence"), 0.6),
                    "review_status": clean_text(data.get("review_status"), 40) or "auto",
                    "source_memory_id": clean_text(data.get("source_memory_id"), 120),
                    "metadata": self._dict(data.get("metadata")),
                },
            }
        if kind == "timeline":
            metadata = self._dict(data.get("metadata"))
            metadata.setdefault("message_id", clean_text(data.get("message_id") or data.get("id"), 120))
            metadata["portable_import_batch_id"] = batch_id
            return {
                "kind": "timeline",
                "params": {
                    "event_type": clean_text(data.get("event_type"), 80),
                    "session_id": clean_text(data.get("session_id"), 200),
                    "scope": clean_text(data.get("scope"), 40),
                    "subject_id": clean_text(data.get("subject_id"), 120),
                    "object_id": clean_text(data.get("object_id"), 120),
                    "content": clean_text(data.get("content"), 4000),
                    "metadata": metadata,
                    "occurred_at": clean_text(data.get("occurred_at"), 80),
                },
                "summarize": bool(clean_text(data.get("summarized_at"), 80)),
            }
        if kind == "acl_rule":
            return {
                "kind": "acl_rule",
                "params": {
                    "owner_scope": clean_text(data.get("owner_scope"), 40),
                    "owner_id": clean_text(data.get("owner_id"), 160),
                    "reader_scope": clean_text(data.get("reader_scope"), 40),
                    "reader_id": clean_text(data.get("reader_id"), 160),
                    "effect": clean_text(data.get("effect"), 20) or "allow",
                    "enabled": bool(data.get("enabled", True)),
                    "note": clean_text(data.get("note"), 300),
                },
            }
        if kind == "acl_policy":
            policy_values = {
                "window_scope": clean_text(data.get("window_scope"), 40),
                "window_id": clean_text(data.get("window_id"), 160),
                "read_mode": clean_text(data.get("read_mode"), 20),
                "share_mode": clean_text(data.get("share_mode"), 20),
            }
            for feature in ("capture_enabled", "recall_enabled"):
                if feature in data:
                    policy_values[feature] = data.get(feature)
            return {"kind": "acl_policy", "params": policy_values}
        return None

    @staticmethod
    def _normalized_row(row: dict[str, Any]) -> dict[str, Any]:
        result = dict(row)
        for key in ("metadata", "aliases", "profile"):
            if key in result:
                fallback: Any = [] if key == "aliases" else {}
                result[key] = json_loads(result[key], fallback) if isinstance(result[key], str) else result[key]
        return redact_sensitive_value(result)

    @staticmethod
    def _memory_payload(memory: MemoryRecord) -> dict[str, Any]:
        return redact_sensitive_value({
            "id": memory.id,
            "memory_type": memory.memory_type,
            "subject": {"kind": memory.subject.kind, "id": memory.subject.id, "name": memory.subject.name, "role": memory.subject.role},
            "object": {"kind": memory.object.kind, "id": memory.object.id, "name": memory.object.name, "role": memory.object.role},
            "owner_bot_id": memory.owner_bot_id,
            "subject_person_id": memory.subject_person_id,
            "identity_assurance": memory.identity_assurance,
            "validity_status": memory.validity_status,
            "valid_from": memory.valid_from,
            "valid_to": memory.valid_to,
            "salience": memory.salience,
            "durability": memory.durability,
            "sensitivity": memory.sensitivity,
            "canonical_key": memory.canonical_key,
            "scope": memory.scope,
            "session_id": memory.session_id,
            "platform": memory.platform,
            "message_id": memory.message_id,
            "group_id": memory.group_id,
            "visibility": memory.visibility,
            "sayability": memory.sayability,
            "reality_level": memory.reality_level,
            "lifecycle": memory.lifecycle,
            "content": memory.content,
            "evidence": memory.evidence,
            "confidence": memory.confidence,
            "importance": memory.importance,
            "review_status": memory.review_status,
            "tags": memory.tags,
            "metadata": memory.metadata,
            "created_at": memory.created_at,
            "updated_at": memory.updated_at,
            "occurred_at": memory.occurred_at,
            "last_accessed_at": memory.last_accessed_at,
            "access_count": memory.access_count,
            "last_injected_at": memory.last_injected_at,
            "injection_count": memory.injection_count,
            "reinforcement_score": memory.reinforcement_score,
            "source_plugin": memory.source_plugin,
            "content_fingerprint": memory.content_fingerprint,
            "merged_count": memory.merged_count,
            "supersedes_id": memory.supersedes_id,
        })

    @classmethod
    def _memory_record(cls, data: dict[str, Any], batch_id: str) -> MemoryRecord:
        subject = cls._dict(data.get("subject"))
        object_ = cls._dict(data.get("object"))
        return MemoryRecord(
            id=clean_text(data.get("id"), 120),
            memory_type=clean_text(data.get("memory_type"), 80) or "imported_memory",
            subject=EntityRef(
                kind=clean_text(subject.get("kind"), 40) or "user",
                id=clean_text(subject.get("id"), 120),
                name=clean_text(subject.get("name"), 80),
                role=clean_text(subject.get("role"), 80) or "unknown",
            ),
            object=EntityRef(
                kind=clean_text(object_.get("kind"), 40) or "session",
                id=clean_text(object_.get("id"), 120),
                name=clean_text(object_.get("name"), 80),
                role=clean_text(object_.get("role"), 80) or "unknown",
            ),
            owner_bot_id=clean_text(data.get("owner_bot_id"), 120),
            subject_person_id=clean_text(data.get("subject_person_id"), 160),
            identity_assurance=clean_text(data.get("identity_assurance"), 40),
            validity_status=clean_text(data.get("validity_status"), 40) or "active",
            valid_from=clean_text(data.get("valid_from"), 80),
            valid_to=clean_text(data.get("valid_to"), 80),
            salience=cls._float(data.get("salience"), 0.3),
            durability=clean_text(data.get("durability"), 40) or "normal",
            sensitivity=clean_text(data.get("sensitivity"), 40) or "private",
            canonical_key=clean_text(data.get("canonical_key"), 160),
            scope=clean_text(data.get("scope"), 40),
            session_id=clean_text(data.get("session_id"), 200),
            platform=clean_text(data.get("platform"), 80),
            message_id=clean_text(data.get("message_id"), 120),
            group_id=clean_text(data.get("group_id"), 120),
            visibility=clean_text(data.get("visibility"), 40) or "internal",
            sayability=clean_text(data.get("sayability"), 40) or "indirect",
            reality_level=clean_text(data.get("reality_level"), 60) or "imported_summary",
            lifecycle=clean_text(data.get("lifecycle"), 60) or "stable_memory",
            content=clean_text(data.get("content"), 4000),
            evidence=clean_text(data.get("evidence"), 4000),
            confidence=cls._float(data.get("confidence"), 0.5),
            importance=cls._float(data.get("importance"), 0.3),
            review_status=clean_text(data.get("review_status"), 40) or "auto",
            tags=cls._list(data.get("tags")),
            metadata=cls._dict(data.get("metadata")),
            created_at=clean_text(data.get("created_at"), 80),
            updated_at=clean_text(data.get("updated_at"), 80),
            occurred_at=clean_text(data.get("occurred_at"), 80),
            last_accessed_at=clean_text(data.get("last_accessed_at"), 80),
            access_count=_int(data.get("access_count")),
            last_injected_at=clean_text(data.get("last_injected_at"), 80),
            injection_count=max(0, _int(data.get("injection_count"))),
            reinforcement_score=cls._float(data.get("reinforcement_score"), 0.0),
            source_plugin=clean_text(data.get("source_plugin"), 120) or "portable_import",
            import_batch_id=batch_id,
            content_fingerprint=clean_text(data.get("content_fingerprint"), 80),
            merged_count=max(1, _int(data.get("merged_count"), 1)),
            supersedes_id=clean_text(data.get("supersedes_id"), 120),
        )

    @staticmethod
    def _list(value: Any) -> list[Any]:
        if isinstance(value, list):
            return value
        parsed = json_loads(value, []) if isinstance(value, str) else []
        return parsed if isinstance(parsed, list) else []

    @staticmethod
    def _dict(value: Any) -> dict[str, Any]:
        if isinstance(value, dict):
            return value
        parsed = json_loads(value, {}) if isinstance(value, str) else {}
        return parsed if isinstance(parsed, dict) else {}

    @staticmethod
    def _float(value: Any, default: float) -> float:
        try:
            return max(0.0, min(1.0, float(value)))
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _read(path: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Compatibility reader for callers requesting an in-memory list."""
        with tempfile.TemporaryFile() as spool:
            header, _, _, _ = portable_stream.validate(
                Path(path).resolve(), *PortableMemoryArchive._limits(), spool=spool
            )
            return header, [json.loads(line) for line in spool]


def _set_dotted(raw: dict[str, Any], dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    target = raw
    for part in parts[:-1]:
        child = target.get(part)
        if not isinstance(child, dict):
            child = {}
            target[part] = child
        target = child
    target[parts[-1]] = value


def _int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default
