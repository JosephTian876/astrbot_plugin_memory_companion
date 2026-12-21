"""Server-side core-memory panel distillation planner and executor with strict 6-tuple isolation."""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from typing import Any

from ..core_memory_guard import enforce_block_char_limit, filter_core_memory_text
from ..identity import canonical_user_id, session_target_id
from ..memory_lifecycle import open_loop_expired
from ..memory_revision import current_memory
from ..models import MemoryRecord, clean_text, is_memory_placeholder
from ..visibility import _platform_family


class ServiceCoreDistillPanelMixin:
    """Isolated 6-tuple core-memory distillation preview & write helpers for the WebUI panel."""

    @staticmethod
    def _core_distill_owner(record: MemoryRecord) -> tuple[str, str, str, str, str, str] | None:
        """Identify the original visibility boundary before promoting a fact."""
        scope = clean_text(record.scope, 24).lower()
        visibility = clean_text(record.visibility, 40).lower()
        allowed = {
            "global": {"bot_self"},
            "private": {"private_pair", "bot_self"},
            "group": {"group_public", "bot_self"},
        }
        if visibility not in allowed.get(scope, set()):
            return None
        metadata = record.metadata if isinstance(record.metadata, dict) else {}
        bot_id = clean_text(record.owner_bot_id, 120)
        metadata_bot_id = clean_text(metadata.get("owner_bot_id"), 120)
        platform = _platform_family(record.platform)
        if (
            not bot_id or bot_id == "self" or not platform or bot_id.casefold() == platform
            or (metadata_bot_id and metadata_bot_id != bot_id)
        ):
            return None
        if len(platform) > 80:
            return None
        if scope == "private":
            target_id = canonical_user_id(session_target_id(record.session_id, "private"))
            if not target_id:
                return None
        elif scope == "group":
            target_id = clean_text(record.group_id, 160)
            session_target = session_target_id(record.session_id, "group")
            if not target_id or (session_target and session_target != target_id):
                return None
        else:
            if clean_text(record.sensitivity, 24).lower() == "private":
                return None
            placeholders = {"", "self", "bot", "bot_self", "unknown", "role", "none", "null"}
            for entity in (record.subject, record.object):
                if entity is None:
                    continue
                if clean_text(getattr(entity, "kind", ""), 24).lower() == "user":
                    entity_id = clean_text(getattr(entity, "id", ""), 160)
                    if entity_id and entity_id.casefold() not in placeholders:
                        return None
            for key in ("user_id", "participant_user_id"):
                user_val = clean_text(metadata.get(key), 160)
                if user_val and user_val.casefold() not in placeholders:
                    return None
            target_id = ""
        persona_id = clean_text(metadata.get("persona_id"), 120)
        session_id = clean_text(record.session_id, 220)
        return scope, target_id, bot_id, platform, persona_id, session_id

    @classmethod
    def _core_distill_skip_reason(cls, record: MemoryRecord) -> str:
        """Classify why a source memory was excluded by _core_distill_source_owner."""
        from ..retrieval import RetrievalEngine

        if (
            record.memory_type == "core_memory"
            or record.lifecycle not in {"stable_memory", "working_memory", ""}
            or record.review_status in {"pending", "rejected"}
            or not current_memory(record)
            or open_loop_expired(record)
            or is_memory_placeholder(record)
            or not RetrievalEngine._profile_retrieval_decision(record)[0]
        ):
            return "inactive_or_core"
        sensitivity = clean_text(record.sensitivity, 24).lower()
        if sensitivity == "restricted":
            return "restricted_or_internal"
        scope = clean_text(record.scope, 24).lower()
        if scope not in {"global", "private", "group"}:
            return "unknown_or_invalid_scope"
        visibility = clean_text(record.visibility, 40).lower()
        allowed = {
            "global": {"bot_self"},
            "private": {"private_pair", "bot_self"},
            "group": {"group_public", "bot_self"},
        }
        if visibility not in allowed[scope]:
            return "restricted_or_internal"
        if scope == "global" and sensitivity == "private":
            return "restricted_or_internal"
        return "unverified_owner"

    @staticmethod
    def _core_distill_target_name(scope: str, target_id: str, rows: list[MemoryRecord]) -> str:
        """Resolve a display name only when an entity ID matches the verified target_id."""
        if not target_id or scope not in {"private", "group"}:
            return ""
        expected_kind = "user" if scope == "private" else "group"
        for record in rows:
            for entity in (record.subject, record.object):
                if entity is None:
                    continue
                if clean_text(getattr(entity, "kind", ""), 24).lower() != expected_kind:
                    continue
                entity_id = clean_text(getattr(entity, "id", ""), 160)
                if scope == "private":
                    entity_id = canonical_user_id(entity_id)
                if entity_id != target_id:
                    continue
                name = clean_text(getattr(entity, "name", ""), 80)
                if name and name != target_id:
                    return name
        return ""

    def _core_memory_write_guardrails(self) -> tuple[Any, int]:
        """Read configured core-memory filter regexes and per-block char limit safely."""
        cfg = getattr(self, "config", None)
        cfg_get = getattr(cfg, "get", None)
        cfg_int = getattr(cfg, "int", None)
        filter_patterns = cfg_get("core_memory.content_filter_patterns", "") if callable(cfg_get) else ""
        max_block_chars = 0
        if callable(cfg_int):
            try:
                max_block_chars = max(0, int(cfg_int("core_memory.max_block_chars", 0)))
            except (TypeError, ValueError):
                max_block_chars = 0
        elif callable(cfg_get):
            try:
                max_block_chars = max(0, int(cfg_get("core_memory.max_block_chars", 0) or 0))
            except (TypeError, ValueError):
                max_block_chars = 0
        return filter_patterns, max_block_chars

    async def preview_core_memory_distillation(
        self,
        *,
        max_blocks: int = 12,
        min_salience: float = 0.0,
    ) -> dict[str, Any]:
        """只读规划面板核心记忆提炼候选，严格按 6 元归属边界分桶并保护手工块。"""
        try:
            block_limit = max(1, min(50, int(max_blocks or 12)))
        except (TypeError, ValueError):
            block_limit = 12
        try:
            min_sal = max(0.0, min(1.0, float(min_salience)))
        except (TypeError, ValueError):
            min_sal = 0.0

        memories = await self.store.list_memories(limit=1200, include_pending=False)
        existing_blocks = await self.list_core_memory_blocks(include_expired=True)
        filter_patterns, max_block_chars = self._core_memory_write_guardrails()

        buckets: dict[tuple[str, str, str, str, str, str], list[MemoryRecord]] = defaultdict(list)
        skipped_memories = 0
        skipped_reasons: Counter[str] = Counter()
        for record in memories:
            owner = self._core_distill_source_owner(record)
            if owner is None:
                skipped_memories += 1
                skipped_reasons[self._core_distill_skip_reason(record)] += 1
                continue
            try:
                score = float(record.salience or 0.0)
            except (TypeError, ValueError):
                score = 0.0
            if score < min_sal:
                skipped_memories += 1
                skipped_reasons["low_salience"] += 1
                continue
            buckets[owner].append(record)

        existing_by_id: dict[str, MemoryRecord] = {}
        existing_by_key: dict[tuple[str, str, str, str, str], MemoryRecord] = {}
        panel_distill_by_owner: dict[tuple[str, str, str, str, str, str], MemoryRecord] = {}
        distill_labeled_by_owner: dict[tuple[str, str, str, str, str, str], MemoryRecord] = {}
        for block in existing_blocks:
            meta = block.metadata if isinstance(block.metadata, dict) else {}
            existing_by_id[clean_text(block.id, 120)] = block
            b_label = clean_text(meta.get("core_label"), 80)
            b_key = (
                clean_text(meta.get("core_scope"), 24).lower(),
                clean_text(meta.get("target_id"), 160),
                clean_text(meta.get("owner_bot_id"), 120),
                clean_text(meta.get("persona_id"), 120),
                b_label.casefold(),
            )
            existing_by_key.setdefault(b_key, block)
            b_owner = self._core_distill_block_owner(block)
            managed_by = clean_text(meta.get("managed_by"), 48)
            if managed_by == "memory_panel_distill":
                panel_distill_by_owner.setdefault(b_owner, block)
            if b_label.startswith("提炼·"):
                distill_labeled_by_owner.setdefault(b_owner, block)

        prepared: list[dict[str, Any]] = []
        scope_order = {"private": 0, "group": 1, "global": 2}
        for owner, bucket_rows in buckets.items():
            scope, target_id, bot_id, platform, persona_id, session_id = owner
            if scope not in scope_order or not bot_id or not platform:
                skipped_memories += len(bucket_rows)
                skipped_reasons["unverified_owner"] += len(bucket_rows)
                continue
            rows = sorted(
                bucket_rows,
                key=lambda item: (
                    float(item.salience or 0.0),
                    clean_text(item.updated_at, 80),
                    clean_text(item.id, 120),
                ),
                reverse=True,
            )
            facts: list[str] = []
            seen_facts: set[str] = set()
            for record in rows:
                metadata = record.metadata if isinstance(record.metadata, dict) else {}
                raw_key_facts = metadata.get("key_facts")
                extracted: list[str] = []
                if isinstance(raw_key_facts, list) and raw_key_facts:
                    for item in raw_key_facts:
                        text = clean_text(item, 120)
                        if text:
                            extracted.append(text)
                if not extracted:
                    line = self._core_distill_line(record)
                    if line:
                        extracted.append(line)
                for fact in extracted:
                    fact_key = fact.casefold()
                    if fact_key in seen_facts:
                        continue
                    seen_facts.add(fact_key)
                    facts.append(fact)
                    if len(facts) >= 8:
                        break
                if len(facts) >= 8:
                    break
            if not facts:
                skipped_memories += len(rows)
                skipped_reasons["empty_content"] += len(rows)
                continue
            content = clean_text("；".join(facts), 4000)
            if filter_patterns:
                content, _filtered = filter_core_memory_text(content, filter_patterns)
                if not content:
                    skipped_memories += len(rows)
                    skipped_reasons["content_filtered_empty"] += len(rows)
                    continue
            if max_block_chars > 0:
                content, _truncated = enforce_block_char_limit(content, max_block_chars)
                if not content:
                    skipped_memories += len(rows)
                    skipped_reasons["empty_content"] += len(rows)
                    continue
            try:
                max_sal = max(float(item.salience or 0.0) for item in rows)
            except (TypeError, ValueError):
                max_sal = 0.0
            prepared.append(
                {
                    "owner": owner,
                    "rows": rows,
                    "facts": facts,
                    "content": content,
                    "max_salience": max_sal,
                }
            )

        prepared.sort(
            key=lambda item: (
                -item["max_salience"],
                -len(item["rows"]),
                scope_order.get(item["owner"][0], 3),
                item["owner"][1:],
            )
        )
        truncated_buckets = max(0, len(prepared) - block_limit)
        selected_buckets = prepared[:block_limit]
        selected_buckets.sort(
            key=lambda item: (
                scope_order.get(item["owner"][0], 3),
                item["owner"][1:],
            )
        )

        platforms_by_base: dict[tuple[str, str, str, str], set[str]] = defaultdict(set)
        sessions_by_base_platform: dict[tuple[str, str, str, str, str], set[str]] = defaultdict(set)
        for item in selected_buckets:
            scope, target_id, bot_id, platform, persona_id, session_id = item["owner"]
            base_key = (scope, target_id, bot_id, persona_id)
            platforms_by_base[base_key].add(platform)
            sessions_by_base_platform[(*base_key, platform)].add(session_id)

        base_labels = {
            "private": "提炼·私聊稳定事实",
            "group": "提炼·群聊稳定事实",
            "global": "提炼·全局规则与偏好",
        }
        claimed_keys: set[tuple[str, str, str, str, str]] = set()
        candidates: list[dict[str, Any]] = []
        action_counts: Counter[str] = Counter()

        for item in selected_buckets:
            owner = item["owner"]
            scope, target_id, bot_id, platform, persona_id, session_id = owner
            rows = item["rows"]
            content = item["content"]
            base_key = (scope, target_id, bot_id, persona_id)
            base_label = base_labels[scope]

            existing_owner_block = panel_distill_by_owner.get(owner) or distill_labeled_by_owner.get(owner)
            if existing_owner_block is not None:
                existing_meta = existing_owner_block.metadata if isinstance(existing_owner_block.metadata, dict) else {}
                label = clean_text(existing_meta.get("core_label"), 80) or base_label
            else:
                platform_tag = (
                    platform
                    if len(platform) <= 24
                    else platform[:16] + "-" + hashlib.sha256(platform.encode("utf-8")).hexdigest()[:6]
                )
                session_hash = hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:8] if session_id else ""
                if len(sessions_by_base_platform[(*base_key, platform)]) > 1:
                    label = f"{base_label}·{platform_tag}·{session_hash}" if session_hash else f"{base_label}·{platform_tag}"
                elif len(platforms_by_base[base_key]) > 1:
                    label = f"{base_label}·{platform_tag}"
                else:
                    label = base_label
                label = clean_text(label, 80)

                def _collides_different_window(cand_label: str) -> bool:
                    five_key = (scope, target_id, bot_id, persona_id, cand_label.casefold())
                    if five_key in claimed_keys:
                        return True
                    holder = existing_by_key.get(five_key)
                    if holder is None:
                        return False
                    holder_owner = self._core_distill_block_owner(holder)
                    holder_has_window = bool(holder_owner[3] or holder_owner[5])
                    return holder_has_window and holder_owner != owner

                if _collides_different_window(label):
                    alt_platform = clean_text(f"{base_label}·{platform_tag}", 80)
                    if not _collides_different_window(alt_platform):
                        label = alt_platform
                    else:
                        suffix = session_hash or hashlib.sha256("|".join(owner).encode("utf-8")).hexdigest()[:8]
                        label = clean_text(f"{base_label}·{platform_tag}·{suffix}", 80)

            five_key = (scope, target_id, bot_id, persona_id, label.casefold())
            claimed_keys.add(five_key)
            expected_id = self.stable_id("core_memory", scope, target_id, bot_id, persona_id, label.casefold())
            matched = existing_by_id.get(expected_id) or existing_by_key.get(five_key)

            existing_id = ""
            expected_revision = 0
            if matched is not None:
                matched_meta = matched.metadata if isinstance(matched.metadata, dict) else {}
                existing_id = clean_text(matched.id, 120)
                try:
                    expected_revision = max(0, int(matched_meta.get("core_revision") or 0))
                except (TypeError, ValueError):
                    expected_revision = 0
                managed_by = clean_text(matched_meta.get("managed_by"), 48)
                if managed_by != "memory_panel_distill":
                    action = "skip_manual"
                elif (
                    clean_text(matched.content, 4000) == content
                    and matched_meta.get("core_enabled", True) is True
                    and current_memory(matched)
                ):
                    action = "unchanged"
                else:
                    action = "update"
            else:
                action = "create"

            action_counts[action] += 1
            candidates.append(
                {
                    "action": action,
                    "id": existing_id,
                    "expected_revision": expected_revision,
                    "label": label,
                    "kind": "fact",
                    "scope": scope,
                    "target_id": target_id,
                    "target_name": self._core_distill_target_name(scope, target_id, rows),
                    "bot_id": bot_id,
                    "platform": platform,
                    "persona_id": persona_id,
                    "session_id": session_id,
                    "content": content,
                    "priority": 60,
                    "fact_count": len(item["facts"]),
                    "source_count": len(rows),
                }
            )

        summary = {
            "total_memories": len(memories),
            "total_candidates": len(candidates),
            "writable": action_counts["create"] + action_counts["update"],
            "create": action_counts["create"],
            "update": action_counts["update"],
            "unchanged": action_counts["unchanged"],
            "skip_manual": action_counts["skip_manual"],
            "skipped_memories": skipped_memories,
            "truncated_buckets": truncated_buckets,
        }
        return {
            "ok": True,
            "candidates": candidates,
            "summary": summary,
            "skipped_memories": skipped_memories,
            "skipped_reasons": dict(skipped_reasons),
        }

    async def distill_core_memory_blocks(
        self,
        *,
        max_blocks: int = 12,
        min_salience: float = 0.0,
    ) -> dict[str, Any]:
        """按严格隔离边界执行面板核心记忆提炼，单块失败隔离且不覆盖手工块。"""
        lock = getattr(self, "_core_distill_lock", None)
        if lock is not None:
            async with lock:
                return await self._distill_core_memory_blocks_locked(
                    max_blocks=max_blocks, min_salience=min_salience
                )
        return await self._distill_core_memory_blocks_locked(
            max_blocks=max_blocks, min_salience=min_salience
        )

    async def _distill_core_memory_blocks_locked(
        self,
        *,
        max_blocks: int = 12,
        min_salience: float = 0.0,
    ) -> dict[str, Any]:
        preview = await self.preview_core_memory_distillation(
            max_blocks=max_blocks, min_salience=min_salience
        )
        if not preview.get("ok"):
            return preview

        created = 0
        updated = 0
        unchanged = 0
        skipped_manual = 0
        failed = 0
        errors: list[dict[str, Any]] = []
        written_ids: list[str] = []

        for cand in preview.get("candidates") or []:
            action = clean_text(cand.get("action"), 24)
            if action == "unchanged":
                unchanged += 1
                continue
            if action == "skip_manual":
                skipped_manual += 1
                continue
            if action not in {"create", "update"}:
                continue
            payload: dict[str, Any] = {
                "label": cand["label"],
                "kind": cand.get("kind") or "fact",
                "scope": cand["scope"],
                "target_id": cand.get("target_id", ""),
                "target_name": cand.get("target_name", ""),
                "bot_id": cand.get("bot_id", ""),
                "platform": cand.get("platform", ""),
                "persona_id": cand.get("persona_id", ""),
                "session_id": cand.get("session_id", ""),
                "content": cand["content"],
                "priority": cand.get("priority", 60),
                "enabled": True,
                "managed_by": "memory_panel_distill",
            }
            if action == "update":
                payload["id"] = cand["id"]
                payload["expected_revision"] = int(cand.get("expected_revision") or 0)
            result = await self.save_core_memory_block(payload, auto_distilled=False)
            if isinstance(result, dict) and result.get("ok"):
                if action == "create":
                    created += 1
                else:
                    updated += 1
                saved_id = clean_text(result.get("id"), 120)
                if saved_id:
                    written_ids.append(saved_id)
            else:
                failed += 1
                code = clean_text((result or {}).get("code"), 80) or "core_memory_save_failed"
                errors.append(
                    {
                        "label": cand["label"],
                        "scope": cand["scope"],
                        "target_id": cand.get("target_id", ""),
                        "code": code,
                    }
                )

        return {
            "ok": True,
            "created": created,
            "updated": updated,
            "unchanged": unchanged,
            "skipped_manual": skipped_manual,
            "failed": failed,
            "errors": errors,
            "written_ids": written_ids,
            "skipped_memories": int(preview.get("skipped_memories") or 0),
            "skipped_reasons": dict(preview.get("skipped_reasons") or {}),
        }
