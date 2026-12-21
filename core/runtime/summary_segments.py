"""Runtime mixin helpers for private multi-bubble coalescing and topic-segmented summary commits."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from ..assertions import normalize_epistemic_stance
from ..local_time import timezone_name
from ..models import EntityRef, MemoryRecord, SessionContext, clean_text
from ..portrait import escalate_memory_sensitivity
from ..source_surface import aggregate_source_surface
from ..topic_segmentation import (
    assign_facts_and_check_segment_coverage,
    build_cited_summary_evidence,
    count_logical_turns,
    find_streaming_topic_boundary,
)


class ServiceSummarySegmentsMixin:
    """Private bubble coalescing, streaming topic boundary slicing, and segmented summary persistence."""

    def _private_coalesce_defer_seconds(
        self,
        window: dict[str, Any],
        *,
        scope: str,
        force: bool,
        allow_aged_backlog: bool = False,
    ) -> float:
        if force or allow_aged_backlog or scope != "private":
            return 0.0
        quiet_seconds = max(0, self.config.int("memory_summary.private_coalesce_quiet_seconds", 0))
        if quiet_seconds <= 0:
            return 0.0
        total = int(window.get("total") or 0)
        min_events = self.config.int("memory_summary.min_events", 20)
        trigger_count = max(min_events, self.config.int("memory_summary.trigger_event_count", 20))
        max_events = max(1, self.config.int("memory_summary.max_events_per_summary", 40))
        if total < trigger_count or total >= max_events:
            return 0.0
        first_ts = str(window.get("first_occurred_at") or "")
        trigger_minutes = self.config.int("memory_summary.trigger_interval_minutes", 60)
        if trigger_minutes > 0 and self.summarizer.interval_elapsed(first_ts, trigger_minutes):
            return 0.0
        rows = window.get("rows") if isinstance(window.get("rows"), list) else []
        last_ts = str(window.get("last_occurred_at") or "")
        if not last_ts and rows and isinstance(rows[-1], dict):
            last_ts = str(rows[-1].get("occurred_at") or rows[-1].get("created_at") or "")
        since_last = self._elapsed_seconds_since(last_ts)
        if since_last is None or since_last < 0.0 or since_last >= quiet_seconds:
            return 0.0
        max_wait = max(
            quiet_seconds,
            self.config.int("memory_summary.group_coalesce_max_wait_seconds", 600),
        )
        since_first = self._elapsed_seconds_since(first_ts)
        if since_first is not None and since_first >= max_wait:
            return 0.0
        logical_turns = count_logical_turns(rows, merge_seconds=60) if rows else total
        if logical_turns >= max_events:
            return 0.0
        remaining_quiet = max(1.0, float(quiet_seconds) - since_last)
        if since_first is not None and since_first >= 0.0:
            return min(remaining_quiet, max(1.0, float(max_wait) - since_first))
        return remaining_quiet

    def _summary_coalesce_defer_seconds(
        self,
        window: dict[str, Any],
        *,
        scope: str,
        force: bool,
        allow_aged_backlog: bool = False,
    ) -> float:
        if scope == "group":
            return self._group_coalesce_defer_seconds(
                window, scope=scope, force=force, allow_aged_backlog=allow_aged_backlog
            )
        if scope == "private":
            return self._private_coalesce_defer_seconds(
                window, scope=scope, force=force, allow_aged_backlog=allow_aged_backlog
            )
        return 0.0

    def _slice_streaming_topic_window(
        self,
        window: dict[str, Any],
        window_rows: list[dict[str, Any]],
        *,
        force: bool,
        allow_aged_backlog: bool,
    ) -> list[dict[str, Any]]:
        if force or allow_aged_backlog or not self.config.bool("memory_summary.topic_segmentation_enabled", True):
            return window_rows
        max_events_cap = max(1, self.config.int("memory_summary.max_events_per_summary", 40))
        min_events_floor = max(2, self.config.int("memory_summary.min_events", 20))
        if int(window.get("total") or 0) >= max_events_cap and len(window_rows) >= min_events_floor + 2:
            cut_idx = find_streaming_topic_boundary(
                window_rows, min_prefix=min_events_floor, active_tail_seconds=120
            )
            if min_events_floor <= cut_idx < len(window_rows):
                return window_rows[:cut_idx]
        return window_rows

    def _calibrate_summary_record(self, rec: MemoryRecord) -> None:
        self.importance.calibrate(rec, source="conversation_summary")
        _sum_stance = normalize_epistemic_stance(rec.metadata.get("summary_epistemic_stance"))
        _is_transient_tool = bool(rec.metadata.get("transient_tool_failure"))
        _is_speculative = _sum_stance == "hypothetical"
        if _is_transient_tool or _is_speculative:
            cap_imp = 0.45 if _is_transient_tool else 0.52
            cap_conf = 0.45 if _is_speculative else 0.55
            rec.importance = min(float(rec.importance or 0.0), cap_imp)
            rec.confidence = min(float(rec.confidence or 0.0), cap_conf)
            rec.durability = "short"
            rec.review_status = "pending"
            if not clean_text(rec.valid_to, 80):
                ttl_days = 14 if _is_transient_tool else 30
                rec.valid_to = (datetime.now(timezone.utc) + timedelta(days=ttl_days)).isoformat(timespec="seconds")
            if _is_transient_tool and "transient_tool_failure" not in rec.tags:
                rec.tags.append("transient_tool_failure")
            if _is_speculative and "speculative" not in rec.tags:
                rec.tags.append("speculative")

    def _prepare_summary_records_for_commit(
        self,
        *,
        ctx: SessionContext,
        summary_ctx: SessionContext,
        batch_id: str,
        rows: list[dict[str, Any]],
        total: int,
        payload: dict[str, Any],
        content: str,
        used_summary: dict[str, Any],
    ) -> tuple[MemoryRecord, list[tuple[MemoryRecord, list[dict[str, Any]], dict[str, Any], list[str]]], bool]:
        visibility = "group_public" if ctx.scope == "group" else "private_pair"
        start_at = clean_text(rows[0].get("occurred_at") if rows else "", 80)
        end_at = clean_text(rows[-1].get("occurred_at") if rows else "", 80)
        evidence_limit = self.config.int("memory_summary.evidence_events", 12)
        summary_quality = self.summarizer.summary_quality(payload or {})
        evidence_gate_passed = summary_quality == "normal"
        candidate_valid_days = max(1, self.config.int("memory_summary.candidate_valid_days", 30))
        candidate_valid_to = (
            (datetime.now(timezone.utc) + timedelta(days=candidate_valid_days)).isoformat(timespec="seconds")
            if not evidence_gate_passed
            else ""
        )

        def _make_rec(
            *,
            rec_id: str,
            rec_content: str,
            rec_canonical: str,
            rec_rows: list[dict[str, Any]],
            rec_payload: dict[str, Any],
            rec_topics: list[str],
            rec_evidence: str,
            extra_meta: dict[str, Any] | None = None,
        ) -> MemoryRecord:
            rec_start = clean_text(rec_rows[0].get("occurred_at") if rec_rows else start_at, 80) or start_at
            rec_end = clean_text(rec_rows[-1].get("occurred_at") if rec_rows else end_at, 80) or end_at
            rec_sensitivity = escalate_memory_sensitivity(
                rec_payload.get("sensitivity"),
                f"{rec_content}\n{rec_evidence}",
                scope=ctx.scope,
                portrait_allow_owner_sensitivity_override=self._portrait_owner_sensitivity_override(ctx.scope),
            )
            rec_image_refs = self._collect_batch_image_refs(rec_rows, rec_payload)
            meta: dict[str, Any] = {
                "summary_batch_id": batch_id,
                "summary_refs": rec_payload.get("summary_refs", []),
                "event_segments": self.summarizer.event_segments(rec_rows),
                **({"image_refs": rec_image_refs} if rec_image_refs else {}),
                **aggregate_source_surface(rec_rows, **self._source_surface_rules()),
                "summary_event_count": len(rec_rows),
                "unsummarized_total": total,
                "start_at": rec_start,
                "end_at": rec_end,
                "start_at_local": self._local_time_label(rec_start),
                "end_at_local": self._local_time_label(rec_end),
                "timezone": timezone_name(),
                "summarizer": "companion_memory_schema_v1",
                "summary_schema_version": "companion_memory_v1",
                "owner_bot_id": self._bot_subject_id(ctx),
                "persona_id": clean_text(ctx.persona_id, 96),
                "summary_quality": summary_quality,
                "evidence_gate_passed": evidence_gate_passed,
                "raw_timeline_preserved": not evidence_gate_passed,
                "quality_warnings": list(rec_payload.get("_quality_warnings") or []),
                "cleanup_notices": list(rec_payload.get("_cleanup_notices") or []),
                "cleanup_warnings": self.summarizer.cleanup_warnings(rec_payload),
                "style_warnings": self.summarizer.style_warnings(rec_payload),
                "canonical_summary": clean_text(rec_canonical, 2000),
                "persona_summary": clean_text(rec_payload.get("persona_summary") or rec_content, 2000),
                "topics": rec_topics,
                "key_facts": rec_payload.get("key_facts", []),
                "key_facts_with_refs": rec_payload.get("key_facts_with_refs", []),
                "associations": rec_payload.get("associations", []),
                "routine_check_notes": rec_payload.get("routine_check_notes", []),
                "bot_self_fact_count": len(rec_payload.get("bot_self_facts", []) or []),
                "participants": rec_payload.get("participants", []),
                "sentiment": clean_text(rec_payload.get("sentiment"), 20),
                **self._extract_summary_emotion_metadata(rec_payload),
                **self._extract_summary_governance_metadata(rec_payload, rec_rows, ctx),
                "summary_provider_id": clean_text(used_summary.get("provider_id"), 120),
                "summary_provider_source": clean_text(used_summary.get("source"), 40),
                "summary_boundary": clean_text(rec_rows[-1].get("id") if rec_rows else "", 160),
                "source_event_ids": [clean_text(r.get("id"), 160) for r in rec_rows if clean_text(r.get("id"), 160)],
                "policy_version": "memory_capture_v1",
            }
            if extra_meta:
                meta.update(extra_meta)
            rec = MemoryRecord(
                id=rec_id,
                memory_type="conversation_summary",
                subject=self._bot_entity(summary_ctx) if summary_ctx.scope == "group" else EntityRef(kind="user", id=summary_ctx.user_id, name=summary_ctx.user_name, role="conversation_partner"),
                object=EntityRef(kind="group", id=summary_ctx.group_id, name=summary_ctx.group_name, role="group") if summary_ctx.scope == "group" else self._bot_entity(summary_ctx),
                scope=ctx.scope,
                session_id=ctx.session_id,
                platform=ctx.platform,
                group_id=ctx.group_id,
                visibility=visibility,
                sayability="direct",
                reality_level="llm_summary",
                lifecycle="stable_memory" if evidence_gate_passed else "short_term_candidate",
                content=rec_content,
                evidence=rec_evidence,
                confidence=0.72 if evidence_gate_passed else 0.42,
                importance=float(rec_payload.get("importance", 0.68) or 0.68),
                subject_person_id=ctx.subject_person_id,
                identity_assurance=ctx.identity_assurance,
                review_status="auto" if evidence_gate_passed else "pending",
                tags=["summary", "long_term" if evidence_gate_passed else "evidence_candidate", ctx.scope]
                + [clean_text(topic, 80) for topic in rec_topics[:5]],
                owner_bot_id=self._bot_subject_id(ctx),
                valid_to=candidate_valid_to,
                occurred_at=rec_end or rec_start,
                durability="normal" if evidence_gate_passed else "short",
                sensitivity=rec_sensitivity,
                metadata=meta,
            )
            self._calibrate_summary_record(rec)
            return rec

        base_id = self.stable_id("summary_batch", batch_id)
        raw_segments = (
            payload.get("topic_segments")
            if (evidence_gate_passed and self.config.bool("memory_summary.topic_segmentation_enabled", True))
            else []
        )
        segment_entries: list[tuple[MemoryRecord, list[dict[str, Any]], dict[str, Any], list[str]]] = []
        if isinstance(raw_segments, list) and len(raw_segments) >= 2:
            coverage_ok, per_seg_facts, per_seg_assocs = assign_facts_and_check_segment_coverage(
                raw_segments,
                rows,
                summary_refs=payload.get("summary_refs") or [],
                key_facts_with_refs=payload.get("key_facts_with_refs") or [],
                associations=payload.get("associations") or [],
                min_ref_coverage=0.65,
            )
            row_by_id = {clean_text(r.get("id"), 160): r for r in rows if clean_text(r.get("id"), 160)}
            seg_total = len(raw_segments)
            for seg_idx, seg in enumerate(raw_segments if coverage_ok else []):
                seg_eids = [clean_text(eid, 160) for eid in (seg.get("event_ids") or []) if clean_text(eid, 160) in row_by_id]
                if len(seg_eids) < 2:
                    continue
                seg_rows = [row_by_id[eid] for eid in seg_eids]
                seg_facts_refs = per_seg_facts[seg_idx]
                seg_topics = [clean_text(t, 80) for t in (seg.get("topics") or []) if clean_text(t, 80)]
                if not seg_topics and clean_text(seg.get("topic"), 80):
                    seg_topics = [clean_text(seg.get("topic"), 80)]
                seg_payload = {
                    **payload,
                    "summary": seg["summary"],
                    "persona_summary": seg["summary"],
                    "canonical_summary": seg["canonical_summary"],
                    "summary_refs": seg_eids,
                    "topics": seg_topics,
                    "key_facts": [item["fact"] for item in seg_facts_refs if item.get("fact")],
                    "key_facts_with_refs": seg_facts_refs,
                    "associations": per_seg_assocs[seg_idx],
                }
                seg_rec = _make_rec(
                    rec_id=base_id if seg_idx == 0 else f"{base_id}:seg{seg_idx + 1}",
                    rec_content=seg["summary"],
                    rec_canonical=seg["canonical_summary"],
                    rec_rows=seg_rows,
                    rec_payload=seg_payload,
                    rec_topics=seg_topics,
                    rec_evidence=build_cited_summary_evidence(seg_rows, seg_payload, max_events=evidence_limit, max_item_chars=220),
                    extra_meta={
                        "topic_segment_index": seg_idx,
                        "topic_segment_total": seg_total,
                        "topic_segment_topic": clean_text(seg.get("topic"), 80),
                        "parent_summary_batch_id": batch_id,
                    },
                )
                segment_entries.append((seg_rec, seg_rows, seg_payload, seg_eids))

        if len(segment_entries) >= 2:
            return segment_entries[0][0], segment_entries, evidence_gate_passed

        evidence = build_cited_summary_evidence(rows, payload, max_events=evidence_limit, max_item_chars=220)
        primary_rec = _make_rec(
            rec_id=base_id,
            rec_content=content,
            rec_canonical=clean_text(payload.get("canonical_summary"), 2000),
            rec_rows=rows,
            rec_payload=payload,
            rec_topics=list(payload.get("topics", []) or []),
            rec_evidence=evidence,
        )
        return primary_rec, [], evidence_gate_passed
