# -*- coding: utf-8 -*-
"""Regression tests for exact-math vector acceleration, partial SQLite index, and cursor ergonomics."""
from __future__ import annotations

import math
import tempfile
import threading
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock, patch

try:
    from .package_bootstrap import bootstrap_package
except ImportError:
    from package_bootstrap import bootstrap_package

ROOT = bootstrap_package()

from astrbot_plugin_memory_companion.core.models import (  # noqa: E402
    EntityRef,
    MemoryRecord,
    SessionContext,
    memory_embedding_text_hash,
)
from astrbot_plugin_memory_companion.core.multi_turn_window import (  # noqa: E402
    build_multi_turn_window,
    clear_multi_turn_anchor_cache,
    cosine_similarity_vectors,
    lightweight_anchor_vector,
    score_candidates_across_turns,
)
from astrbot_plugin_memory_companion.core.service import MemoryCompanionService  # noqa: E402
from astrbot_plugin_memory_companion.core.source_query import (  # noqa: E402
    normalize_source_query_parameters,
)
from astrbot_plugin_memory_companion.core.vector_search import (  # noqa: E402
    VectorBlock,
    VectorRef,
    _block_scores_array,
    _numpy,
    block_scores,
    search_embeddings_sync,
)


def _unit_vec(seed: int, dim: int = 64) -> list[float]:
    raw = [math.sin((seed + 1) * (i + 1) * 0.173) + math.cos((seed + 3) * (i + 2) * 0.097) for i in range(dim)]
    norm = math.sqrt(sum(v * v for v in raw)) or 1.0
    return [v / norm for v in raw]


class LosslessVectorAccelAndSourcesCursorTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.temp.cleanup)
        self.service = MemoryCompanionService(
            context=None,
            config={
                "visibility": {
                    "enable_acl_rules": True,
                    "allow_group_public_in_private": True,
                    "allow_self_timeline_everywhere": True,
                    "hide_pending_review": True,
                },
                "retrieval": {
                    "mode": "basic",
                    "embedding_enabled": False,
                },
                "memory_tools": {
                    "enable_recall_tool": True,
                    "enable_reconstruction_tool": True,
                    "enable_query_progress": True,
                    "enable_source_query_v2": True,
                },
                "memory_reconstruction": {
                    "enabled": True,
                    "range_batch_max_messages": 1,
                },
            },
            plugin_root=ROOT,
            data_dir=Path(self.temp.name),
        )
        self.addCleanup(self.service.close)

    def test_dense_view_zero_copy_scores_match_python_reference_within_1e6(self) -> None:
        np = _numpy()
        if np is None:
            self.skipTest("numpy unavailable")
        dim = 128
        n_rows = 240
        refs = tuple(
            VectorRef(
                memory_id=f"mem-{i}",
                updated_at="2026-12-20T00:00:00Z",
                text_hash=f"h-{i}",
                memory_type="conversation_summary",
            )
            for i in range(n_rows)
        )
        vecs = [_unit_vec(i, dim) for i in range(n_rows)]
        mat = np.asarray(vecs, dtype=np.float32)
        parent = VectorBlock.from_array(refs, mat)

        # Dense non-slice view (75% of parent rows) -> exercises zero-copy (parent_mat @ q32)[indices]
        dense_indices = [i for i in range(n_rows) if i % 4 != 0]
        dense_refs = tuple(refs[i] for i in dense_indices)
        dense_view = VectorBlock.from_view(dense_refs, parent, dense_indices)

        # Sparse non-slice view (10% of parent rows) -> exercises strip path
        sparse_indices = [i for i in range(n_rows) if i % 10 == 0]
        sparse_refs = tuple(refs[i] for i in sparse_indices)
        sparse_view = VectorBlock.from_view(sparse_refs, parent, sparse_indices)

        query = _unit_vec(999, dim)
        for view, idxs in ((dense_view, dense_indices), (sparse_view, sparse_indices)):
            arr = _block_scores_array(view, query)
            self.assertIsNotNone(arr)
            np_scores = arr.tolist()
            py_scores = [math.fsum(a * b for a, b in zip(vecs[i], query)) for i in idxs]
            max_diff = max(abs(a - b) for a, b in zip(np_scores, py_scores))
            self.assertLessEqual(max_diff, 1e-6)
            np_top = sorted(range(len(idxs)), key=lambda pos: (-round(np_scores[pos], 6), idxs[pos]))[:20]
            py_top = sorted(range(len(idxs)), key=lambda pos: (-round(py_scores[pos], 6), idxs[pos]))[:20]
            self.assertEqual(py_top, np_top)
            self.assertEqual(len(np_scores), len(block_scores(view, query)))

    async def test_incremental_selection_cache_patch_matches_full_scan_and_respects_acl_and_bitemporal_boundaries(
        self,
    ) -> None:
        store = self.service.store
        dim = 64
        provider_id = "test_emb"
        now_dt = datetime.now(timezone.utc)
        now_ts = now_dt.timestamp()
        now_iso = now_dt.isoformat()

        def _make_rec(mid: str, group_id: str, content: str, *, valid_to: str = "") -> MemoryRecord:
            return MemoryRecord(
                id=mid,
                memory_type="conversation_summary",
                subject=EntityRef(kind="bot", id="bot_1", name="Bot"),
                object=EntityRef(kind="group", id=group_id, name=f"群{group_id}"),
                scope="group",
                session_id=f"qq:GroupMessage:{group_id}",
                platform="qq",
                group_id=group_id,
                visibility="group_public",
                lifecycle="stable_memory",
                owner_bot_id="bot_1",
                content=content,
                valid_to=valid_to,
                occurred_at=now_iso,
                created_at=now_iso,
                updated_at=now_iso,
                metadata={"owner_bot_id": "bot_1"},
            ).ensure_defaults()

        async def _save_emb(rec: MemoryRecord, vec: list[float]) -> None:
            await store.upsert_memory_embedding(
                memory_id=rec.id,
                provider_id=provider_id,
                text_hash=memory_embedding_text_hash(rec, max_chars=1200),
                vector=vec,
            )

        # Seed 30 memories: 20 in g1, 10 in g2 (initially unauthorized for g1)
        for i in range(20):
            rec = _make_rec(f"m-g1-{i}", "g1", f"群1主题讨论编号{i}")
            await store.insert_memory(rec)
            await _save_emb(rec, _unit_vec(i, dim))
        for i in range(10):
            rec = _make_rec(f"m-g2-{i}", "g2", f"群2跨群主题讨论编号{i}")
            await store.insert_memory(rec)
            await _save_emb(rec, _unit_vec(100 + i, dim))

        qvec = _unit_vec(5, dim)
        auth_key = ("group", "g1")
        allow_g2 = False
        eligible_calls: list[str] = []

        def eligible(mem: MemoryRecord) -> bool:
            eligible_calls.append(mem.id)
            if mem.valid_to:
                vt = datetime.fromisoformat(mem.valid_to.replace("Z", "+00:00"))
                if now_dt >= vt:
                    return False
            if mem.group_id == "g1":
                return True
            return bool(allow_g2 and mem.group_id == "g2")

        def _run_vec_search(sel_ts: float):
            return search_embeddings_sync(
                store,
                provider_id,
                qvec,
                store._memory_revision_sync(),
                auth_key,
                eligible,
                False,
                10,
                -1.0,
                256,
                1200,
                sel_ts,
                threading.Event(),
            )

        # 1) Cold build populates VectorCorpus + selection_cache
        res1, scores1, counts1 = _run_vec_search(now_ts)
        self.assertEqual(20, counts1["embedding_candidates"])
        self.assertTrue(all(m.group_id == "g1" for m in res1))

        # 2) Small delta write (1 new g1 memory + 1 new g2 memory) with UNCHANGED acl_rev:
        #    incremental patch evaluates ONLY the 2 changed_ids, NOT all 32 entries!
        rec_new_g1 = _make_rec("m-g1-new", "g1", "群1新增主题")
        rec_new_g2 = _make_rec("m-g2-new", "g2", "群2新增主题")
        await store.insert_memory(rec_new_g1)
        await _save_emb(rec_new_g1, _unit_vec(5, dim))
        await store.insert_memory(rec_new_g2)
        await _save_emb(rec_new_g2, _unit_vec(5, dim))

        eligible_calls.clear()
        res2, scores2, counts2 = _run_vec_search(now_ts + 1.0)
        self.assertTrue(counts2["embedding_corpus_hit"])
        self.assertEqual(21, counts2["embedding_candidates"])
        self.assertEqual(11, counts2["embedding_unauthorized_or_inactive"])
        # Must NOT have re-evaluated all 32 entries (only changed_ids + materialized top_k verification)
        self.assertLess(len(eligible_calls), 20)
        self.assertIn("m-g1-new", {m.id for m in res2})
        self.assertNotIn("m-g2-new", {m.id for m in res2})

        # Verify exact match against a forced cold full scan on a fresh cache epoch
        store._vector_cache_epoch = int(getattr(store, "_vector_cache_epoch", 0)) + 1
        res2_full, scores2_full, counts2_full = _run_vec_search(now_ts + 1.0)
        self.assertEqual([m.id for m in res2_full], [m.id for m in res2])
        self.assertEqual(counts2_full["embedding_candidates"], counts2["embedding_candidates"])
        for mid, sc in scores2_full.items():
            self.assertLessEqual(abs(sc - scores2[mid]), 1e-6)

        # 3) ACL revision change + small delta -> MUST trigger full recompute so g2 rows become visible!
        allow_g2 = True
        await store.upsert_acl_rule(
            owner_scope="group", owner_id="g2", reader_scope="group", reader_id="g1", effect="allow"
        )
        rec_delta_3 = _make_rec("m-g1-after-acl", "g1", "ACL变更后新增")
        await store.insert_memory(rec_delta_3)
        await _save_emb(rec_delta_3, _unit_vec(20, dim))
        res3, _scores3, counts3 = _run_vec_search(now_ts + 2.0)
        self.assertEqual(33, counts3["embedding_candidates"])
        self.assertIn("m-g2-new", {m.id for m in res3})

        # 4) Bitemporal valid_to boundary crossing -> MUST invalidate incremental patch & exclude expired row!
        expiring_at = (now_dt + timedelta(seconds=300)).isoformat()
        rec_exp = _make_rec("m-g1-expiring", "g1", "即将过期记忆", valid_to=expiring_at)
        await store.insert_memory(rec_exp)
        await _save_emb(rec_exp, _unit_vec(5, dim))
        res4_before, _, _ = _run_vec_search(now_ts + 5.0)
        self.assertIn("m-g1-expiring", {m.id for m in res4_before})

        # Advance clock past valid_to + add unrelated delta
        now_dt = now_dt + timedelta(seconds=600)
        rec_after_exp = _make_rec("m-g1-after-exp", "g1", "过期后无关新增")
        await store.insert_memory(rec_after_exp)
        await _save_emb(rec_after_exp, _unit_vec(21, dim))
        res4_after, _, _ = _run_vec_search(now_dt.timestamp())
        self.assertNotIn("m-g1-expiring", {m.id for m in res4_after})

    async def test_partial_active_importance_updated_index_exists_and_avoids_temp_btree(self) -> None:
        store = self.service.store
        now_iso = datetime(2026, 12, 21, 12, 0, 0, tzinfo=timezone.utc).isoformat()
        for i in range(12):
            await store.insert_memory(
                MemoryRecord(
                    id=f"idx-mem-{i}",
                    memory_type="conversation_summary",
                    subject=EntityRef(kind="bot", id="bot_1", name="Bot"),
                    object=EntityRef(kind="group", id="g1", name="群1"),
                    scope="group",
                    session_id="qq:GroupMessage:g1",
                    platform="qq",
                    group_id="g1",
                    visibility="group_public",
                    lifecycle="archived" if i % 4 == 0 else "stable_memory",
                    owner_bot_id="bot_1",
                    content=f"索引验证记忆 {i}",
                    importance=round(0.1 + 0.07 * i, 3),
                    occurred_at=now_iso,
                    updated_at=now_iso,
                )
            )
        with store._read_conn_sync() as conn:
            indexes = {
                row["name"]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='memories'"
                ).fetchall()
            }
            self.assertIn("idx_memories_active_importance_updated", indexes)
            plan_rows = [
                str(row["detail"])
                for row in conn.execute(
                    "EXPLAIN QUERY PLAN "
                    "SELECT id FROM memories WHERE lifecycle != 'archived' "
                    "ORDER BY importance DESC, updated_at DESC LIMIT 10"
                ).fetchall()
            ]
            plan_text = " | ".join(plan_rows)
            self.assertIn("idx_memories_active_importance_updated", plan_text)
            self.assertNotIn("TEMP B-TREE", plan_text.upper())

    async def test_sources_cursor_ignores_redundant_action_and_limit_while_rejecting_real_conflicts(
        self,
    ) -> None:
        # Pure normalization checks
        self.assertEqual(
            {"cursor": "src_abc"},
            normalize_source_query_parameters({"action": "cursor", "cursor": "src_abc", "limit": 10}),
        )
        self.assertEqual(
            {"cursor": "src_abc", "terms": ["钢琴"]},
            normalize_source_query_parameters({"action": "cursor", "cursor": "src_abc", "terms": ["钢琴"], "limit": 10}),
        )
        self.assertEqual(
            {"action": "range", "cursor": "src_abc"},
            normalize_source_query_parameters({"action": "range", "cursor": "src_abc", "limit": 10}),
        )

        # End-to-end pagination via tool_query (v1/v3) & direct tool_sources
        ctx = SessionContext(
            session_id="qq:GroupMessage:g_cur",
            scope="group",
            platform="qq",
            user_id="u_cur",
            user_name="林川",
            group_id="g_cur",
            bot_id="bot_1",
            persona_id="p_1",
            message_text="翻页测试",
        )
        ev = types.SimpleNamespace(message_str="翻页测试")
        base_dt = datetime(2026, 12, 21, 8, 0, 0, tzinfo=timezone.utc)
        for i in range(4):
            await self.service.store.add_timeline_event(
                event_type="user_message",
                scope="group",
                session_id=ctx.session_id,
                subject_id=ctx.user_id,
                object_id=ctx.group_id,
                content=f"肖邦练习曲讨论片段{i}",
                occurred_at=(base_dt + timedelta(seconds=i * 10)).isoformat(),
                metadata={
                    "owner_bot_id": ctx.bot_id,
                    "platform": ctx.platform,
                    "persona_id": ctx.persona_id,
                    "group_id": ctx.group_id,
                    "user_name": ctx.user_name,
                },
            )

        with patch.object(self.service.identity, "resolve_event_context", AsyncMock(return_value=ctx)):
            # 1) Page 1 with limit=1 -> produces next_cursor bound to limit=1
            p1 = await self.service.tool_query(
                ev, "sources", {"action": "search", "terms": ["肖邦"], "limit": 1}
            )
            self.assertTrue(p1["ok"], p1)
            next_cur = p1["result"]["next_cursor"]
            self.assertTrue(next_cur)

            # 2) Page 2 with redundant action="cursor" AND limit=10 -> MUST SUCCEED and preserve bound limit=1!
            p2 = await self.service.tool_query(
                ev, "sources", {"action": "cursor", "cursor": next_cur, "limit": 10}
            )
            self.assertTrue(p2["ok"], p2)
            self.assertEqual(1, len(p2["result"]["sources"]))
            next_cur_2 = p2["result"]["next_cursor"]
            self.assertTrue(next_cur_2)

            # 3) Page 3 via direct tool_sources with redundant action="cursor" and limit=5 -> MUST SUCCEED!
            p3 = await self.service.tool_sources(ev, action="cursor", cursor=next_cur_2, limit=5)
            self.assertTrue(p3["ok"], p3)
            self.assertEqual(1, len(p3["sources"]))

            # 4) range_batch (srcb_*) cursor also accepts redundant action="cursor" and benign limit=5
            ev2 = types.SimpleNamespace(message_str="翻页测试2")
            with patch(
                "astrbot_plugin_memory_companion.core.source_query_v2.binding_matches",
                return_value=True,
            ), patch(
                "astrbot_plugin_memory_companion.core.query_session.source_range_batch_offered",
                return_value=True,
            ):
                rb1 = await self.service.tool_query_v3(
                    ev2,
                    "sources",
                    {
                        "action": "range_batch",
                        "start_at": (base_dt - timedelta(minutes=1)).isoformat(),
                        "end_at": (base_dt + timedelta(minutes=5)).isoformat(),
                    },
                )
                self.assertTrue(rb1["ok"], rb1)
                batch_cur = rb1["result"]["batch"]["next_batch_cursor"]
                self.assertTrue(batch_cur)
                rb2 = await self.service.tool_query_v3(
                    ev2,
                    "sources",
                    {"action": "cursor", "cursor": batch_cur, "limit": 5},
                )
                self.assertTrue(rb2["ok"], rb2)
                self.assertEqual(1, len(rb2["result"]["sources"]))

            # 5) Conflicting query params with cursor MUST STILL BE REJECTED!
            for bad_params in (
                {"action": "cursor", "cursor": p3["next_cursor"], "terms": ["巴赫"]},
                {"action": "range", "cursor": p3["next_cursor"]},
                {"cursor": p3["next_cursor"], "limit": -1},
                {"cursor": p3["next_cursor"], "limit": True},
            ):
                bad_res = await self.service.tool_query(ev, "sources", bad_params)
                self.assertFalse(bad_res["ok"], bad_params)
                self.assertEqual("invalid_query_arguments", bad_res["error"], bad_params)

    def test_multi_turn_window_cached_numpy_and_python_fallback_match_reference_within_1e6(self) -> None:
        now_iso = datetime(2026, 12, 21, 9, 0, 0, tzinfo=timezone.utc).isoformat()
        topics = [
            ("豚骨拉面馆叉烧溏心蛋夜宵推荐", ["拉面", "夜宵"]),
            ("肖邦夜曲钢琴谱指法练习记录", ["钢琴", "古典音乐"]),
            ("SQLite 覆盖索引与查询计划调优笔记", ["数据库", "性能优化"]),
            ("周末杭州西湖骑行与龙井茶馆路线", ["西湖", "骑行"]),
            ("机械键盘红轴手感对比与润轴体验", ["键盘", "外设"]),
            ("京都清水寺红叶季摄影机位清单", ["摄影", "京都"]),
        ]
        candidates: list[MemoryRecord] = []
        for idx in range(72):
            base_text, base_tags = topics[idx % len(topics)]
            candidates.append(
                MemoryRecord(
                    id=f"mtw-mem-{idx}",
                    memory_type="conversation_summary",
                    subject=EntityRef(kind="user", id=f"u-{idx % 5}", name=f"成员{idx % 5}"),
                    object=EntityRef(kind="group", id="g-mtw", name="测试群"),
                    scope="group",
                    session_id="qq:GroupMessage:g-mtw",
                    platform="qq",
                    group_id="g-mtw",
                    visibility="group_public",
                    lifecycle="stable_memory",
                    owner_bot_id="bot_1",
                    content=f"{base_text} 第{idx}条详细回忆片段 extra_token_{idx % 11}",
                    tags=list(base_tags),
                    occurred_at=now_iso,
                    created_at=now_iso,
                    updated_at=now_iso,
                )
            )

        plan = build_multi_turn_window(
            "哈哈确实",
            [
                "上次那家豚骨拉面馆的溏心蛋真的好吃",
                "顺便问下肖邦夜曲指法怎么练",
                "SQLite 覆盖索引也能提速不少",
                "嗯嗯对",
            ],
            max_turns=5,
        )

        # Uncached pure-Python reference (force _try_numpy -> None and clear cache)
        clear_multi_turn_anchor_cache()
        with patch("astrbot_plugin_memory_companion.core.multi_turn_window._try_numpy", return_value=None):
            ref_hits = score_candidates_across_turns(plan, candidates, entity_labels=["拉面", "肖邦"])
        self.assertGreaterEqual(len(ref_hits), 10)

        # Cold NumPy run + Warm NumPy run
        clear_multi_turn_anchor_cache()
        cold_np_hits = score_candidates_across_turns(plan, candidates, entity_labels=["拉面", "肖邦"])
        warm_np_hits = score_candidates_across_turns(plan, candidates, entity_labels=["拉面", "肖邦"])

        # Pure-Python fallback reading from already-warmed NumPy cache entries
        with patch("astrbot_plugin_memory_companion.core.multi_turn_window._try_numpy", return_value=None):
            warm_py_hits = score_candidates_across_turns(plan, candidates, entity_labels=["拉面", "肖邦"])

        ref_order = sorted(ref_hits.keys(), key=lambda mid: (-ref_hits[mid].score, mid))
        for label, got_hits in (("cold_np", cold_np_hits), ("warm_np", warm_np_hits), ("warm_py", warm_py_hits)):
            self.assertEqual(set(ref_hits.keys()), set(got_hits.keys()), label)
            got_order = sorted(got_hits.keys(), key=lambda mid: (-got_hits[mid].score, mid))
            self.assertEqual(ref_order, got_order, label)
            max_diff = max(abs(ref_hits[mid].score - got_hits[mid].score) for mid in ref_hits)
            max_anchor_diff = max(
                abs(ref_hits[mid].anchor_cosine - got_hits[mid].anchor_cosine) for mid in ref_hits
            )
            self.assertLessEqual(max_diff, 1e-6, label)
            self.assertLessEqual(max_anchor_diff, 1e-6, label)

        # Sanity-check individual anchor cosine consistency
        sample_vec = lightweight_anchor_vector(candidates[0].content)
        self.assertGreater(cosine_similarity_vectors(sample_vec, sample_vec), 0.999999)

    def test_multi_turn_window_cache_invalidates_on_content_mutation_and_stays_thread_safe(self) -> None:
        now_iso = datetime(2026, 12, 21, 9, 30, 0, tzinfo=timezone.utc).isoformat()
        rec = MemoryRecord(
            id="mtw-mut-1",
            memory_type="conversation_summary",
            subject=EntityRef(kind="user", id="u-1", name="林川"),
            object=EntityRef(kind="group", id="g-mut", name="测试群"),
            scope="group",
            session_id="qq:GroupMessage:g-mut",
            platform="qq",
            group_id="g-mut",
            visibility="group_public",
            lifecycle="stable_memory",
            owner_bot_id="bot_1",
            content="周三整理了仓库备份脚本与日志轮转策略。",
            tags=["备份"],
            occurred_at=now_iso,
            created_at=now_iso,
            updated_at=now_iso,
        )
        plan = build_multi_turn_window("哈哈", ["上次城东那家豚骨拉面真好吃"], max_turns=5)

        clear_multi_turn_anchor_cache()
        before = score_candidates_across_turns(plan, [rec])
        self.assertNotIn("mtw-mut-1", before)

        # Mutate content & tags in-place -> cache MUST miss old digest and activate immediately
        rec.content = "周末一起去城东那家豚骨拉面馆吃宵夜，叉烧很香。"
        rec.tags = ["拉面", "夜宵"]
        after = score_candidates_across_turns(plan, [rec])
        self.assertIn("mtw-mut-1", after)
        self.assertGreaterEqual(after["mtw-mut-1"].score, 0.5)

        # Concurrent scoring stress across worker threads must return identical results
        batch = [
            MemoryRecord(
                id=f"mtw-conc-{i}",
                memory_type="conversation_summary",
                subject=EntityRef(kind="user", id="u-1", name="林川"),
                object=EntityRef(kind="group", id="g-mut", name="测试群"),
                scope="group",
                session_id="qq:GroupMessage:g-mut",
                platform="qq",
                group_id="g-mut",
                visibility="group_public",
                lifecycle="stable_memory",
                owner_bot_id="bot_1",
                content=f"城东豚骨拉面馆第{i}次聚餐记录" if i % 2 == 0 else f"服务器运维例会记录{i}",
                tags=["拉面"] if i % 2 == 0 else ["运维"],
                occurred_at=now_iso,
                created_at=now_iso,
                updated_at=now_iso,
            )
            for i in range(24)
        ]
        clear_multi_turn_anchor_cache()
        with ThreadPoolExecutor(max_workers=6) as pool:
            futures = [pool.submit(score_candidates_across_turns, plan, batch) for _ in range(18)]
            outputs = [f.result() for f in futures]
        expected_ids = sorted(outputs[0].keys())
        self.assertEqual(12, len(expected_ids))
        for out in outputs[1:]:
            self.assertEqual(expected_ids, sorted(out.keys()))
            for mid in expected_ids:
                self.assertEqual(outputs[0][mid].score, out[mid].score)


if __name__ == "__main__":
    unittest.main()
