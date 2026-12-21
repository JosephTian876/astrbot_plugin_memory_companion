from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from .package_bootstrap import bootstrap_package

ROOT = bootstrap_package()

from astrbot_plugin_memory_companion.core.injection import InjectionComposer
from astrbot_plugin_memory_companion.core.models import EntityRef, MemoryRecord, SearchResult, SessionContext


class InjectionFactSelectionTests(unittest.TestCase):
    def test_query_relevant_fact_is_rendered_whole_within_item_budget(self) -> None:
        query = "蓝色文件夹放在哪里？"
        target = "蓝色文件夹放在书桌抽屉里。"
        memory = MemoryRecord(
            id="fact-selection",
            memory_type="explicit_memory",
            subject=EntityRef(kind="user", id="u1", name="小王"),
            object=EntityRef.bot_self("b1"),
            scope="private",
            session_id="qq:FriendMessage:u1",
            platform="qq",
            visibility="private_pair",
            lifecycle="stable_memory",
            content="小王的几项稳定信息。",
            confidence=0.95,
            importance=0.9,
            metadata={
                "key_facts": [
                    "小王喜欢无糖拿铁，也会在周末去爬山。",
                    "小王最近在整理书架并收集旧书。",
                    target,
                ]
            },
        )
        ctx = SessionContext(
            session_id="qq:FriendMessage:u1",
            scope="private",
            platform="qq",
            user_id="u1",
            bot_id="b1",
            message_text=query,
        )

        injected = InjectionComposer().compose(
            ctx,
            [SearchResult(memory=memory, score=0.9, reason="expression=mention")],
            max_chars=1800,
            max_item_chars=48,
        )

        self.assertIn(target, injected)

    def test_common_keyword_is_not_proof_of_an_unrecorded_attribute(self) -> None:
        items = [
            SearchResult(MemoryRecord(id="a", content="棕榈讲座在中庭举行。"), score=1.3),
            SearchResult(MemoryRecord(id="b", content="棕榈讲座周五开场。"), score=1.1),
        ]
        query = "棕榈讲座票价多少？"
        shared = InjectionComposer.shared_topic_ids
        self.assertEqual({"a", "b"}, shared(items, query))
        items[0].memory.content = "棕榈讲座的地点是中庭。"
        self.assertEqual({"a", "b"}, shared(items, "棕榈讲座的票价多少？"))
        items[1].memory.content = "棕榈讲座把周五的地点更换为画廊。"
        self.assertEqual(set(), shared(items, "棕榈讲座改后的地点在哪里？"))
        self.assertEqual(set(), shared([items[0], items[0]], query))
        self.assertEqual(set(), shared(items, "棕榈讲座"))
        self.assertEqual(set(), shared(items, "棕榈讲座在中庭举行吗？"))
        items[0].memory.metadata = {"key_facts": ["棕榈讲座的票价为十元。"]}
        self.assertEqual(set(), shared(items, query))

    def test_unmatched_facts_keep_original_order_and_are_not_partially_cut(self) -> None:
        composer = InjectionComposer()

        selected = composer._select_key_facts_for_query(
            ["第一条完整事实。", "第二条完整事实。"],
            query_text="没有对应的查询线索",
            max_chars=12,
        )

        self.assertEqual("第一条完整事实。", selected)


class EvidenceScopeTests(unittest.IsolatedAsyncioTestCase):
    async def test_related_material_is_visible_without_automatic_feedback_attribution(self):
        from astrbot_plugin_memory_companion.core.service import MemoryCompanionService

        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        service = MemoryCompanionService(
            context=None,
            config={"retrieval": {"mode": "basic"}, "recall_gate": {"mode": "off"}},
            data_dir=Path(temp.name),
            plugin_root=ROOT,
        )
        self.addAsyncCleanup(service.aclose)
        ctx = SessionContext(
            session_id="qq:FriendMessage:guest", scope="private", platform="qq",
            user_id="guest", bot_id="host", message_text="梧桐剧展的票价是多少？",
        )
        documents = {"a": "梧桐剧展的灯光由阿宁设计。", "b": "梧桐剧展周六在露天舞台开场。"}
        for mid, text in documents.items():
            await service.store.insert_memory(MemoryRecord(
                id=mid, content=text, memory_type="explicit_memory",
                subject=EntityRef(kind="user", id=ctx.user_id), object=EntityRef.bot_self(ctx.bot_id),
                session_id=ctx.session_id, scope=ctx.scope, platform=ctx.platform,
                owner_bot_id=ctx.bot_id, visibility="private_pair", lifecycle="stable_memory",
                confidence=0.95, importance=0.95,
            ))
        request = SimpleNamespace(system_prompt="", prompt=ctx.message_text, contexts=[], extra_user_content_parts=[])
        await service.inject_memories(ctx, request)
        state = request.memory_companion_injection_state
        self.assertEqual(set(documents), set(state["injected_memory_ids"]))
        self.assertEqual(set(documents), set(state["related_memory_ids"]))
        self.assertEqual([], state["feedback_target_memory_ids"])
        body = "\n".join(str(getattr(part, "text", part)) for part in request.extra_user_content_parts)
        for text in documents.values():
            self.assertIn(text, body)
        self.assertIn("只能依据写明的内容", body)

        ctx.message_text = "梧桐剧展的灯光由谁设计？"
        request.prompt = ctx.message_text
        await service.inject_memories(ctx, request)
        state = request.memory_companion_injection_state
        self.assertIn("a", state["feedback_target_memory_ids"])
        self.assertNotIn("a", state["related_memory_ids"])

        # Confirmed replies can resolve an ambiguous question. A bare topic is insufficient.
        self.assertEqual([], await service._filter_reaction_feedback_targets("梧桐剧展我不确定", ["a", "b"]))
        self.assertEqual(
            ["a"],
            await service._filter_reaction_feedback_targets(
                "梧桐剧展的灯光由阿宁设计", [], background=["a", "b"], query="梧桐剧展后来怎么样"
            ),
        )
        self.assertEqual(
            [],
            await service._filter_reaction_feedback_targets(
                "梧桐剧展的灯光由谁设计", [], background=["a", "b"], query="梧桐剧展的灯光由谁设计"
            ),
        )

    async def test_topic_only_gate_drops_uncorroborated_echoes_when_embeddings_active(self):
        from astrbot_plugin_memory_companion.core.models import memory_embedding_text_hash
        from astrbot_plugin_memory_companion.core.retrieval import RetrievalEngine
        from astrbot_plugin_memory_companion.core.store import MemoryStore
        from astrbot_plugin_memory_companion.core.visibility import VisibilityPolicy

        class _StaticEmbedder:
            def __init__(self, vectors):
                self._vectors = vectors

            async def get_embedding(self, text):
                return self._vectors[text]

        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(Path(tmp) / "topic_gate.db")
            store.initialize()
            try:
                ctx = SessionContext(
                    session_id="qq:FriendMessage:u1", scope="private", platform="qq",
                    user_id="u1", bot_id="b1", strict_session_only=True,
                )
                # Build an indexed corpus (>=8 vectors) with same-topic pairs and distractors.
                docs = [
                    ("m1", "银杏市集在东广场举办。"),
                    ("m2", "银杏市集下午两点开场。"),
                    ("m3", "蓝鲸计划的实体卡片用牛皮纸信封寄出。"),
                    ("m4", "蓝鲸计划的电子版仍在审核。"),
                    ("m5", "山茶组的阿澈选了青色封面。"),
                    ("m6", "晨星组的阿澈定下杏色封面。"),
                    ("m7", "梧桐书店周五延长营业。"),
                    ("m8", "海棠画室周一闭馆维护。"),
                    ("m9", "北岸车站提供免费饮水。"),
                ]
                base_vec = [1.0, 0.0, 0.0, 0.0]
                orth_vec = [0.0, 1.0, 0.0, 0.0]
                for mid, content in docs:
                    rec = MemoryRecord(
                        id=mid, memory_type="explicit_memory",
                        subject=EntityRef(kind="user", id="u1"), object=EntityRef.bot_self("b1"),
                        platform="qq", owner_bot_id="b1", scope="private",
                        session_id=ctx.session_id, content=content,
                        visibility="private_pair", lifecycle="stable_memory",
                        confidence=0.9, importance=0.6,
                    ).ensure_defaults()
                    await store.insert_memory(rec)
                    await store.upsert_memory_embedding(
                        memory_id=rec.id, provider_id="p1",
                        text_hash=memory_embedding_text_hash(rec),
                        vector=base_vec,
                    )

                q_neg = "银杏市集的停车费是多少"
                q_neg_comma = "银杏市集，有多少摊位？"
                q_morpheme = "蓝鲸计划的纸质贺卡随什么包装送走的"
                q_disjoint = "同叫阿澈的两位各自选了哪个颜色的封面"
                q_vec_hit = "银杏市集周几开场"

                embedder = _StaticEmbedder({
                    q_neg: orth_vec,          # cos = 0.0 < 0.45
                    q_neg_comma: orth_vec,    # cos = 0.0 < 0.45 (comma clause must not bypass)
                    q_morpheme: orth_vec,     # cos = 0.0, but rare morphemes 纸+卡 corroborate m3
                    q_disjoint: orth_vec,     # disjoint spans 阿澈 + 封面 recover both m5 & m6
                    q_vec_hit: base_vec,      # cos = 1.0 >= 0.45 keeps topic-only cluster
                })
                engine = RetrievalEngine(
                    store, VisibilityPolicy(),
                    embedding_enabled=True,
                    embedding_provider=embedder,
                    embedding_provider_id="p1",
                    knowledge_graph_enabled=False,
                    embedding_score_threshold=0.45,
                )

                res_neg, blk_neg = await engine.search_with_diagnostics(q_neg, ctx, top_k=5)
                self.assertEqual([], res_neg)
                self.assertTrue(any(b.get("rule_code") == "topic_only_without_predicate_evidence" for b in blk_neg))

                res_comma, _ = await engine.search_with_diagnostics(q_neg_comma, ctx, top_k=5)
                self.assertEqual([], res_comma)

                res_morph = await engine.search(q_morpheme, ctx, top_k=5)
                self.assertTrue(res_morph)
                self.assertEqual("m3", res_morph[0].memory.id)

                res_disjoint = await engine.search(q_disjoint, ctx, top_k=5)
                self.assertTrue({"m5", "m6"} <= {r.memory.id for r in res_disjoint})

                res_vec = await engine.search(q_vec_hit, ctx, top_k=5)
                self.assertTrue({"m1", "m2"} <= {r.memory.id for r in res_vec})
            finally:
                store.close()

    async def test_filter_reaction_feedback_targets_excludes_query_echo_terms(self):
        from astrbot_plugin_memory_companion.core.service import MemoryCompanionService

        class _StoreStub:
            def __init__(self, rows):
                self._rows = rows

            async def get_memories_by_ids(self, ids):
                return {mid: self._rows[mid] for mid in ids if mid in self._rows}

        memories = {
            "a": MemoryRecord(
                id="a",
                content="银杏市集在东广场举办，主舞台位于南侧草坪。",
                scope="private",
                visibility="private_pair",
                lifecycle="stable_memory",
            ),
            "b": MemoryRecord(
                id="b",
                content="海棠画室周一闭馆维护，周二上午重新开放。",
                scope="private",
                visibility="private_pair",
                lifecycle="stable_memory",
            ),
        }
        service = MemoryCompanionService.__new__(MemoryCompanionService)
        service.store = _StoreStub(memories)

        query = "银杏市集在哪个广场举办？"
        # Direct target_ids must not be attributed when the reply only echoes the user's query.
        self.assertEqual(
            [],
            await service._filter_reaction_feedback_targets(
                f"你问「{query}」，这件事我也不确定。",
                ["a"],
                query=query,
            ),
        )
        # Supplying the actual answer beyond the query attributes only the matching memory.
        self.assertEqual(
            ["a"],
            await service._filter_reaction_feedback_targets(
                "在东广场，主舞台在南侧草坪。",
                ["a", "b"],
                query=query,
            ),
        )
        # Verbatim memory content still attributes cleanly even when overlapping the query.
        self.assertEqual(
            ["a"],
            await service._filter_reaction_feedback_targets(
                memories["a"].content,
                ["a", "b"],
                query=query,
            ),
        )
        # Without query context (e.g. direct user reaction follow-up), anchor matching is unchanged.
        self.assertEqual(
            ["a"],
            await service._filter_reaction_feedback_targets(
                "别提银杏市集东广场那次了",
                ["a", "b"],
            ),
        )


if __name__ == "__main__":
    unittest.main()
