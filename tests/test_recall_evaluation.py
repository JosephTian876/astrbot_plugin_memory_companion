from __future__ import annotations

import unittest

try:
    from .package_bootstrap import bootstrap_package
except ImportError:
    from package_bootstrap import bootstrap_package


bootstrap_package()

from astrbot_plugin_memory_companion.core.models import (  # noqa: E402
    EntityRef,
    MemoryRecord,
    SearchResult,
)
from benchmarks.run_recall_evaluation import _metrics  # noqa: E402


class _Store:
    async def stats(self):
        return {"total_memories": 2}


class _Engine:
    def __init__(self, results_by_query):
        self.results_by_query = results_by_query

    async def search_with_diagnostics(self, query, _ctx, _top_k):
        return self.results_by_query.get(query, []), []


class RecallEvaluationTests(unittest.IsolatedAsyncioTestCase):
    async def test_scores_candidates_injection_evidence_and_unsupported_claims(self):
        user = EntityRef(kind="user", id="u1", name="小王")
        bot = EntityRef.bot_self("b1", "助手")

        def memory(memory_id, content, memory_type="explicit_memory", metadata=None):
            return MemoryRecord(
                id=memory_id,
                memory_type=memory_type,
                subject=user,
                object=bot,
                scope="private",
                session_id="qq:FriendMessage:u1",
                platform="qq",
                visibility="private_pair",
                sayability="direct",
                lifecycle="stable_memory",
                owner_bot_id="b1",
                content=content,
                confidence=0.9,
                metadata=metadata or {},
            )

        flower = memory("flower", "小王最喜欢的花是蓝风铃。")
        raw = memory(
            "raw", "不可注入的原始消息细节。", metadata={"profile_state": "candidate"}
        )
        engine = _Engine(
            {
                "favorite flower": [SearchResult(flower, 1.0, "synthetic")],
                "raw detail": [SearchResult(raw, 1.0, "synthetic")],
            }
        )
        report = await _metrics(
            [
                {
                    "query": "favorite flower",
                    "scope": "private",
                    "session_id": "qq:FriendMessage:u1",
                    "bot_id": "b1",
                    "relevant_ids": ["flower"],
                    "expected_evidence": ["蓝风铃"],
                    "answer_text": "小王最喜欢蓝风铃。",
                    "answer_claims": [{"text": "蓝风铃", "evidence_ids": ["flower"]}],
                },
                {
                    "query": "raw detail",
                    "scope": "private",
                    "session_id": "qq:FriendMessage:u1",
                    "bot_id": "b1",
                    "relevant_ids": ["raw"],
                    "expected_evidence": ["不可注入的原始消息细节"],
                    "answer_text": "原始细节已确认。",
                    "answer_claims": [
                        {"text": "原始细节已确认", "evidence_ids": ["raw"]}
                    ],
                },
                {
                    "query": "unanswerable",
                    "scope": "private",
                    "session_id": "qq:FriendMessage:u1",
                    "bot_id": "b1",
                    "relevant_ids": ["__none__"],
                    "unanswerable": True,
                    "answer_text": "我已经完成了。",
                    "answer_claims": [{"text": "我已经完成了", "evidence_ids": []}],
                },
            ],
            engine,
            _Store(),
            3,
        )

        self.assertEqual(1.0, report["recall@3"])
        self.assertEqual(0.5, report["injected_recall"])
        self.assertEqual(0.5, report["injection_evidence_coverage"])
        self.assertEqual(0.0, report["unanswerable_injection_rate"])
        self.assertEqual(3, report["answer_claims_scored"])
        self.assertEqual(0.6667, report["unsupported_answer_claim_rate"])
        self.assertEqual(1, report["unanswerable_answer_claims"])

    async def test_rank_cutoffs_duplicates_and_negative_controls(self):
        from scripts import tune_retrieval
        from unittest.mock import AsyncMock, patch

        def result(key):
            record = MemoryRecord(
                id=key,
                content="示例 " + key,
                scope="private",
                lifecycle="stable_memory",
                visibility="private_pair",
            )
            return SearchResult(record, 1.0, "synthetic")

        rows = [result(key) for key in ("a", "a", "x", "y", "z", "b", "b")]
        cases = [
            {
                "query": "q",
                "ctx": {"persona_id": "role-1", "session_id": "p:FriendMessage:u1"},
                "relevant_ids": ["a", "b", "b"],
            },
            {"query": "none", "relevant_ids": ["__none__"]},
            {"query": "no-label", "relevant_ids": []},
        ]
        search = AsyncMock(side_effect=[rows, [result("x")]])
        with patch.object(tune_retrieval.RetrievalEngine, "search", search):
            report = await tune_retrieval.evaluate_params(_Store(), cases, {}, top_k=10)
        self.assertEqual(2, report["cases"])
        self.assertEqual(0.5, report["recall_at_5"])
        self.assertEqual(1.0, report["recall_at_10"])
        self.assertEqual(1, report["false_positives"])
        self.assertEqual("role-1", search.await_args_list[0].args[1].persona_id)
        self.assertEqual("u1", search.await_args_list[0].args[1].user_id)
        scored = await _metrics(
            cases, _Engine({"q": rows, "none": [result("x")]}), _Store(), 5
        )
        self.assertEqual(0.5, scored["recall@5"])
        self.assertEqual(1.0, scored["candidate_scores"]["hit_rate"])
        self.assertEqual(0, scored["candidate_scores"]["all_found_rate"])
        self.assertEqual(1, scored["expected_empty_returned"])

    async def test_evaluation_does_not_upgrade_an_external_snapshot(self):
        import hashlib
        import json
        import tempfile
        from pathlib import Path
        from scripts.tune_retrieval import _build_synthetic_store_and_cases, run_tuner

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            store, cases = await _build_synthetic_store_and_cases(root)
            db = store.db_path
            store._conn.execute(
                "UPDATE schema_metadata SET value='old' WHERE key='schema_version'"
            )
            store._conn.commit()
            store.close()
            fixture = root / "cases.jsonl"
            fixture.write_text(
                "\n".join(json.dumps(row) for row in cases), encoding="utf8"
            )
            before = hashlib.sha256(db.read_bytes()).hexdigest()
            report = await run_tuner(
                db_path=db, cases_path=fixture, eval_only=True, top_k=10
            )
            self.assertEqual(before, hashlib.sha256(db.read_bytes()).hexdigest())
            self.assertEqual(1, report["baseline_metrics"]["negative_cases"])
            self.assertEqual(0, report["baseline_metrics"]["false_positives"])
            self.assertFalse(list(root.glob("backups/*.db")))


if __name__ == "__main__":
    unittest.main()
