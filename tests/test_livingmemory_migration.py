from __future__ import annotations

import asyncio
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from core.migration_livingmemory import LivingMemoryMigrator
from core.store import MemoryStore


class LivingMemoryMigrationTests(unittest.TestCase):
    def test_import_rebuilds_fts_and_recovers_scope_from_metadata(self) -> None:
        async def run() -> None:
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                source = root / "livingmemory.db"
                connection = sqlite3.connect(source)
                connection.execute(
                    "CREATE TABLE documents (id INTEGER PRIMARY KEY, text TEXT, metadata TEXT)"
                )
                connection.execute(
                    "INSERT INTO documents(text, metadata) VALUES (?, ?)",
                    (
                        "关于紫色杯子的长期记忆",
                        json.dumps({"scope": "private", "user_id": "u1"}),
                    ),
                )
                connection.commit()
                connection.close()

                store = MemoryStore(root / "memory.db")
                store.initialize()
                try:
                    result = await LivingMemoryMigrator(store, root, root).import_data(
                        configured_path=str(source)
                    )
                    self.assertTrue(result["fts_enabled"])
                    self.assertEqual(1, result["fts_rebuilt"])
                    matches = await store.list_fts_candidate_memories(["紫色", "杯子"])
                    self.assertEqual(1, len(matches))
                    self.assertEqual("private", matches[0].scope)
                    self.assertEqual("private_pair", matches[0].visibility)
                    self.assertEqual("u1", matches[0].object.id)
                finally:
                    store.close()

        asyncio.run(run())

    def test_paged_resume_counts_and_no_reinforcement_after_interruption(self):
        from unittest.mock import patch

        async def run():
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                source = root / "livingmemory.db"
                conn = sqlite3.connect(source)
                try:
                    conn.execute(
                        "CREATE TABLE documents(id INTEGER PRIMARY KEY,text TEXT,metadata TEXT)"
                    )
                    conn.executemany(
                        "INSERT INTO documents VALUES(?,?,?)",
                        (
                            (
                                i,
                                f"合成迁移记录-{i}",
                                json.dumps(
                                    {
                                        "scope": "private",
                                        "user_id": "u1",
                                        "status": "active",
                                    }
                                ),
                            )
                            for i in range(1, 5002)
                        ),
                    )
                    conn.commit()
                finally:
                    conn.close()
                store = MemoryStore(root / "target.db")
                store.initialize()
                try:
                    migrator = LivingMemoryMigrator(store, root, root)

                    async def load(limit=5000):
                        return await migrator.import_data(
                            configured_path=str(source), limit=limit
                        )

                    first = await load()
                    self.assertEqual((5000, 1), (first["imported"], first["remaining"]))
                    with patch.object(
                        store, "_insert_memory_sync", side_effect=RuntimeError("pause")
                    ):
                        with self.assertRaisesRegex(RuntimeError, "pause"):
                            await load()
                    self.assertEqual(
                        5000,
                        store._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[
                            0
                        ],
                    )
                    final = await load()
                    self.assertEqual((1, 0), (final["imported"], final["remaining"]))
                    before = store._conn.total_changes
                    repeat = await load()
                    self.assertEqual(0, repeat["imported"] + repeat["merged"])
                    self.assertEqual(5001, repeat["skipped"])
                    self.assertEqual(before, store._conn.total_changes)
                    self.assertEqual(
                        (5001, 5001, 1),
                        tuple(
                            store._conn.execute(
                                "SELECT COUNT(*),COUNT(DISTINCT json_extract(metadata,'$.source_row_id')),MAX(merged_count) FROM memories"
                            ).fetchone()
                        ),
                    )
                finally:
                    store.close()

        asyncio.run(run())

    def test_source_status_conflicts_and_channels(self):
        async def run():
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                source = root / "livingmemory.db"
                conn = sqlite3.connect(source)
                try:
                    conn.execute(
                        "CREATE TABLE documents(id INTEGER PRIMARY KEY, text TEXT, session_id TEXT, metadata TEXT)"
                    )
                    rows = [
                        ("active", "qq:FriendMessage:u1", {"status": "active"}),
                        ("archived", "qq:FriendMessage:u1", {"status": "archived"}),
                        ("deleted", "qq:FriendMessage:u1", {"status": "deleted"}),
                        ("unknown", "qq:FriendMessage:u1", {"status": "not_supported"}),
                        ("missing", "qq:FriendMessage:u1", {}),
                        (
                            "channel",
                            "qq:ChannelMessage:g1",
                            {"channel_id": "g1", "status": "active"},
                        ),
                        (
                            "uncertain",
                            "",
                            {"channel_id": "g2", "user_id": "u1", "status": "active"},
                        ),
                        (
                            "conflict",
                            "qq:FriendMessage:u1",
                            {"session_id": "qq:GroupMessage:g1", "status": "active"},
                        ),
                    ]
                    conn.executemany(
                        "INSERT INTO documents(text,session_id,metadata) VALUES(?,?,?)",
                        [(name, sid, json.dumps(meta)) for name, sid, meta in rows],
                    )
                    conn.commit()
                finally:
                    conn.close()
                store = MemoryStore(root / "target.db")
                store.initialize()
                try:
                    migrator = LivingMemoryMigrator(store, root, root)
                    result = await migrator.import_data(configured_path=str(source))
                    self.assertEqual(1, result["deleted"])
                    rows = {
                        r["content"]: r
                        for r in store._conn.execute("SELECT * FROM memories")
                    }
                    self.assertNotIn("deleted", rows)
                    self.assertEqual("archived", rows["archived"]["lifecycle"])
                    self.assertEqual("active", rows["active"]["validity_status"])
                    self.assertEqual("g1", rows["channel"]["group_id"])
                    for key in ("missing", "unknown", "uncertain", "conflict"):
                        self.assertEqual("internal", rows[key]["visibility"], key)
                        self.assertEqual(
                            "quarantined", rows[key]["validity_status"], key
                        )
                finally:
                    store.close()

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
