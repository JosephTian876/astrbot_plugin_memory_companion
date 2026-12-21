from __future__ import annotations

from datetime import timedelta, timezone
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tests.package_bootstrap import bootstrap_package

bootstrap_package()

from astrbot_plugin_memory_companion import page_api as page_api_mod
from astrbot_plugin_memory_companion.page_api import PluginPageApi
from astrbot_plugin_memory_companion.core.models import MemoryRecord
from astrbot_plugin_memory_companion.core.store import MemoryStore
from astrbot_plugin_memory_companion.companion_page_bridge import CompanionPageBridge, MEMORY_PLUGIN_ID


def _make_api() -> PluginPageApi:
    api = object.__new__(PluginPageApi)
    api.plugin = SimpleNamespace(service=SimpleNamespace(data_dir=""))
    return api


def _make_record(
    *,
    record_id: str = "rec-1",
    content: str = "昨晚梦见在雪地里散步",
    tags: list[str] | None = None,
    metadata: dict | None = None,
    occurred_at: str = "",
    created_at: str = "",
    visibility: str = "bot_self",
    memory_type: str = "dream_fragment",
) -> SimpleNamespace:
    return SimpleNamespace(
        id=record_id,
        content=content,
        tags=list(tags or ["dream_fragment"]),
        metadata=metadata if metadata is not None else {},
        occurred_at=occurred_at,
        created_at=created_at,
        visibility=visibility,
        memory_type=memory_type,
        reality_level="subjective",
        source_plugin="private_companion",
    )


class Issue265BotLifeDateKeyTests(unittest.TestCase):
    def test_memory_date_key_prefers_metadata_local_date_over_cross_midnight_occurred_at(self) -> None:
        api = _make_api()
        record = _make_record(
            metadata={"local_date": "2026-12-12", "dream_type": "lucid"},
            occurred_at="2026-12-12T16:08:52Z",  # 2026-12-13 00:08:52+08:00 in Asia/Shanghai
            created_at="2026-12-12T16:08:52Z",
        )
        utc_plus_8 = timezone(timedelta(hours=8))
        with patch.object(page_api_mod, "local_tz", return_value=utc_plus_8):
            self.assertEqual("2026-12-12", api._memory_date_key(record))

    def test_memory_date_key_precedence_order(self) -> None:
        api = _make_api()
        utc_plus_8 = timezone(timedelta(hours=8))
        with patch.object(page_api_mod, "local_tz", return_value=utc_plus_8):
            # 1. metadata.local_date beats metadata.date and payload
            rec1 = _make_record(
                metadata={
                    "local_date": "2026-12-10",
                    "date": "2026-12-11",
                    "payload": {"local_date": "2026-12-12", "date": "2026-12-13"},
                },
                occurred_at="2026-12-14T16:30:00Z",
            )
            self.assertEqual("2026-12-10", api._memory_date_key(rec1))

            # 2. metadata.date beats payload.local_date / payload.date
            rec2 = _make_record(
                metadata={
                    "date": "2026-12-11",
                    "payload": {"local_date": "2026-12-12", "date": "2026-12-13"},
                },
                occurred_at="2026-12-14T16:30:00Z",
            )
            self.assertEqual("2026-12-11", api._memory_date_key(rec2))

            # 3. payload.local_date beats payload.date
            rec3 = _make_record(
                metadata={"payload": {"local_date": "2026-12-12", "date": "2026-12-13"}},
                occurred_at="2026-12-14T16:30:00Z",
            )
            self.assertEqual("2026-12-12", api._memory_date_key(rec3))

            # 4. payload.date beats occurred_at
            rec4 = _make_record(
                metadata={"payload": {"date": "2026-12-13"}},
                occurred_at="2026-12-14T16:30:00Z",
            )
            self.assertEqual("2026-12-13", api._memory_date_key(rec4))

            # 5. fallback to occurred_at -> local timezone date
            rec5 = _make_record(
                metadata={},
                occurred_at="2026-12-12T16:08:52Z",
            )
            self.assertEqual("2026-12-13", api._memory_date_key(rec5))

    def test_bad_dates_fall_through_to_valid_data_without_creating_phantom_days(self):
        api = _make_api()
        record = _make_record(
            metadata={"local_date": "2026-02-29", "date": "not-a-date", "payload": {"date": "2024-02-29"}},
            occurred_at="2026-03-01-invalid", created_at="2026-03-02",
        )
        self.assertEqual(["2024-02-29"], api._personal_dates(["2026-02-30"], [api._personal_calendar_key(record)]))
        record.metadata.clear()
        self.assertEqual("2026-03-02", api._memory_date_key(record))
        record.created_at = ""
        self.assertEqual([], api._private_companion_dates(None, [record]))

    def test_optional_role_calendar_uses_only_canonical_dates(self):
        def read_date(*, target_plugin_id):
            self.assertEqual(MEMORY_PLUGIN_ID, target_plugin_id)
            return "2026-12-15"

        bridge = CompanionPageBridge
        self.assertEqual("2026-12-15", bridge._role_local_date(SimpleNamespace(get_memory_page_local_date=read_date)))
        self.assertEqual("", bridge._role_local_date(SimpleNamespace()))
        self.assertEqual("", bridge._role_local_date(SimpleNamespace(get_memory_page_local_date=lambda **kw: "2026-02-29")))

    def test_subjective_memories_and_personal_dates_group_cross_midnight_dream_on_local_date(self) -> None:
        api = _make_api()
        utc_plus_8 = timezone(timedelta(hours=8))
        dream_records = [
            _make_record(
                record_id="dream-1",
                content="梦里在海边看星星",
                tags=["dream"],
                metadata={"local_date": "2026-12-12", "dream_type": "calm"},
                occurred_at="2026-12-12T16:08:52Z",
            ),
            _make_record(
                record_id="frag-1",
                content="碎片：潮汐声很近",
                tags=["dream_fragment"],
                metadata={"local_date": "2026-12-12", "dream_mood": "peaceful"},
                occurred_at="2026-12-12T16:08:55Z",
            ),
        ]
        with patch.object(page_api_mod, "local_tz", return_value=utc_plus_8):
            dates = api._personal_dates([], [api._personal_calendar_key(r) for r in dream_records])
            self.assertEqual(["2026-12-12"], dates)

            rows_12 = api._merge_personal_subjective_memories([], "2026-12-12", dream_records)
            self.assertEqual(2, len(rows_12))
            self.assertTrue(all(row["date"] == "2026-12-12" for row in rows_12))

            rows_13 = api._merge_personal_subjective_memories([], "2026-12-13", dream_records)
            self.assertEqual([], rows_13)

    def test_schedule_plan_and_details_respect_metadata_local_date(self) -> None:
        api = _make_api()
        utc_plus_8 = timezone(timedelta(hours=8))
        plan_record = _make_record(
            record_id="plan-1",
            content="当日生活日程\n09:00 晨练",
            tags=["schedule", "daily_plan"],
            memory_type="bot_schedule_plan",
            metadata={
                "local_date": "2026-12-12",
                "payload": {"items": [{"time": "09:00", "activity": "晨练"}]},
            },
            occurred_at="2026-12-12T16:10:00Z",
        )
        detail_record = _make_record(
            record_id="detail-1",
            content="日程细化\n生活片段：在公园慢跑",
            tags=["schedule", "daily_detail"],
            memory_type="bot_detail_fragment",
            metadata={
                "local_date": "2026-12-12",
                "start": "09:00",
                "end": "10:00",
                "summary": "公园晨练",
            },
            occurred_at="2026-12-12T16:15:00Z",
        )
        with patch.object(page_api_mod, "local_tz", return_value=utc_plus_8):
            plan = api._schedule_memory_plan_for_date([plan_record], "2026-12-12")
            self.assertEqual("2026-12-12", plan.get("date"))
            self.assertEqual(1, len(plan.get("items", [])))
            self.assertEqual({}, api._schedule_memory_plan_for_date([plan_record], "2026-12-13"))

            details = api._schedule_memory_details([detail_record], "2026-12-12", plan)
            self.assertEqual(1, len(details))
            self.assertEqual("公园晨练", details[0]["summary"])
            self.assertEqual([], api._schedule_memory_details([detail_record], "2026-12-13", plan))


class CalendarLookupTests(unittest.IsolatedAsyncioTestCase):
    async def test_calendar_matches_the_local_day_and_only_visible_search_results(self):
        api = _make_api()
        with tempfile.TemporaryDirectory() as directory:
            store = MemoryStore(Path(directory) / "calendar.db")
            try:
                store.initialize()
                for mid, visibility, status in (
                    ("dream", "bot_self", "approved"), ("unreviewed", "bot_self", "pending"),
                    ("private", "private_pair", "approved"), ("rejected", "bot_self", "rejected"),
                ):
                    await store.insert_memory(MemoryRecord(
                        id=mid, content=f"山顶的星光 {mid}", visibility=visibility,
                        memory_type="dream_fragment", tags=["dream_fragment"], review_status=status,
                        metadata={"payload": {"local_date": "2026-12-12"}},
                        occurred_at="2026-12-12T16:08:52Z",
                    ))

                async def calendar(query=""):
                    return await store.read_bot_calendar(
                        query=query, selected_date="2026-12-12", date_key=api._personal_calendar_key
                    )

                dates, records = await calendar()
                self.assertEqual(["2026-12-12"], dates)
                self.assertEqual(([], []), await calendar("其他主题"))
                self.assertEqual(["dream"], [r.id for r in records])
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
