"""Tests for PR-MC3: 64-bit dHash Visual Image Memory, Zone C Injection,
ScopeEnvelope Privacy Isolation, Offline Retrieval Auto-Tuner, and CEP /ext/memory/summary.
"""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace

from PIL import Image, ImageDraw
import pytest

from core.external_api import (
    ExternalApiKey,
    ExternalApiStore,
    dispatch_external_api_request,
    is_image_asset_accessible_by_key,
)
from core.image_memory import (
    VISUAL_MEMORY_HINTS_HEADER,
    compute_dhash64,
    compute_sha256_hex,
    hamming_distance_hex64,
    inject_visual_memory_hints,
    recall_visual_memories,
    record_image_observation,
)
from core.models import EntityRef, MemoryRecord, SessionContext
from core.store import MemoryStore
from scripts.tune_retrieval import run_tuner


def _make_distinct_test_image(seed_variant: int = 0) -> Image.Image:
    """Create a structured 128x128 synthetic image with clear spatial gradients."""
    img = Image.new("RGB", (128, 128), color=(30, 40, 60))
    draw = ImageDraw.Draw(img)
    if seed_variant == 0:
        # High-contrast landscape bands + bright sun + dark diagonal mountain
        draw.rectangle([0, 0, 128, 52], fill=(235, 220, 170))
        draw.ellipse([86, 8, 118, 40], fill=(255, 250, 220))
        draw.polygon([(0, 128), (58, 36), (128, 128)], fill=(25, 35, 55))
        draw.rectangle([10, 88, 70, 118], fill=(210, 90, 50))
    else:
        # Completely different checkerboard/vertical stripes
        for x in range(0, 128, 16):
            color = (240, 240, 240) if (x // 16) % 2 == 0 else (15, 15, 15)
            draw.rectangle([x, 0, x + 15, 127], fill=color)
    return img


def _encode_image(img: Image.Image, fmt: str, **kwargs) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt, **kwargs)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 1. S12: 64-bit dHash Recompression Match, <1ms Recall, Zone C Injection, Scope Wall
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_s12_dhash_recompression_recall_zone_c_only_and_scope_privacy(tmp_path: Path):
    store = MemoryStore(tmp_path / "mc_img.db")
    store.initialize()

    priv_ctx = SessionContext(
        session_id="qq:FriendMessage:u_alice",
        platform="qq",
        scope="private",
        user_id="u_alice",
        bot_id="bot_1",
        persona_id="kazusa",
    )
    group_ctx = SessionContext(
        session_id="qq:GroupMessage:g_public",
        platform="qq",
        scope="group",
        group_id="g_public",
        user_id="u_bob",
        bot_id="bot_1",
        persona_id="kazusa",
    )
    other_priv_ctx = SessionContext(
        session_id="qq:FriendMessage:u_other",
        platform="qq",
        scope="private",
        user_id="u_other",
        bot_id="bot_1",
        persona_id="kazusa",
    )

    img = _make_distinct_test_image(0)
    png_bytes = _encode_image(img, "PNG")
    # Recompress as lossy JPEG + slightly resized -> DIFFERENT SHA-256, near-identical dHash!
    jpg_bytes = _encode_image(img.resize((120, 120)), "JPEG", quality=72)
    other_png = _encode_image(_make_distinct_test_image(1), "PNG")

    sha_png = compute_sha256_hex(png_bytes)
    sha_jpg = compute_sha256_hex(jpg_bytes)
    assert sha_png != sha_jpg

    dh_png = compute_dhash64(png_bytes)
    dh_jpg = compute_dhash64(jpg_bytes)
    dh_other = compute_dhash64(other_png)
    assert dh_png and dh_jpg and dh_other
    assert hamming_distance_hex64(dh_png, dh_jpg) <= 6
    assert hamming_distance_hex64(dh_png, dh_other) > 10

    # Record PNG observation in private session with caption + embedding
    rec1 = await record_image_observation(
        store,
        image_bytes=png_bytes,
        ctx=priv_ctx,
        caption="上次旅行在京都岚山拍的日落照片",
        memory_id="mem_kyoto_01",
        embedding=[0.9, 0.2, 0.1, 0.0],
    )
    assert rec1 is not None
    assert rec1["seen_count"] == 1
    assert rec1["deduplicated"] is False

    # Recall with recompressed JPEG in the SAME private session -> dHash match, <15ms (typically <1ms)
    matches, elapsed_ms = await recall_visual_memories(
        store,
        ctx=priv_ctx,
        image_bytes_list=[jpg_bytes],
        limit=2,
        max_hamming=6,
    )
    assert len(matches) == 1
    assert matches[0].match_kind == "dhash_near"
    assert matches[0].hamming_distance is not None and matches[0].hamming_distance <= 6
    assert "京都岚山" in matches[0].caption
    assert "mem_kyoto_01" in matches[0].linked_memory_ids
    assert elapsed_ms < 25.0

    # Recording recompressed JPEG in same scope deduplicates & increments seen_count!
    rec2 = await record_image_observation(
        store,
        image_bytes=jpg_bytes,
        ctx=priv_ctx,
        memory_id="mem_kyoto_02",
    )
    assert rec2 is not None
    assert rec2["deduplicated"] is True
    assert rec2["seen_count"] == 2
    assert set(rec2["linked_memory_ids"]) == {"mem_kyoto_01", "mem_kyoto_02"}

    # Caption vector similarity recall on text-only follow-up turn
    cap_matches, _ = await recall_visual_memories(
        store,
        ctx=priv_ctx,
        query_embedding=[0.88, 0.25, 0.12, 0.0],
        min_caption_similarity=0.72,
    )
    assert len(cap_matches) == 1
    assert cap_matches[0].match_kind == "caption_vector"
    assert cap_matches[0].similarity >= 0.9

    # STRICT ScopeEnvelope PRIVACY WALL:
    # Private image MUST NEVER leak into group session or another user's private session!
    group_matches, _ = await recall_visual_memories(
        store,
        ctx=group_ctx,
        image_bytes_list=[png_bytes, jpg_bytes],
        query_embedding=[0.9, 0.2, 0.1, 0.0],
    )
    assert group_matches == []

    other_priv_matches, _ = await recall_visual_memories(
        store,
        ctx=other_priv_ctx,
        image_bytes_list=[png_bytes, jpg_bytes],
        query_embedding=[0.9, 0.2, 0.1, 0.0],
    )
    assert other_priv_matches == []

    # Zone C injection ONLY: system_prompt stays 100% byte-identical!
    original_sys = "FROZEN_SYSTEM_PROMPT_V1"
    fake_req = SimpleNamespace(system_prompt=original_sys, extra_user_content_parts=[])
    injected = inject_visual_memory_hints(fake_req, matches, max_items=2)
    assert injected is True
    assert fake_req.system_prompt == original_sys
    assert len(fake_req.extra_user_content_parts) == 1
    part_text = str(getattr(fake_req.extra_user_content_parts[0], "text", fake_req.extra_user_content_parts[0]))
    assert VISUAL_MEMORY_HINTS_HEADER in part_text
    assert "京都岚山" in part_text

    # Privacy erasure: erase_person_data deletes u_alice's image assets cleanly!
    erased = await store.erase_person_data(user_id="u_alice", bot_id="bot_1")
    assert erased.get("deleted", {}).get("memory_image_assets", 0) >= 1
    after_erase, _ = await recall_visual_memories(store, ctx=priv_ctx, image_bytes_list=[png_bytes])
    assert after_erase == []

    store.close()


# ---------------------------------------------------------------------------
# 2. Offline Retrieval Auto-Tuner (--eval-only & --tune)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_offline_retrieval_auto_tuner_eval_and_tune():
    eval_report = await run_tuner(eval_only=True, top_k=5)
    assert eval_report["mode"] == "eval_only"
    assert eval_report["dataset"] == "synthetic_builtin"
    assert eval_report["baseline_metrics"]["cases"] >= 4
    assert 0.0 <= eval_report["baseline_metrics"]["recall_at_5"] <= 1.0
    assert eval_report["baseline_metrics"]["recall_at_5"] >= 0.75
    assert eval_report["baseline_metrics"]["mrr"] >= 0.75
    assert eval_report["baseline_metrics"]["p95_ms"] >= 0.0
    assert "params" in eval_report["rollback_snapshot"]

    tune_report = await run_tuner(eval_only=False, top_k=5)
    assert tune_report["mode"] == "coordinate_tune"
    assert tune_report["trials_evaluated"] > 1
    assert tune_report["best_metrics"]["objective"] >= tune_report["baseline_metrics"]["objective"] - 1e-6
    assert tune_report["rollback_snapshot"]["params"] == tune_report["baseline_params"]


# ---------------------------------------------------------------------------
# 3. Read-Only CEP /ext/memory/summary Endpoint (ACL & ScopeEnvelope Enforcement)
# ---------------------------------------------------------------------------


class _FakeConfig:
    def __init__(self, values: dict[str, object]) -> None:
        self._values = values

    def get(self, key: str, default: object = None) -> object:
        return self._values.get(key, default)

    def bool(self, key: str, default: bool = False) -> bool:
        return bool(self._values.get(key, default))

    def int(self, key: str, default: int = 0) -> int:
        return int(self._values.get(key, default))

    def str(self, key: str, default: str = "") -> str:
        return str(self._values.get(key, default))


@pytest.mark.asyncio
async def test_cep_ext_memory_summary_auth_acl_and_scope_isolation(tmp_path: Path):
    store = MemoryStore(tmp_path / "mc_cep.db")
    store.initialize()

    await store.insert_memory(
        MemoryRecord(
            id="mem_cep_priv",
            scope="private",
            session_id="qq:FriendMessage:u_priv",
            platform="qq",
            owner_bot_id="bot_1",
            visibility="private_pair",
            sensitivity="private",
            lifecycle="summary",
            memory_type="conversation_summary",
            content="私密日记内容绝不能暴露给群聊读取密钥",
            subject=EntityRef(kind="user", id="u_priv", name="私密好友"),
            metadata={"persona_id": "kazusa"},
        )
    )
    await store.insert_memory(
        MemoryRecord(
            id="mem_cep_grp",
            scope="group",
            session_id="qq:GroupMessage:g_100",
            platform="qq",
            group_id="g_100",
            owner_bot_id="bot_1",
            visibility="group_public",
            sensitivity="internal",
            lifecycle="summary",
            memory_type="conversation_summary",
            content="群聊公开约定周末去练琴室排练",
            subject=EntityRef(kind="user", id="u_grp", name="阿哲"),
            metadata={"persona_id": "kazusa"},
        )
    )

    api_store = ExternalApiStore(store)
    _key_obj, group_only_secret = await api_store.create_key(
        name="android-group-reader",
        scopes=["read"],
        allowed_scopes=["group"],
        allowed_personas=["kazusa"],
    )
    fake_service = SimpleNamespace(
        store=store,
        config=_FakeConfig({"external_api.enabled": True, "external_api.allow_remote": False}),
    )

    # 1. Unauthenticated request -> 401
    unauth = await dispatch_external_api_request(
        fake_service,
        api_store,
        endpoint="/ext/memory/summary",
        method="GET",
        payload={"scope": "group"},
        headers={},
        remote_addr="127.0.0.1",
    )
    assert unauth.status_code == 401

    # 2. Requesting forbidden private scope with group-only key -> 403
    forbid = await dispatch_external_api_request(
        fake_service,
        api_store,
        endpoint="/ext/memory/summary",
        method="GET",
        payload={"scope": "private"},
        headers={"authorization": f"Bearer {group_only_secret}"},
        remote_addr="127.0.0.1",
    )
    assert forbid.status_code == 403

    # 3. Authorized group summary -> 200, read_only=True, ONLY group memory returned (zero private leak!)
    ok_res = await dispatch_external_api_request(
        fake_service,
        api_store,
        endpoint="/ext/memory/summary",
        method="GET",
        payload={"scope": "group", "group_id": "g_100", "persona_id": "kazusa", "owner_bot_id": "bot_1"},
        headers={"authorization": f"Bearer {group_only_secret}"},
        remote_addr="127.0.0.1",
    )
    assert ok_res.status_code == 200
    body = ok_res.body
    assert body["success"] is True
    assert body["read_only"] is True
    assert body["counts"]["accessible_memories"] == 1
    returned_ids = [m["id"] for m in body["recent_memories"]]
    assert returned_ids == ["mem_cep_grp"]
    assert "mem_cep_priv" not in returned_ids

    # 4. Single-valued ACL auto-narrowing: omitting persona_id (and scope) with a single-persona/single-scope key
    #    must auto-bind persona_id="kazusa" and scope="group" instead of failing closed with total_memories=0.
    auto_narrow_res = await dispatch_external_api_request(
        fake_service,
        api_store,
        endpoint="/ext/memory/summary",
        method="GET",
        payload={"scope": "group", "group_id": "g_100", "owner_bot_id": "bot_1"},
        headers={"authorization": f"Bearer {group_only_secret}"},
        remote_addr="127.0.0.1",
    )
    assert auto_narrow_res.status_code == 200
    assert auto_narrow_res.body["total_memories"] == 1
    assert auto_narrow_res.body["filter"]["persona_id"] == "kazusa"
    assert [m["id"] for m in auto_narrow_res.body["recent_memories"]] == ["mem_cep_grp"]

    auto_scope_res = await dispatch_external_api_request(
        fake_service,
        api_store,
        endpoint="/ext/memory/summary",
        method="GET",
        payload={"group_id": "g_100", "owner_bot_id": "bot_1"},
        headers={"authorization": f"Bearer {group_only_secret}"},
        remote_addr="127.0.0.1",
    )
    assert auto_scope_res.status_code == 200
    assert auto_scope_res.body["total_memories"] == 1
    assert auto_scope_res.body["filter"]["scope"] == "group"
    assert auto_scope_res.body["filter"]["persona_id"] == "kazusa"

    # 5. Image asset ACL isolation: counts.image_assets must enforce allowed_user_ids (both single- and multi-valued)
    #    as well as allowed_personas / allowed_scopes.
    img_u2 = _encode_image(_make_distinct_test_image(0), "PNG")
    await store.upsert_image_asset(
        content_sha256="sha_u2_g100",
        dhash64=compute_dhash64(img_u2),
        scope="group",
        owner_bot_id="bot_1",
        persona_id="kazusa",
        session_id="qq:GroupMessage:g_100",
        group_id="g_100",
        user_id="u2",
        visibility="group_public",
        caption="u2 上传的群聊图片",
    )
    img_u1 = _encode_image(_make_distinct_test_image(1), "PNG")
    await store.upsert_image_asset(
        content_sha256="sha_u1_g100",
        dhash64=compute_dhash64(img_u1),
        scope="group",
        owner_bot_id="bot_1",
        persona_id="kazusa",
        session_id="qq:GroupMessage:g_100",
        group_id="g_100",
        user_id="u1",
        visibility="group_public",
        caption="u1 上传的群聊图片",
    )
    await store.upsert_image_asset(
        content_sha256="sha_u1_other_persona",
        dhash64=compute_dhash64(img_u1),
        scope="group",
        owner_bot_id="bot_1",
        persona_id="setsuna",
        session_id="qq:GroupMessage:g_100",
        group_id="g_100",
        user_id="u1",
        visibility="group_public",
        caption="其他人设的群聊图片",
    )

    _u1_key, u1_only_secret = await api_store.create_key(
        name="u1-strict-reader",
        scopes=["read"],
        allowed_scopes=["group"],
        allowed_personas=["kazusa"],
        allowed_user_ids=["u1"],
    )
    # Only u1's kazusa image is countable; u2's image and setsuna's image must NEVER be counted.
    u1_res = await dispatch_external_api_request(
        fake_service,
        api_store,
        endpoint="/ext/memory/summary",
        method="GET",
        payload={"scope": "group", "group_id": "g_100", "owner_bot_id": "bot_1", "persona_id": "kazusa"},
        headers={"authorization": f"Bearer {u1_only_secret}"},
        remote_addr="127.0.0.1",
    )
    assert u1_res.status_code == 200
    assert u1_res.body["filter"]["user_id"] == "u1"
    assert u1_res.body["counts"]["image_assets"] == 1

    # Key restricted strictly to u9 (no images uploaded by u9) -> counts.image_assets MUST be 0 (not 2!).
    _u9_key, u9_only_secret = await api_store.create_key(
        name="u9-strict-reader",
        scopes=["read"],
        allowed_scopes=["group"],
        allowed_personas=["kazusa"],
        allowed_user_ids=["u9"],
    )
    u9_res = await dispatch_external_api_request(
        fake_service,
        api_store,
        endpoint="/ext/memory/summary",
        method="GET",
        payload={"scope": "group", "group_id": "g_100", "owner_bot_id": "bot_1", "persona_id": "kazusa"},
        headers={"authorization": f"Bearer {u9_only_secret}"},
        remote_addr="127.0.0.1",
    )
    assert u9_res.status_code == 200
    assert u9_res.body["counts"]["image_assets"] == 0

    # Multi-valued allowed_user_ids=["u1", "u3"] (user_id omitted, not single-auto-narrowed):
    # u2's image must still be filtered out, leaving only u1's image (1).
    _multi_u_key, multi_u_secret = await api_store.create_key(
        name="multi-user-reader",
        scopes=["read"],
        allowed_scopes=["group"],
        allowed_personas=["kazusa"],
        allowed_user_ids=["u1", "u3"],
    )
    multi_u_res = await dispatch_external_api_request(
        fake_service,
        api_store,
        endpoint="/ext/memory/summary",
        method="GET",
        payload={"scope": "group", "group_id": "g_100", "owner_bot_id": "bot_1"},
        headers={"authorization": f"Bearer {multi_u_secret}"},
        remote_addr="127.0.0.1",
    )
    assert multi_u_res.status_code == 200
    assert multi_u_res.body["filter"]["persona_id"] == "kazusa"
    assert multi_u_res.body["filter"]["user_id"] == ""
    assert multi_u_res.body["counts"]["image_assets"] == 1

    store.close()


def test_is_image_asset_accessible_by_key_fail_closed():
    key = ExternalApiKey(
        id="k1",
        name="scoped",
        key_prefix="mc_test",
        key_hash="sha256:test",
        scopes=("read",),
        allowed_scopes=("group",),
        allowed_personas=("kazusa",),
        allowed_user_ids=("u1",),
    )
    base_asset = {
        "scope": "group",
        "owner_bot_id": "bot_1",
        "persona_id": "kazusa",
        "session_id": "qq:GroupMessage:g_100",
        "group_id": "g_100",
        "user_id": "u1",
        "visibility": "group_public",
    }
    assert (
        is_image_asset_accessible_by_key(
            key,
            base_asset,
            req_scope="group",
            req_persona="kazusa",
            req_user="u1",
            req_group="g_100",
            req_bot="bot_1",
        )
        is True
    )
    # Wrong user / wrong persona / wrong scope / private_pair in group / internal visibility / conflicting req_* all fail closed.
    assert is_image_asset_accessible_by_key(key, {**base_asset, "user_id": "u2"}) is False
    assert is_image_asset_accessible_by_key(key, {**base_asset, "user_id": ""}) is False
    assert is_image_asset_accessible_by_key(key, {**base_asset, "persona_id": "setsuna"}) is False
    assert is_image_asset_accessible_by_key(key, {**base_asset, "scope": "private"}) is False
    assert is_image_asset_accessible_by_key(key, {**base_asset, "visibility": "private_pair"}, req_scope="group") is False
    assert is_image_asset_accessible_by_key(key, {**base_asset, "visibility": "internal"}) is False
    assert is_image_asset_accessible_by_key(key, base_asset, req_scope="private") is False
    assert is_image_asset_accessible_by_key(key, base_asset, req_user="u2") is False

    # Private scope image with empty user_id falls back to session_id target user.
    priv_key = ExternalApiKey(
        id="k2",
        name="priv-u1",
        key_prefix="mc_priv",
        key_hash="sha256:priv",
        scopes=("read",),
        allowed_scopes=("private",),
        allowed_personas=("kazusa",),
        allowed_user_ids=("u1",),
    )
    priv_asset = {
        "scope": "private",
        "owner_bot_id": "bot_1",
        "persona_id": "kazusa",
        "session_id": "qq:FriendMessage:u1",
        "group_id": "",
        "user_id": "",
        "visibility": "private_pair",
    }
    assert is_image_asset_accessible_by_key(priv_key, priv_asset, req_scope="private", req_user="u1") is True
    assert is_image_asset_accessible_by_key(priv_key, {**priv_asset, "session_id": "qq:FriendMessage:u2"}) is False
