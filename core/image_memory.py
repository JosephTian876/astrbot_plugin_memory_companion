"""Perceptual Image Memory (64-bit dHash + Caption Vector Recall, MIT Clean-Room).

Provides fast (<1ms) perceptual deduplication and cross-session visual recall
strictly bounded by MemoryCompanion's ``ScopeEnvelope`` privacy wall:
  - 64-bit difference hash (dHash) via Pillow (9x8 grayscale horizontal gradient)
    with graceful SHA-256 fallback if Pillow is unavailable or bytes are invalid.
  - Hamming distance ``<= 6`` matches recompressed / resized duplicates (e.g. PNG
    re-encoded as JPEG) in sub-millisecond time without extra vision LLM calls.
  - Optional caption vector cosine similarity recall when a text query asks about
    a previously seen image.
  - Per-turn ``<visual_memory_hints>`` injection strictly into Zone C
    (``req.extra_user_content_parts`` via ``append_temp_text``) so static
    ``system_prompt`` KV cache prefixes remain 100% invariant.
"""

from __future__ import annotations

from array import array
import base64
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import io
import math
from pathlib import Path
import time
from typing import Any

from .astrbot_compat import append_temp_text
from .models import SessionContext, clean_text
from .scope_envelope import ScopeEnvelope

try:
    from PIL import Image as _PILImage  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - optional runtime dependency fallback
    _PILImage = None

DEFAULT_DHASH_MAX_HAMMING = 6
DEFAULT_CAPTION_MIN_SIMILARITY = 0.72
DEFAULT_VISUAL_HINT_LIMIT = 2
MAX_INLINE_IMAGE_BYTES = 8 * 1024 * 1024  # 8 MiB safety cap for local read

VISUAL_MEMORY_HINTS_HEADER = "<visual_memory_hints>"
VISUAL_MEMORY_HINTS_FOOTER = "</visual_memory_hints>"


@dataclass(slots=True)
class ImageMemoryMatch:
    asset_id: str
    dhash64: str
    content_sha256: str
    caption: str = ""
    seen_count: int = 1
    first_seen_at: str = ""
    last_seen_at: str = ""
    linked_memory_ids: list[str] = field(default_factory=list)
    match_kind: str = "dhash_near"  # exact_sha256 | dhash_near | caption_vector
    hamming_distance: int | None = None
    similarity: float = 1.0


def compute_sha256_hex(image_bytes: bytes) -> str:
    if not image_bytes:
        return ""
    return hashlib.sha256(image_bytes).hexdigest()


def compute_dhash64(image_bytes: bytes) -> str | None:
    """Compute a 64-bit horizontal-gradient difference hash (16 lowercase hex chars).

    Resizes the image to 9x8 grayscale and compares adjacent horizontal pixels
    ``(x, y) > (x + 1, y)``. Robust against format recompression (PNG <-> JPEG),
    minor resizing, and slight gamma/color adjustments. Returns ``None`` if
    Pillow is unavailable or ``image_bytes`` cannot be decoded.
    """
    if not image_bytes or _PILImage is None:
        return None
    try:
        with _PILImage.open(io.BytesIO(image_bytes)) as img:
            gray = img.convert("L")
            resample = getattr(getattr(_PILImage, "Resampling", _PILImage), "LANCZOS", _PILImage.BICUBIC)
            small = gray.resize((9, 8), resample)
            get_flat = getattr(small, "get_flattened_data", None)
            pixels = list(get_flat()) if callable(get_flat) else list(small.getdata())
    except Exception:
        return None
    if len(pixels) != 72:
        return None
    bits = 0
    for row in range(8):
        offset = row * 9
        for col in range(8):
            bits = (bits << 1) | (1 if pixels[offset + col] > pixels[offset + col + 1] else 0)
    return f"{bits:016x}"


def hamming_distance_hex64(hash_a: str, hash_b: str) -> int:
    """Compute exact 64-bit Hamming distance between two 16-char hex dHash strings."""
    a = clean_text(hash_a, 32)
    b = clean_text(hash_b, 32)
    if not a or not b:
        return 64
    try:
        return (int(a, 16) ^ int(b, 16)).bit_count()
    except ValueError:
        return 64


def pack_embedding_f32(vector: Sequence[float] | None) -> bytes | None:
    if not vector:
        return None
    try:
        arr = array("f", (float(v) for v in vector))
    except (TypeError, ValueError, OverflowError):
        return None
    if not arr:
        return None
    return arr.tobytes()


def unpack_embedding_f32(blob: bytes | bytearray | memoryview | None) -> list[float]:
    if not blob:
        return []
    raw = bytes(blob)
    if len(raw) < 4 or len(raw) % 4 != 0:
        return []
    arr = array("f")
    arr.frombytes(raw)
    return list(arr)


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for a, b in zip(vec_a, vec_b):
        fa = float(a)
        fb = float(b)
        dot += fa * fb
        norm_a += fa * fa
        norm_b += fb * fb
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, dot / math.sqrt(norm_a * norm_b)))


def _decode_local_image_source(source: Any) -> bytes | None:
    """Resolve raw bytes from bytes/data-URI/local file path; never performs HTTP I/O."""
    if isinstance(source, (bytes, bytearray, memoryview)):
        raw = bytes(source)
        return raw if 0 < len(raw) <= MAX_INLINE_IMAGE_BYTES else None
    if not isinstance(source, str):
        return None
    text = source.strip()
    if not text:
        return None
    if text.startswith("data:image/") and ";base64," in text:
        b64_part = text.split(";base64,", 1)[1].strip()
        if not b64_part or len(b64_part) > (MAX_INLINE_IMAGE_BYTES * 4 // 3 + 64):
            return None
        try:
            raw = base64.b64decode(b64_part, validate=False)
            return raw if 0 < len(raw) <= MAX_INLINE_IMAGE_BYTES else None
        except Exception:
            return None
    if text.startswith(("http://", "https://")):
        # Never block the hot path with remote network downloads
        return None
    local_str = text[7:] if text.startswith("file://") else text
    if local_str.startswith("/") and len(local_str) >= 3 and local_str[2] == ":":
        local_str = local_str[1:]
    try:
        path = Path(local_str)
        if path.is_file() and 0 < path.stat().st_size <= MAX_INLINE_IMAGE_BYTES:
            return path.read_bytes()
    except OSError:
        return None
    return None


def extract_inbound_image_payloads(
    event: Any = None,
    req: Any = None,
    *,
    max_images: int = 4,
) -> list[bytes]:
    """Collect local/inline image bytes from an AstrBot request or message event."""
    cap = max(1, int(max_images or 4))
    out: list[bytes] = []
    seen_sha: set[str] = set()

    def _add(raw: bytes | None) -> None:
        if not raw or len(out) >= cap:
            return
        digest = compute_sha256_hex(raw)
        if digest and digest not in seen_sha:
            seen_sha.add(digest)
            out.append(raw)

    if req is not None:
        for url_or_bytes in getattr(req, "image_urls", None) or ():
            _add(_decode_local_image_source(url_or_bytes))
            if len(out) >= cap:
                return out

    if event is not None:
        raw_extra = getattr(event, "extra", None)
        if isinstance(raw_extra, Mapping):
            for blob in raw_extra.get("_memory_inbound_images") or ():
                _add(_decode_local_image_source(blob))
                if len(out) >= cap:
                    return out
        msg_obj = getattr(event, "message_obj", None)
        chain = getattr(msg_obj, "message", None) if msg_obj is not None else None
        if isinstance(chain, (list, tuple)):
            for seg in chain:
                seg_type = type(seg).__name__.lower()
                if "image" not in seg_type:
                    continue
                for attr in ("bytes", "data", "file", "path", "url"):
                    val = getattr(seg, attr, None)
                    if val:
                        _add(_decode_local_image_source(val))
                        break
                if len(out) >= cap:
                    return out
    return out


async def record_image_observation(
    store: Any,
    *,
    image_bytes: bytes,
    ctx: SessionContext,
    caption: str = "",
    memory_id: str = "",
    embedding: Sequence[float] | None = None,
    visibility: str = "",
    max_hamming: int = DEFAULT_DHASH_MAX_HAMMING,
) -> dict[str, Any] | None:
    """Compute dHash + SHA-256 and upsert/deduplicate within the caller's ScopeEnvelope."""
    if not image_bytes or not callable(getattr(store, "upsert_image_asset", None)):
        return None
    sha256_hex = compute_sha256_hex(image_bytes)
    dhash_hex = compute_dhash64(image_bytes) or ""
    env = ScopeEnvelope.from_context(ctx)
    effective_vis = clean_text(visibility, 32)
    if not effective_vis:
        effective_vis = "group_public" if env.is_group else "private_pair"
    emb_blob = pack_embedding_f32(embedding)
    return await store.upsert_image_asset(
        content_sha256=sha256_hex,
        dhash64=dhash_hex,
        scope=env.scope or clean_text(ctx.scope, 32),
        owner_bot_id=env.owner_bot_id or clean_text(ctx.bot_id, 120),
        persona_id=env.persona_id or clean_text(ctx.persona_id, 120),
        session_id=env.session_id or clean_text(ctx.session_id, 160),
        group_id=env.group_id or clean_text(ctx.group_id, 120),
        user_id=env.user_id or clean_text(ctx.user_id, 120),
        visibility=effective_vis,
        caption=clean_text(caption, 400),
        embedding_blob=emb_blob,
        memory_id=clean_text(memory_id, 120),
        max_hamming=max(0, int(max_hamming)),
    )


async def recall_visual_memories(
    store: Any,
    *,
    ctx: SessionContext,
    image_bytes_list: Sequence[bytes] = (),
    query_embedding: Sequence[float] | None = None,
    limit: int = DEFAULT_VISUAL_HINT_LIMIT,
    max_hamming: int = DEFAULT_DHASH_MAX_HAMMING,
    min_caption_similarity: float = DEFAULT_CAPTION_MIN_SIMILARITY,
    allow_group_public_in_private: bool = False,
) -> tuple[list[ImageMemoryMatch], float]:
    """Recall scoped visual memories by perceptual dHash (<=6 bits) or caption embedding."""
    t0 = time.perf_counter()
    if not callable(getattr(store, "list_scoped_image_assets", None)):
        return [], 0.0
    if not image_bytes_list and not query_embedding:
        return [], 0.0

    env = ScopeEnvelope.from_context(ctx)
    if env.has_attribution_conflict:
        return [], round((time.perf_counter() - t0) * 1000.0, 3)

    assets = await store.list_scoped_image_assets(
        scope=env.scope,
        session_id=env.session_id,
        group_id=env.group_id,
        owner_bot_id=env.owner_bot_id,
        persona_id=env.persona_id,
        user_id=env.user_id,
        strict_session_only=env.strict_session_only,
        allow_group_public_in_private=allow_group_public_in_private,
        envelope=env,
        limit=256,
    )
    if not assets:
        return [], round((time.perf_counter() - t0) * 1000.0, 3)

    # Pre-hash inbound images
    probe_hashes: list[tuple[str, str | None]] = [
        (compute_sha256_hex(blob), compute_dhash64(blob))
        for blob in (image_bytes_list or ())
        if blob
    ]
    safe_hamming = max(0, int(max_hamming))
    best_by_id: dict[str, ImageMemoryMatch] = {}

    for row in assets:
        aid = str(row.get("id") or "")
        if not aid:
            continue
        row_sha = str(row.get("content_sha256") or "")
        row_dhash = str(row.get("dhash64") or "")
        caption = clean_text(row.get("caption"), 320)
        seen_count = max(1, int(row.get("seen_count") or 1))
        linked_ids = list(row.get("linked_memory_ids") or ())

        # 1. Perceptual / exact image match (<1ms bitwise XOR popcount)
        for p_sha, p_dhash in probe_hashes:
            if p_sha and row_sha and p_sha == row_sha:
                cand = ImageMemoryMatch(
                    asset_id=aid,
                    dhash64=row_dhash,
                    content_sha256=row_sha,
                    caption=caption,
                    seen_count=seen_count,
                    first_seen_at=str(row.get("first_seen_at") or ""),
                    last_seen_at=str(row.get("last_seen_at") or ""),
                    linked_memory_ids=linked_ids,
                    match_kind="exact_sha256",
                    hamming_distance=0,
                    similarity=1.0,
                )
                prev = best_by_id.get(aid)
                if prev is None or cand.similarity > prev.similarity:
                    best_by_id[aid] = cand
            elif p_dhash and row_dhash:
                dist = hamming_distance_hex64(p_dhash, row_dhash)
                if dist <= safe_hamming:
                    sim = round(1.0 - (dist / 64.0), 4)
                    cand = ImageMemoryMatch(
                        asset_id=aid,
                        dhash64=row_dhash,
                        content_sha256=row_sha,
                        caption=caption,
                        seen_count=seen_count,
                        first_seen_at=str(row.get("first_seen_at") or ""),
                        last_seen_at=str(row.get("last_seen_at") or ""),
                        linked_memory_ids=linked_ids,
                        match_kind="dhash_near",
                        hamming_distance=dist,
                        similarity=sim,
                    )
                    prev = best_by_id.get(aid)
                    if prev is None or cand.similarity > prev.similarity:
                        best_by_id[aid] = cand

        # 2. Optional caption vector cosine similarity recall
        if query_embedding and row.get("embedding_blob"):
            row_vec = unpack_embedding_f32(row.get("embedding_blob"))
            sim = cosine_similarity(query_embedding, row_vec)
            if sim >= float(min_caption_similarity):
                cand = ImageMemoryMatch(
                    asset_id=aid,
                    dhash64=row_dhash,
                    content_sha256=row_sha,
                    caption=caption,
                    seen_count=seen_count,
                    first_seen_at=str(row.get("first_seen_at") or ""),
                    last_seen_at=str(row.get("last_seen_at") or ""),
                    linked_memory_ids=linked_ids,
                    match_kind="caption_vector",
                    hamming_distance=None,
                    similarity=round(sim, 4),
                )
                prev = best_by_id.get(aid)
                if prev is None or cand.similarity > prev.similarity:
                    best_by_id[aid] = cand

    ranked = sorted(
        best_by_id.values(),
        key=lambda m: (-m.similarity, -m.seen_count, m.asset_id),
    )[: max(1, int(limit or DEFAULT_VISUAL_HINT_LIMIT))]
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return ranked, elapsed_ms


def render_visual_memory_hints(
    matches: Sequence[ImageMemoryMatch],
    *,
    max_items: int = DEFAULT_VISUAL_HINT_LIMIT,
) -> str:
    """Format compact ``<visual_memory_hints>`` block for Zone C per-turn injection."""
    items = list(matches or ())[: max(1, int(max_items or DEFAULT_VISUAL_HINT_LIMIT))]
    if not items:
        return ""
    lines = [VISUAL_MEMORY_HINTS_HEADER]
    for idx, match in enumerate(items, start=1):
        caption = clean_text(match.caption, 200) or "（无历史图片说明）"
        when = clean_text(match.first_seen_at, 16).replace("T", " ")
        meta_parts = [f"seen={match.seen_count}", f"match={match.match_kind}"]
        if match.hamming_distance is not None:
            meta_parts.append(f"dhash_dist={match.hamming_distance}")
        else:
            meta_parts.append(f"sim={match.similarity:.2f}")
        if when:
            meta_parts.append(f"first_seen={when}")
        if match.linked_memory_ids:
            meta_parts.append(f"refs={','.join(match.linked_memory_ids[:2])}")
        lines.append(f"- [{idx}] {caption} ({', '.join(meta_parts)})")
    lines.append(VISUAL_MEMORY_HINTS_FOOTER)
    return "\n".join(lines)


def inject_visual_memory_hints(
    req: Any,
    matches: Sequence[ImageMemoryMatch],
    *,
    max_items: int = DEFAULT_VISUAL_HINT_LIMIT,
) -> bool:
    """Inject visual hints strictly into Zone C (``extra_user_content_parts``), never ``system_prompt``."""
    block = render_visual_memory_hints(matches, max_items=max_items)
    if not block or req is None:
        return False
    return bool(append_temp_text(req, block))
