"""Use Claude vision to decide which Place photo (if any) depicts each menu item."""

from __future__ import annotations

import base64
import json
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional

import anthropic

from menu_extractor import MenuItem

MODEL = "claude-sonnet-4-6"
CONFIDENCE_THRESHOLD = 0.7


@dataclass
class MatchResult:
    photo_index: Optional[int]
    confidence: float
    photo_bytes: Optional[bytes]


def _detect_media_type(image_bytes: bytes) -> str:
    if image_bytes.startswith(b"\x89PNG"):
        return "image/png"
    if image_bytes[:4] == b"RIFF" and image_bytes[8:12] == b"WEBP":
        return "image/webp"
    return "image/jpeg"


def _strip_fences(text: str) -> str:
    text = text.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL)
    return fence.group(1).strip() if fence else text


def _build_prompt(items: List[MenuItem], n_photos: int) -> str:
    item_lines = "\n".join(
        f"  {i}. {item.name} — {item.description or '(no description)'}"
        for i, item in enumerate(items)
    )
    return f"""You are looking at {n_photos} photos uploaded to a restaurant's Google listing, indexed 0..{n_photos - 1} in the order shown.

Match each menu item below to the photo that CLEARLY depicts that exact dish, if any.

Menu items:
{item_lines}

Return STRICT JSON (no prose, no code fences):
{{
  "matches": [
    {{"item_index": int, "photo_index": int | null, "confidence": float}}
  ]
}}

Rules:
- "confidence" is 0.0 to 1.0. Only set photo_index if you are confident the photo is that specific dish; otherwise photo_index = null and confidence low.
- Generic interior/storefront/drink photos do NOT match food items. Return null for those.
- Each photo can match at most one item — pick the best item for each photo.
- Include exactly one entry per item, in the same order.
"""


def match_items_to_photos(
    items: List[MenuItem],
    photos: List[bytes],
) -> Dict[str, MatchResult]:
    if not items or not photos:
        return {item.name: MatchResult(None, 0.0, None) for item in items}

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set")

    client = anthropic.Anthropic(api_key=api_key)

    content: list = []
    for photo in photos:
        content.append(
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": _detect_media_type(photo),
                    "data": base64.standard_b64encode(photo).decode("ascii"),
                },
            }
        )
    content.append({"type": "text", "text": _build_prompt(items, len(photos))})

    message = client.messages.create(
        model=MODEL,
        max_tokens=2048,
        messages=[{"role": "user", "content": content}],
    )
    raw = "".join(block.text for block in message.content if block.type == "text")

    try:
        parsed = json.loads(_strip_fences(raw))
        matches = parsed.get("matches", [])
    except json.JSONDecodeError:
        matches = []

    used_photos: set[int] = set()
    results: Dict[str, MatchResult] = {}
    for i, item in enumerate(items):
        entry = next((m for m in matches if m.get("item_index") == i), None)
        if not entry:
            results[item.name] = MatchResult(None, 0.0, None)
            continue

        idx = entry.get("photo_index")
        conf = float(entry.get("confidence") or 0.0)

        if (
            idx is None
            or not isinstance(idx, int)
            or idx < 0
            or idx >= len(photos)
            or conf < CONFIDENCE_THRESHOLD
            or idx in used_photos
        ):
            results[item.name] = MatchResult(None, conf, None)
            continue

        used_photos.add(idx)
        results[item.name] = MatchResult(idx, conf, photos[idx])

    return results
