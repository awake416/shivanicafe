"""Extract restaurant name + menu items from a menu image using Claude vision."""

from __future__ import annotations

import base64
import json
import os
import re
from typing import List, Optional

import anthropic
from pydantic import BaseModel, Field, ValidationError

MODEL = "claude-sonnet-4-6"

PROMPT = """You are reading a photo of a restaurant menu.

Return STRICT JSON (no prose, no code fences) with this shape:
{
  "restaurant_name": string | null,
  "items": [
    {"name": string, "description": string}
  ]
}

Rules:
- "restaurant_name" is the establishment name as printed on the menu (header, logo, footer). If you cannot read it confidently, use null.
- One entry per dish. Combine multi-line item titles into one "name".
- "description" is the dish description as printed. If the menu lists none for an item, use an empty string.
- Skip section headers, prices, allergen legends, hours, addresses.
- Do not invent items. Only include what is visibly printed.
"""


class MenuItem(BaseModel):
    name: str
    description: str = ""


class MenuExtraction(BaseModel):
    restaurant_name: Optional[str] = None
    items: List[MenuItem] = Field(default_factory=list)


def _detect_media_type(image_bytes: bytes) -> str:
    if image_bytes.startswith(b"\x89PNG"):
        return "image/png"
    if image_bytes.startswith(b"GIF8"):
        return "image/gif"
    if image_bytes[:4] == b"RIFF" and image_bytes[8:12] == b"WEBP":
        return "image/webp"
    return "image/jpeg"


def _strip_fences(text: str) -> str:
    text = text.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL)
    if fence:
        return fence.group(1).strip()
    return text


def _call_claude(client: anthropic.Anthropic, image_bytes: bytes, retry_note: str = "") -> str:
    user_text = PROMPT
    if retry_note:
        user_text = PROMPT + "\n\n" + retry_note

    message = client.messages.create(
        model=MODEL,
        max_tokens=4096,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": _detect_media_type(image_bytes),
                            "data": base64.standard_b64encode(image_bytes).decode("ascii"),
                        },
                    },
                    {"type": "text", "text": user_text},
                ],
            }
        ],
    )
    return "".join(block.text for block in message.content if block.type == "text")


def extract_menu(image_bytes: bytes) -> MenuExtraction:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set")

    client = anthropic.Anthropic(api_key=api_key)

    raw = _call_claude(client, image_bytes)
    try:
        return MenuExtraction.model_validate_json(_strip_fences(raw))
    except (ValidationError, json.JSONDecodeError):
        pass

    raw = _call_claude(
        client,
        image_bytes,
        retry_note="Your previous reply was not valid JSON. Reply with ONLY the JSON object, nothing else.",
    )
    return MenuExtraction.model_validate_json(_strip_fences(raw))
