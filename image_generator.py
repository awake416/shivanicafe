"""Generate a photorealistic dish image from a menu item using Gemini Imagen."""

from __future__ import annotations

import io
import os
from typing import Optional

from google import genai
from google.genai import types
from PIL import Image

MODEL = "imagen-4.0-generate-001"

PROMPT_TEMPLATE = (
    "A photorealistic, appetizing photo of {name}. {description} "
    "Restaurant menu style, soft natural lighting, plated nicely on a clean surface, "
    "shot from a 3/4 angle. No text, no watermark, no logos, no people."
)


def _placeholder_png() -> bytes:
    img = Image.new("RGB", (512, 512), color=(245, 240, 230))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def generate_dish_image(name: str, description: str = "") -> bytes:
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        return _placeholder_png()

    client = genai.Client(api_key=api_key)
    prompt = PROMPT_TEMPLATE.format(name=name.strip(), description=(description or "").strip())

    try:
        response = client.models.generate_images(
            model=MODEL,
            prompt=prompt,
            config=types.GenerateImagesConfig(
                number_of_images=1,
                aspect_ratio="1:1",
            ),
        )
    except Exception:
        return _placeholder_png()

    images = getattr(response, "generated_images", None) or []
    if not images:
        return _placeholder_png()

    first: Optional[bytes] = getattr(images[0].image, "image_bytes", None)
    return first or _placeholder_png()
