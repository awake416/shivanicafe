"""Streamlit app: scan a menu, rebuild it with photos for every dish."""

from __future__ import annotations

import hashlib
import os
from typing import List, Tuple

import streamlit as st

from image_generator import generate_dish_image
from menu_extractor import MenuExtraction, MenuItem, extract_menu
from photo_matcher import MatchResult, match_items_to_photos
from places_client import PlaceResult, fetch_all_photos, find_restaurant


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@st.cache_data(show_spinner=False)
def cached_extract(image_digest: str, image_bytes: bytes) -> MenuExtraction:
    del image_digest
    return extract_menu(image_bytes)


@st.cache_data(show_spinner=False)
def cached_find_restaurant(name: str):
    result = find_restaurant(name)
    if not result:
        return None
    return {
        "place_id": result.place_id,
        "display_name": result.display_name,
        "photo_names": result.photo_names,
    }


@st.cache_data(show_spinner=False)
def cached_fetch_photos(photo_names_tuple: Tuple[str, ...]) -> List[bytes]:
    return fetch_all_photos(list(photo_names_tuple))


@st.cache_data(show_spinner=False)
def cached_match(
    items_key: Tuple[Tuple[str, str], ...],
    photo_digests: Tuple[str, ...],
    photos: Tuple[bytes, ...],
):
    del photo_digests
    items = [MenuItem(name=n, description=d) for n, d in items_key]
    raw = match_items_to_photos(items, list(photos))
    return {name: (m.photo_index, m.confidence) for name, m in raw.items()}


@st.cache_data(show_spinner=False)
def cached_generate(name: str, description: str) -> bytes:
    return generate_dish_image(name, description)


def _check_keys() -> List[str]:
    missing = []
    if not os.environ.get("ANTHROPIC_API_KEY"):
        missing.append("ANTHROPIC_API_KEY")
    if not os.environ.get("GOOGLE_API_KEY"):
        missing.append("GOOGLE_API_KEY")
    return missing


def main() -> None:
    st.set_page_config(page_title="Menu Scanner", page_icon="🍽️", layout="wide")
    st.title("Menu Scanner")
    st.caption("Upload a photo of a paper menu. Each dish gets a real photo (when available) or an AI-generated one.")

    missing = _check_keys()
    if missing:
        st.error(f"Missing environment variable(s): {', '.join(missing)}. Set them and reload.")
        st.stop()

    uploaded = st.file_uploader("Menu photo", type=["png", "jpg", "jpeg", "webp"])
    if not uploaded:
        st.info("Upload a menu photo to begin.")
        return

    image_bytes = uploaded.getvalue()
    image_digest = _digest(image_bytes)

    st.image(image_bytes, caption="Uploaded menu", width=320)

    with st.spinner("Reading menu…"):
        try:
            extraction = cached_extract(image_digest, image_bytes)
        except Exception as exc:
            st.error(f"Could not read menu: {exc}")
            return

    if not extraction.items:
        st.warning("No menu items detected in this image.")
        return

    detected_name = extraction.restaurant_name or ""
    st.subheader("Restaurant")
    restaurant_name = st.text_input(
        "Restaurant name (auto-detected — edit if wrong)",
        value=detected_name,
        key=f"restaurant_{image_digest}",
    )

    place: PlaceResult | None = None
    place_photos: List[bytes] = []
    if restaurant_name.strip():
        with st.spinner(f"Looking up '{restaurant_name}' on Google…"):
            place_dict = cached_find_restaurant(restaurant_name.strip())
        if place_dict:
            place = PlaceResult(**place_dict)
            st.success(f"Matched on Google: {place.display_name} ({len(place.photo_names)} photos)")
            if place.photo_names:
                with st.spinner("Downloading restaurant photos…"):
                    place_photos = cached_fetch_photos(tuple(place.photo_names))
        else:
            st.info("Couldn't find this restaurant on Google. Will generate all images.")
    else:
        st.info("No restaurant name — will generate all images.")

    matches: dict[str, MatchResult] = {}
    if place_photos:
        with st.spinner("Matching real photos to menu items…"):
            items_key = tuple((it.name, it.description) for it in extraction.items)
            photo_digests = tuple(_digest(p) for p in place_photos)
            raw = cached_match(items_key, photo_digests, tuple(place_photos))
        for item in extraction.items:
            idx, conf = raw.get(item.name, (None, 0.0))
            photo = place_photos[idx] if isinstance(idx, int) and 0 <= idx < len(place_photos) else None
            matches[item.name] = MatchResult(idx, conf, photo)
    else:
        for item in extraction.items:
            matches[item.name] = MatchResult(None, 0.0, None)

    matched_count = sum(1 for m in matches.values() if m.photo_bytes is not None)
    to_generate = [it for it in extraction.items if matches[it.name].photo_bytes is None]

    st.subheader("Menu")
    st.caption(
        f"{len(extraction.items)} items — {matched_count} matched from Google, "
        f"{len(to_generate)} to generate."
    )

    progress = st.progress(0.0, text="Generating dish images…") if to_generate else None
    generated: dict[str, bytes] = {}
    for i, item in enumerate(to_generate, start=1):
        generated[item.name] = cached_generate(item.name, item.description)
        if progress:
            progress.progress(i / len(to_generate), text=f"Generated {i}/{len(to_generate)}")
    if progress:
        progress.empty()

    cols = st.columns(3)
    for idx, item in enumerate(extraction.items):
        col = cols[idx % 3]
        with col:
            match = matches[item.name]
            if match.photo_bytes is not None:
                col.image(match.photo_bytes, use_container_width=True)
                col.markdown(f"**{item.name}**  \n:green[from Google]")
            else:
                col.image(generated.get(item.name, b""), use_container_width=True)
                col.markdown(f"**{item.name}**  \n:violet[AI-generated]")
            if item.description:
                col.write(item.description)
            col.divider()


if __name__ == "__main__":
    main()
