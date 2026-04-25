"""Look up a restaurant on Google Places and pull photos uploaded to its listing."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List, Optional

import requests

PLACES_SEARCH_URL = "https://places.googleapis.com/v1/places:searchText"
PLACES_PHOTO_URL = "https://places.googleapis.com/v1/{photo_name}/media"

MAX_PHOTOS = 10
PHOTO_MAX_WIDTH = 800
TIMEOUT = 20


@dataclass
class PlaceResult:
    place_id: str
    display_name: str
    photo_names: List[str] = field(default_factory=list)


def _api_key() -> Optional[str]:
    return os.environ.get("GOOGLE_API_KEY")


def find_restaurant(name: str) -> Optional[PlaceResult]:
    key = _api_key()
    if not key or not name.strip():
        return None

    headers = {
        "Content-Type": "application/json",
        "X-Goog-Api-Key": key,
        "X-Goog-FieldMask": "places.id,places.displayName,places.photos",
    }
    body = {"textQuery": name, "maxResultCount": 1}

    try:
        resp = requests.post(PLACES_SEARCH_URL, headers=headers, json=body, timeout=TIMEOUT)
        resp.raise_for_status()
    except requests.RequestException:
        return None

    data = resp.json()
    places = data.get("places") or []
    if not places:
        return None

    first = places[0]
    photos = [p["name"] for p in first.get("photos", []) if "name" in p][:MAX_PHOTOS]
    return PlaceResult(
        place_id=first.get("id", ""),
        display_name=first.get("displayName", {}).get("text", name),
        photo_names=photos,
    )


def fetch_photo_bytes(photo_name: str, max_width: int = PHOTO_MAX_WIDTH) -> Optional[bytes]:
    key = _api_key()
    if not key:
        return None

    url = PLACES_PHOTO_URL.format(photo_name=photo_name)
    params = {"key": key, "maxWidthPx": max_width}

    try:
        resp = requests.get(url, params=params, timeout=TIMEOUT)
        resp.raise_for_status()
    except requests.RequestException:
        return None

    return resp.content


def fetch_all_photos(photo_names: List[str]) -> List[bytes]:
    out: List[bytes] = []
    for name in photo_names:
        data = fetch_photo_bytes(name)
        if data:
            out.append(data)
    return out
