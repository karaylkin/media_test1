"""Reverse geocoding via the 2GIS Catalog API with a Redis cache.

Coordinates are rounded to 3 decimal places (~110 m) so nearby photos share a
single cache entry. Cache TTL defaults to 90 days. Without an API key the
service degrades gracefully: every call returns None and the file is processed
without a location tag.
"""
from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass

import httpx

from app.core.config import get_settings
from app.core.redis_client import get_redis

logger = logging.getLogger("media-cloud.geocoding")

DGIS_GEOCODE_URL = "https://catalog.api.2gis.com/3.0/items/geocode"


@dataclass
class GeocodeResult:
    city: str | None = None
    region: str | None = None
    country: str | None = None


def _cache_key(lat: float, lng: float, decimals: int) -> str:
    return f"geocode:{round(lat, decimals)}:{round(lng, decimals)}"


def _normalise_city(value: str) -> str:
    """Lowercase + strip common prefixes ('г. ', 'город ')."""
    text = value.strip().lower()
    for prefix in ("г. ", "г.", "город "):
        if text.startswith(prefix):
            text = text[len(prefix):].strip()
    return text


def _extract_components(payload: dict) -> GeocodeResult:
    """Walk the 2GIS response and pull city/region/country.

    Response shape (simplified):
        {
          "result": {
            "items": [
              {
                "adm_div": [
                  {"type": "city",    "name": "Сочи"},
                  {"type": "region",  "name": "Краснодарский край"},
                  {"type": "country", "name": "Россия"}
                ],
                ...
              }
            ]
          }
        }
    """
    try:
        items = payload["result"]["items"]
    except (KeyError, TypeError):
        return GeocodeResult()
    if not items:
        return GeocodeResult()

    adm_div = items[0].get("adm_div") or []
    by_type: dict[str, str] = {}
    for entry in adm_div:
        if not isinstance(entry, dict):
            continue
        adm_type = entry.get("type")
        name = entry.get("name")
        if adm_type and name and adm_type not in by_type:
            by_type[adm_type] = name

    city = by_type.get("city") or by_type.get("settlement") or by_type.get("locality")
    region = by_type.get("region")
    country = by_type.get("country")

    return GeocodeResult(
        city=_normalise_city(city) if city else None,
        region=region,
        country=country,
    )


class GeocodingService:
    """Wraps the 2GIS Catalog geocoder with HTTP retries and a Redis cache."""

    def __init__(self, http_client: httpx.AsyncClient | None = None) -> None:
        self._client = http_client
        self._owns_client = http_client is None
        self.settings = get_settings()

    async def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=8.0)
        return self._client

    async def close(self) -> None:
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None

    @property
    def is_enabled(self) -> bool:
        return bool(self.settings.dgis_api_key)

    async def reverse_geocode(self, lat: float, lng: float) -> GeocodeResult | None:
        """Return city/region/country for (lat, lng), or None if unavailable."""
        if not self.is_enabled:
            return None

        cache_key = _cache_key(lat, lng, self.settings.geocoding_round_decimals)

        # 1. cache lookup
        try:
            redis = get_redis()
            cached = await redis.get(cache_key)
            if cached:
                data = json.loads(cached)
                return GeocodeResult(**data)
        except Exception as exc:  # noqa: BLE001
            logger.debug("geocode cache miss/error: %s", exc)

        # 2. live call to 2GIS
        params = {
            "lat": str(lat),
            "lon": str(lng),
            "fields": "items.adm_div",
            "key": self.settings.dgis_api_key,
        }

        client = await self._http()
        payload: dict | None = None
        for attempt in range(3):
            try:
                response = await client.get(DGIS_GEOCODE_URL, params=params)
                response.raise_for_status()
                payload = response.json()
                # 2GIS returns 200 with meta.code=404 when nothing found — that's not an error.
                break
            except (httpx.HTTPError, ValueError) as exc:
                wait = 2 ** attempt
                logger.warning(
                    "2GIS geocoder attempt %d failed: %s; retrying in %ss",
                    attempt + 1, exc, wait,
                )
                if attempt == 2:
                    return None
                await asyncio.sleep(wait)

        if payload is None:
            return None

        result = _extract_components(payload)

        # 3. cache successful response (even if empty — saves repeat lookups
        # for the same off-grid point)
        try:
            redis = get_redis()
            await redis.setex(
                cache_key,
                self.settings.geocoding_cache_ttl_seconds,
                json.dumps(
                    {"city": result.city, "region": result.region, "country": result.country}
                ),
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("geocode cache write failed: %s", exc)

        return result
