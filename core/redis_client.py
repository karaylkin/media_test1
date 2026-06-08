"""Redis client (used now for health check, later for ARQ and geocoding cache)."""
from __future__ import annotations

import redis.asyncio as redis_async

from app.core.config import get_settings

settings = get_settings()

_pool: redis_async.Redis | None = None


def get_redis() -> redis_async.Redis:
    global _pool
    if _pool is None:
        _pool = redis_async.from_url(
            settings.redis_url,
            encoding="utf-8",
            decode_responses=True,
        )
    return _pool


async def redis_health() -> bool:
    try:
        client = get_redis()
        return await client.ping()
    except Exception:
        return False
