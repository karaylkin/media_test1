"""Health-check endpoint for orchestration and smoke tests."""
from __future__ import annotations

from fastapi import APIRouter, Depends, status
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import get_db
from app.core.redis_client import redis_health
from app.core.storage import get_storage

router = APIRouter(tags=["health"])


@router.get("/health")
async def health(session: AsyncSession = Depends(get_db)) -> JSONResponse:
    try:
        await session.execute(text("SELECT 1"))
        db_ok = True
    except Exception:
        db_ok = False

    redis_ok = await redis_health()
    minio_ok = get_storage().health_check()

    all_ok = db_ok and redis_ok and minio_ok
    payload = {
        "status": "ok" if all_ok else "degraded",
        "components": {
            "database": "up" if db_ok else "down",
            "redis": "up" if redis_ok else "down",
            "minio": "up" if minio_ok else "down",
        },
    }
    code = status.HTTP_200_OK if all_ok else status.HTTP_503_SERVICE_UNAVAILABLE
    return JSONResponse(payload, status_code=code)
