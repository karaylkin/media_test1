"""Tag aggregation endpoint (sidebar in the UI on stage 8)."""
from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_current_user
from app.core.database import get_db
from app.models.user import User
from app.schemas.tag import TagCount, TagsAggregateResponse
from app.services.tag_service import aggregate_for_user

router = APIRouter(prefix="/tags", tags=["tags"])


@router.get("/aggregate", response_model=TagsAggregateResponse)
async def aggregate(
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
) -> TagsAggregateResponse:
    grouped = await aggregate_for_user(session, user_id=user.id)
    return TagsAggregateResponse(
        tags={
            kind: [TagCount(value=item["value"], count=item["count"]) for item in items]
            for kind, items in grouped.items()
        }
    )
