"""Semantic search endpoints."""
from __future__ import annotations

import io

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from PIL import Image, UnidentifiedImageError
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_current_user
from app.core.database import get_db
from app.models.user import User
from app.schemas.search import (
    SearchHitOut,
    SearchResponse,
    SemanticSearchRequest,
)
from app.services.clip_service import CLIPService
from app.services.search_service import search_by_embedding

router = APIRouter(prefix="/search", tags=["search"])


def _to_hit(hit) -> SearchHitOut:
    return SearchHitOut(
        id=hit.file.id,
        kind=hit.file.kind,
        original_filename=hit.file.original_filename,
        score=hit.score,
        frame_timestamp=hit.frame_timestamp,
        created_at=hit.file.created_at,
    )


@router.post("/semantic", response_model=SearchResponse)
async def semantic_search(
    payload: SemanticSearchRequest,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
) -> SearchResponse:
    try:
        clip = CLIPService.instance()
    except Exception as exc:  # noqa: BLE001 — model not loaded yet
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"CLIP model unavailable: {exc}",
        ) from exc

    from app.core.config import get_settings
    cfg = get_settings()
    min_score = payload.min_score if payload.min_score is not None else cfg.semantic_min_score

    embedding = clip.encode_text(payload.query)
    hits = await search_by_embedding(
        session,
        embedding=embedding,
        user_id=user.id,
        limit=payload.limit,
        min_score=min_score,
    )
    return SearchResponse(
        query=payload.query,
        hits=[_to_hit(h) for h in hits],
    )


@router.post("/by-image", response_model=SearchResponse)
async def search_by_image(
    file: UploadFile = File(...),
    limit: int = 20,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
) -> SearchResponse:
    if limit < 1 or limit > 100:
        raise HTTPException(status_code=400, detail="limit must be 1..100")

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file")
    try:
        image = Image.open(io.BytesIO(data)).convert("RGB")
    except UnidentifiedImageError as exc:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Not an image",
        ) from exc

    try:
        clip = CLIPService.instance()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"CLIP model unavailable: {exc}",
        ) from exc

    embedding = clip.encode_image(image)
    hits = await search_by_embedding(
        session, embedding=embedding, user_id=user.id, limit=limit
    )
    return SearchResponse(query=None, hits=[_to_hit(h) for h in hits])
