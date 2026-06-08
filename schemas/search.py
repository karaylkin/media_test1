"""Pydantic schemas for search endpoints."""
from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, Field


class SemanticSearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=512)
    limit: int = Field(default=50, ge=1, le=200)
    # Cosine similarity threshold. Empirically:
    #   < 0.20 — CLIP returns "least dissimilar" garbage
    #   0.20–0.25 — borderline matches sneak through
    #   0.25 — stable "really relevant" filter (default)
    #   0.30+ — only very confident matches
    min_score: float | None = Field(default=None, ge=0.0, le=1.0)


class SearchHitOut(BaseModel):
    id: uuid.UUID
    kind: str
    original_filename: str
    score: float
    frame_timestamp: float | None = None
    created_at: datetime

    model_config = {"from_attributes": True}


class SearchResponse(BaseModel):
    query: str | None = None
    hits: list[SearchHitOut]
