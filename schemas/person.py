"""Pydantic schemas for person clusters."""
from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, Field


class PersonOut(BaseModel):
    id: uuid.UUID
    name: str | None = None
    face_count: int
    cover_face_id: uuid.UUID | None = None
    created_at: datetime

    model_config = {"from_attributes": True}


class PersonListResponse(BaseModel):
    items: list[PersonOut]
    total: int


class PersonDetailResponse(BaseModel):
    id: uuid.UUID
    name: str | None
    face_count: int
    cover_face_id: uuid.UUID | None
    file_ids: list[uuid.UUID]


class PersonUpdateRequest(BaseModel):
    name: str | None = Field(default=None, max_length=128)
