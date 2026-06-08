"""Pydantic schemas for files."""
from __future__ import annotations

import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class FileOut(BaseModel):
    id: uuid.UUID
    kind: str
    mime_type: str
    original_filename: str
    size_bytes: int
    processing_status: str
    width: int | None = None
    height: int | None = None
    created_at: datetime

    model_config = {"from_attributes": True}


class FileStatusResponse(BaseModel):
    id: uuid.UUID
    status: str
    error: str | None = None
    width: int | None = None
    height: int | None = None


class FileListResponse(BaseModel):
    items: list[FileOut]
    total: int
    limit: int
    offset: int


class DownloadUrlResponse(BaseModel):
    url: str
    expires_in: int


FileKind = Literal["photo", "video"]


class FileSearchHit(BaseModel):
    """One row in the hybrid search response — file metadata plus optional
    semantic match info (score, frame timestamp)."""

    id: uuid.UUID
    kind: str
    mime_type: str
    original_filename: str
    size_bytes: int
    processing_status: str
    width: int | None = None
    height: int | None = None
    duration: float | None = None
    taken_at: datetime | None = None
    created_at: datetime

    score: float | None = None
    frame_timestamp: float | None = None

    model_config = {"from_attributes": True}


class HybridSearchResponse(BaseModel):
    query: str | None = None
    total: int
    limit: int
    offset: int
    items: list[FileSearchHit]


class BulkDeleteRequest(BaseModel):
    ids: list[uuid.UUID] = Field(min_length=1, max_length=500)


class BulkDeleteResponse(BaseModel):
    deleted: int
    requested: int
