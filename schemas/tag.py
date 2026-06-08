"""Pydantic schemas for tags."""
from __future__ import annotations

from pydantic import BaseModel


class TagCount(BaseModel):
    value: str
    count: int


class TagsAggregateResponse(BaseModel):
    """Tags grouped by kind: {'location': [{value, count}, ...], 'year': [...]}."""

    tags: dict[str, list[TagCount]]
