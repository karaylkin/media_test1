"""Application configuration loaded from environment variables."""
from __future__ import annotations

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All application settings sourced from the .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # App
    app_name: str = "media-cloud"
    environment: str = "development"
    log_level: str = "INFO"
    secret_key: str = Field(min_length=16)
    session_max_age: int = 60 * 60 * 24 * 30  # 30 days

    # Postgres
    database_url: str

    # Redis
    redis_url: str = "redis://redis:6379/0"

    # MinIO
    minio_endpoint: str = "minio:9000"
    minio_public_endpoint: str = "localhost:9000"
    minio_access_key: str
    minio_secret_key: str
    minio_bucket: str = "files"
    minio_use_ssl: bool = False

    # Upload limits
    max_upload_size_mb: int = 500
    allowed_image_mime: str = "image/jpeg,image/png,image/webp,image/heic"
    allowed_video_mime: str = "video/mp4,video/quicktime"

    # Geocoding (2GIS Catalog API). Empty key disables geocoding — file
    # processing continues without a location tag.
    dgis_api_key: str = ""
    geocoding_cache_ttl_seconds: int = 60 * 60 * 24 * 90  # 90 days
    geocoding_round_decimals: int = 3  # ~110 m bucket for the cache key

    # Qdrant
    qdrant_url: str = "http://qdrant:6333"
    qdrant_image_collection: str = "image_embeddings"

    # CLIP
    clip_model_name: str = "sentence-transformers/clip-ViT-B-32-multilingual-v1"
    clip_image_model_name: str = "clip-ViT-B-32"
    clip_type_threshold: float = 0.26  # min cosine similarity for a special type
    # A special class (receipt/document/screenshot) must beat the `photo` anchor
    # by at least this margin, otherwise the image is treated as a plain photo.
    # Prevents photos containing text/rectangles from being mislabelled.
    clip_type_margin: float = 0.05
    # Higher = stricter search results. 0.25 reliably filters CLIP's "least
    # dissimilar" noise; lower values let through marginal matches.
    semantic_min_score: float = 0.21

    # Face recognition (InsightFace buffalo_l)
    qdrant_face_collection: str = "face_embeddings"
    face_model_pack: str = "buffalo_l"
    face_min_bbox_size: int = 80   # px — smaller faces are dropped
    face_min_det_score: float = 0.75  # detector confidence
    # Cosine SIMILARITY threshold for "same person". ArcFace embeddings of the
    # same person in varied lighting/angle land around 0.35-0.7; different
    # people stay below ~0.3. 0.35 balances recall (merging the same person's
    # varied shots) against precision (not merging different people).
    face_match_threshold: float = 0.35
    min_sources_for_person: int = 3  # distinct file_ids to spawn a person cluster
    # Detector input resolution. Lower = faster but may miss small faces.
    # 640 is the standard; 480 is noticeably faster and fine for portraits.
    face_det_size: int = 640

    # Worker performance: downscale large images before ML so decode/resize/
    # memory costs drop. The model compute itself is fixed, but skipping a
    # 12 MP -> tensor preprocessing each step still helps. 0 disables.
    worker_image_max_side: int = 1920

    # Video processing
    video_keyframe_interval: int = 10  # seconds between keyframes by default
    video_min_keyframes: int = 3
    video_max_keyframes: int = 20
    video_thumbnail_at: float = 5.0  # take thumbnail at this second
    ffmpeg_binary: str = "ffmpeg"
    ffprobe_binary: str = "ffprobe"

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def allowed_mime_types(self) -> set[str]:
        return {
            *self.allowed_image_mime.split(","),
            *self.allowed_video_mime.split(","),
        }

    @property
    def image_mime_types(self) -> set[str]:
        return set(self.allowed_image_mime.split(","))

    @property
    def video_mime_types(self) -> set[str]:
        return set(self.allowed_video_mime.split(","))

    @property
    def is_production(self) -> bool:
        return self.environment.lower() == "production"


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]
