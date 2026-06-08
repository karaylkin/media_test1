"""MinIO (S3-compatible) client wrapper for file storage."""
from __future__ import annotations

import io
from datetime import timedelta
from typing import BinaryIO

from minio import Minio
from minio.error import S3Error

from app.core.config import get_settings

settings = get_settings()


class StorageClient:
    """Thin wrapper around the MinIO Python SDK."""

    def __init__(self) -> None:
        self._internal = Minio(
            endpoint=settings.minio_endpoint,
            access_key=settings.minio_access_key,
            secret_key=settings.minio_secret_key,
            secure=settings.minio_use_ssl,
        )
        self.bucket = settings.minio_bucket
        # Stored as the host:port the browser uses to reach MinIO. We don't
        # build a second Minio client for it because the SDK does a live
        # GET to that host during presign (to look up the bucket region),
        # which would fail when run from inside the backend container.
        self._public_endpoint = settings.minio_public_endpoint
        self._public_scheme = "https" if settings.minio_use_ssl else "http"

    def ensure_bucket(self) -> None:
        if not self._internal.bucket_exists(self.bucket):
            self._internal.make_bucket(self.bucket)

    def put_object(
        self,
        key: str,
        stream: BinaryIO,
        length: int,
        content_type: str,
    ) -> None:
        self._internal.put_object(
            self.bucket,
            key,
            stream,
            length=length,
            content_type=content_type,
        )

    def put_bytes(self, key: str, data: bytes, content_type: str) -> None:
        self._internal.put_object(
            self.bucket,
            key,
            io.BytesIO(data),
            length=len(data),
            content_type=content_type,
        )

    def remove_object(self, key: str) -> None:
        try:
            self._internal.remove_object(self.bucket, key)
        except S3Error:
            pass

    def get_object_bytes(self, key: str) -> bytes:
        """Download the whole object into memory. Used by the worker for small files."""
        response = self._internal.get_object(self.bucket, key)
        try:
            return response.read()
        finally:
            response.close()
            response.release_conn()

    def download_to_path(self, key: str, dest: str) -> None:
        """Stream an object to a local file (used for videos — too big for RAM)."""
        self._internal.fget_object(self.bucket, key, dest)

    def upload_file(self, key: str, src_path: str, content_type: str) -> None:
        self._internal.fput_object(self.bucket, key, src_path, content_type=content_type)

    def presign_get(self, key: str, expires_seconds: int = 3600) -> str:
        # Generate the signature against the internal endpoint (no network
        # call needed; MinIO uses the configured region "us-east-1" by
        # default and presigning is local arithmetic). Then rewrite the
        # host:port part so the browser can reach MinIO via its
        # docker-host-mapped port (e.g. localhost:9000).
        url = self._internal.presigned_get_object(
            self.bucket,
            key,
            expires=timedelta(seconds=expires_seconds),
        )
        try:
            from urllib.parse import urlparse, urlunparse

            parsed = urlparse(url)
            rebuilt = parsed._replace(
                scheme=self._public_scheme,
                netloc=self._public_endpoint,
            )
            return urlunparse(rebuilt)
        except Exception:  # noqa: BLE001 — fall back to whatever SDK returned
            return url

    def health_check(self) -> bool:
        try:
            return self._internal.bucket_exists(self.bucket)
        except Exception:
            return False


_client: StorageClient | None = None


def get_storage() -> StorageClient:
    global _client
    if _client is None:
        _client = StorageClient()
    return _client
