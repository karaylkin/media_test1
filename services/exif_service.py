"""EXIF metadata extraction (date, GPS) from image bytes using Pillow."""
from __future__ import annotations

import io
import logging
from dataclasses import dataclass
from datetime import datetime, timezone

from PIL import Image
from PIL.ExifTags import GPSTAGS, TAGS

logger = logging.getLogger("media-cloud.exif")


@dataclass
class ExifMetadata:
    taken_at: datetime | None = None
    lat: float | None = None
    lng: float | None = None

    @property
    def has_gps(self) -> bool:
        return self.lat is not None and self.lng is not None


def _dms_to_decimal(dms: tuple, ref) -> float | None:
    """Convert EXIF GPS (degrees, minutes, seconds) tuple to a signed decimal.

    `ref` may arrive as a str ('N'/'S'/'E'/'W') or as bytes (b'N'); some
    cameras even store the whole coordinate as a single decimal instead of
    a 3-tuple — all of these are handled here.
    """
    if isinstance(ref, bytes):
        ref = ref.decode("ascii", errors="ignore")
    ref = (ref or "").strip().upper()

    try:
        seq = list(dms)
    except TypeError:
        # Single scalar already in decimal degrees.
        try:
            value = float(dms)
        except (TypeError, ValueError):
            return None
        return -value if ref in ("S", "W") else value

    try:
        d = float(seq[0]) if len(seq) > 0 else 0.0
        m = float(seq[1]) if len(seq) > 1 else 0.0
        s = float(seq[2]) if len(seq) > 2 else 0.0
    except (TypeError, ValueError):
        return None

    value = d + m / 60.0 + s / 3600.0
    if ref in ("S", "W"):
        value = -value
    return value


def _parse_taken_at(raw: str) -> datetime | None:
    """EXIF DateTimeOriginal is 'YYYY:MM:DD HH:MM:SS' (local time, no zone)."""
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y:%m:%dT%H:%M:%S"):
        try:
            dt = datetime.strptime(raw, fmt)
            return dt.replace(tzinfo=timezone.utc)
        except (ValueError, TypeError):
            continue
    return None


def extract_exif(image_bytes: bytes) -> ExifMetadata:
    """Best-effort extraction. Never raises — returns an empty ExifMetadata
    on any failure so the processing pipeline isn't blocked by broken EXIF."""
    meta = ExifMetadata()

    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            exif = img.getexif()
            if not exif:
                return meta

            # Top-level tags (DateTime, Make, Model, etc.)
            top_tags = {TAGS.get(tag_id, tag_id): value for tag_id, value in exif.items()}

            # Exif sub-IFD holds DateTimeOriginal, lens info, etc. Pillow exposes
            # it via get_ifd(0x8769) — but only AFTER calling getexif().
            exif_ifd = exif.get_ifd(0x8769) if hasattr(exif, "get_ifd") else {}
            sub_tags = {TAGS.get(tag_id, tag_id): value for tag_id, value in exif_ifd.items()}

            raw_date = (
                sub_tags.get("DateTimeOriginal")
                or top_tags.get("DateTimeOriginal")
                or top_tags.get("DateTime")
            )
            if isinstance(raw_date, str):
                meta.taken_at = _parse_taken_at(raw_date)

            gps_ifd = exif.get_ifd(0x8825) if hasattr(exif, "get_ifd") else None
            if gps_ifd:
                gps = {GPSTAGS.get(k, k): v for k, v in gps_ifd.items()}
                lat = gps.get("GPSLatitude")
                lat_ref = gps.get("GPSLatitudeRef")
                lng = gps.get("GPSLongitude")
                lng_ref = gps.get("GPSLongitudeRef")
                if lat and lng and lat_ref and lng_ref:
                    meta.lat = _dms_to_decimal(lat, lat_ref)
                    meta.lng = _dms_to_decimal(lng, lng_ref)
    except Exception as exc:  # noqa: BLE001
        logger.debug("EXIF extraction failed: %s", exc)
        return ExifMetadata()

    return meta
