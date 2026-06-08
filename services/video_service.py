"""ffmpeg / ffprobe wrapper used by the video processing pipeline.

We shell out to ffmpeg binaries via subprocess — that's simpler and more
reliable than any Python binding, and ffmpeg is already in the worker image.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from app.core.config import get_settings

logger = logging.getLogger("media-cloud.video")


@dataclass
class VideoMetadata:
    duration: float | None = None
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    taken_at: datetime | None = None
    geo_lat: float | None = None
    geo_lng: float | None = None


@dataclass
class Keyframe:
    image: Image.Image
    timestamp: float


def _parse_iso_location(value: str | None) -> tuple[float | None, float | None]:
    """MP4 metadata stores GPS as an ISO 6709 string like '+43.5855+039.7231/'."""
    if not value:
        return None, None
    s = value.strip().rstrip("/")
    # Find boundary between latitude and longitude (next +/- after the first char)
    if not s or s[0] not in "+-":
        return None, None
    boundary = -1
    for i in range(1, len(s)):
        if s[i] in "+-":
            boundary = i
            break
    if boundary == -1:
        return None, None
    try:
        lat = float(s[:boundary])
        lng = float(s[boundary:])
    except ValueError:
        return None, None
    return lat, lng


def _parse_ffmpeg_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    # ffmpeg's "creation_time" is typically ISO 8601 with Z, e.g. 2024-07-04T18:33:45.000000Z
    for fmt in (
        "%Y-%m-%dT%H:%M:%S.%fZ",
        "%Y-%m-%dT%H:%M:%SZ",
        "%Y-%m-%d %H:%M:%S",
    ):
        try:
            return datetime.strptime(value, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


async def _run(cmd: list[str], *, timeout: int = 120) -> subprocess.CompletedProcess:
    """Run a subprocess in a thread so the event loop stays responsive."""
    def _sync_run() -> subprocess.CompletedProcess:
        return subprocess.run(
            cmd,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    return await asyncio.to_thread(_sync_run)


async def extract_metadata(video_path: Path) -> VideoMetadata:
    """Run ffprobe and pull out duration, dimensions, fps, capture time, GPS."""
    settings = get_settings()
    proc = await _run(
        [
            settings.ffprobe_binary,
            "-v", "error",
            "-print_format", "json",
            "-show_format",
            "-show_streams",
            str(video_path),
        ],
        timeout=30,
    )
    if proc.returncode != 0:
        logger.warning("ffprobe failed for %s: %s", video_path, proc.stderr[:200])
        return VideoMetadata()

    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return VideoMetadata()

    meta = VideoMetadata()

    fmt = payload.get("format") or {}
    if "duration" in fmt:
        try:
            meta.duration = float(fmt["duration"])
        except (ValueError, TypeError):
            pass

    tags = fmt.get("tags") or {}
    meta.taken_at = (
        _parse_ffmpeg_datetime(tags.get("creation_time"))
        or _parse_ffmpeg_datetime(tags.get("date"))
    )
    # iPhone writes GPS into "com.apple.quicktime.location.ISO6709"
    loc = (
        tags.get("com.apple.quicktime.location.ISO6709")
        or tags.get("location")
        or tags.get("location-eng")
    )
    meta.geo_lat, meta.geo_lng = _parse_iso_location(loc)

    # First video stream
    for stream in payload.get("streams") or []:
        if stream.get("codec_type") != "video":
            continue
        w = stream.get("width")
        h = stream.get("height")
        if w and h:
            meta.width = int(w)
            meta.height = int(h)
        fps_raw = stream.get("r_frame_rate") or stream.get("avg_frame_rate")
        if fps_raw and "/" in fps_raw:
            num, den = fps_raw.split("/")
            try:
                num_f = float(num)
                den_f = float(den)
                if den_f > 0:
                    meta.fps = num_f / den_f
            except ValueError:
                pass
        break

    return meta


async def generate_thumbnail(
    video_path: Path,
    output_path: Path,
    *,
    at_second: float | None = None,
) -> bool:
    """Save a single JPEG frame as the video's thumbnail."""
    settings = get_settings()
    seek = at_second if at_second is not None else settings.video_thumbnail_at
    proc = await _run(
        [
            settings.ffmpeg_binary,
            "-y",
            "-ss", f"{max(0.0, seek):.2f}",
            "-i", str(video_path),
            "-frames:v", "1",
            "-q:v", "2",
            str(output_path),
        ],
        timeout=60,
    )
    if proc.returncode != 0 or not output_path.exists():
        # Retry at second 0 in case the clip is shorter than `at_second`.
        if seek > 0:
            return await generate_thumbnail(video_path, output_path, at_second=0.0)
        logger.warning("Thumbnail generation failed: %s", proc.stderr[:200])
        return False
    return True


async def apply_faststart(input_path: Path, output_path: Path) -> bool:
    """Rewrite the MP4 so the moov atom sits at the start of the file.

    This lets browsers start playback before the whole file is downloaded.
    No transcoding — just copies streams.
    """
    settings = get_settings()
    proc = await _run(
        [
            settings.ffmpeg_binary,
            "-y",
            "-i", str(input_path),
            "-c", "copy",
            "-movflags", "+faststart",
            str(output_path),
        ],
        timeout=180,
    )
    if proc.returncode != 0 or not output_path.exists():
        logger.warning("faststart failed: %s", proc.stderr[:200])
        return False
    return True


async def extract_keyframes(
    video_path: Path,
    *,
    duration: float | None = None,
) -> list[Keyframe]:
    """Pull N evenly-spaced keyframes from the video for ML processing."""
    settings = get_settings()

    if duration is None or duration <= 0:
        meta = await extract_metadata(video_path)
        duration = meta.duration or 0.0
    if duration <= 0:
        return []

    # Decide how many frames we want.
    estimated = max(
        settings.video_min_keyframes,
        min(settings.video_max_keyframes, int(duration // settings.video_keyframe_interval)),
    )
    n = max(settings.video_min_keyframes, min(settings.video_max_keyframes, estimated))

    # Evenly distribute timestamps, skipping the very first/last frame so we
    # don't grab black intro/outro.
    if n == 1:
        timestamps = [duration / 2.0]
    else:
        step = duration / (n + 1)
        timestamps = [step * (i + 1) for i in range(n)]

    frames: list[Keyframe] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        for idx, ts in enumerate(timestamps):
            out_path = Path(tmpdir) / f"frame_{idx:03d}.jpg"
            proc = await _run(
                [
                    settings.ffmpeg_binary,
                    "-y",
                    "-ss", f"{ts:.2f}",
                    "-i", str(video_path),
                    "-frames:v", "1",
                    "-q:v", "3",
                    str(out_path),
                ],
                timeout=30,
            )
            if proc.returncode != 0 or not out_path.exists():
                continue
            try:
                img = Image.open(out_path).convert("RGB")
                img.load()  # decode now while the temp file is alive
                frames.append(Keyframe(image=img, timestamp=ts))
            except Exception as exc:  # noqa: BLE001
                logger.debug("Failed to load keyframe at %.2fs: %s", ts, exc)

    logger.info(
        "extracted %d keyframes from %s (duration=%.1fs, requested=%d)",
        len(frames),
        video_path.name,
        duration,
        n,
    )
    return frames
