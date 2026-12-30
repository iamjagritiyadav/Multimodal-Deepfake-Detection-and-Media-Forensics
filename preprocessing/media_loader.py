"""Validated media intake and metadata extraction.

This module does not classify a file as authentic or manipulated.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import hashlib
import mimetypes
import wave

from PIL import Image, UnidentifiedImageError


ALLOWED_SUFFIXES = {
    ".jpg": "image", ".jpeg": "image", ".png": "image",
    ".wav": "audio", ".mp3": "audio", ".flac": "audio",
    ".mp4": "video", ".mov": "video", ".avi": "video", ".webm": "video",
}
MAX_BYTES = 200 * 1024 * 1024
CHUNK_SIZE = 1024 * 1024


class MediaValidationError(ValueError):
    """Raised when an input cannot be safely accepted."""


@dataclass(frozen=True)
class MediaInfo:
    name: str
    modality: str
    size_bytes: int
    sha256: str
    mime_type: str
    metadata: dict

    def to_dict(self) -> dict:
        return asdict(self)


def inspect_media(path: str | Path, *, max_bytes: int = MAX_BYTES) -> MediaInfo:
    """Inspect an existing local file without running AI inference.

    Suffix checks are followed by format identification for images and WAV files.
    Video and compressed audio are identified by FFprobe when installed;
    otherwise inspection fails closed rather than trusting a file extension.
    """
    path = Path(path)
    if not path.is_file():
        raise MediaValidationError("Media file does not exist.")
    category = ALLOWED_SUFFIXES.get(path.suffix.lower())
    if category is None:
        raise MediaValidationError("Unsupported file extension.")
    size = path.stat().st_size
    if size == 0 or size > max_bytes:
        raise MediaValidationError("File is empty or exceeds the configured size limit.")

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK_SIZE), b""):
            digest.update(chunk)

    metadata: dict = {}
    if category == "image":
        try:
            with Image.open(path) as img:
                image_format = img.format
                img.verify()
            if image_format not in {"JPEG", "PNG"}:
                raise MediaValidationError("Image content does not match supported formats.")
            with Image.open(path) as img:
                metadata = {"format": image_format, "width": img.width, "height": img.height}
        except (UnidentifiedImageError, OSError, SyntaxError) as exc:
            raise MediaValidationError("Invalid image content.") from exc
    elif path.suffix.lower() == ".wav":
        try:
            with wave.open(str(path), "rb") as sound:
                rate = sound.getframerate()
                metadata = {
                    "channels": sound.getnchannels(),
                    "sample_rate": rate,
                    "duration_seconds": round(sound.getnframes() / rate, 3) if rate else 0,
                }
        except (wave.Error, EOFError, OSError) as exc:
            raise MediaValidationError("Invalid WAV file.") from exc
    else:
        import json
        import shutil
        import subprocess

        ffprobe = shutil.which("ffprobe")
        if not ffprobe:
            raise MediaValidationError("FFprobe is required for this media format.")
        try:
            result = subprocess.run(
                [ffprobe, "-v", "error", "-show_entries",
                 "format=duration,format_name:stream=codec_type",
                 "-of", "json", str(path)],
                capture_output=True, text=True, timeout=20, check=True,
            )
            probe = json.loads(result.stdout)
            streams = probe.get("streams", [])
            expected = "video" if category == "video" else "audio"
            if not any(s.get("codec_type") == expected for s in streams):
                raise MediaValidationError("File contains no expected media stream.")
            metadata = {
                "format": probe.get("format", {}).get("format_name"),
                "duration_seconds": float(probe.get("format", {}).get("duration") or 0),
                "streams": [s.get("codec_type") for s in streams],
            }
        except (subprocess.SubprocessError, ValueError, json.JSONDecodeError) as exc:
            raise MediaValidationError("Failed to inspect media with FFprobe.") from exc

    return MediaInfo(
        name=path.name, modality=category, size_bytes=size,
        sha256=digest.hexdigest(),
        mime_type=mimetypes.guess_type(path.name)[0] or "application/octet-stream",
        metadata=metadata,
    )
