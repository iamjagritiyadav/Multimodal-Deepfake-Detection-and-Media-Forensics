from pathlib import Path
import wave

import pytest
from PIL import Image

from preprocessing.media_loader import MediaValidationError, inspect_media


def test_valid_png(tmp_path: Path):
    path = tmp_path / "sample.png"
    Image.new("RGB", (16, 12), "white").save(path)
    result = inspect_media(path)
    assert result.modality == "image"
    assert result.metadata["width"] == 16
    assert len(result.sha256) == 64


def test_invalid_image_rejected(tmp_path: Path):
    path = tmp_path / "fake.png"
    path.write_bytes(b"not actually an image")
    with pytest.raises(MediaValidationError):
        inspect_media(path)


def test_unsupported_file_rejected(tmp_path: Path):
    path = tmp_path / "payload.exe"
    path.write_bytes(b"example")
    with pytest.raises(MediaValidationError):
        inspect_media(path)


def test_valid_wav(tmp_path: Path):
    path = tmp_path / "sample.wav"
    with wave.open(str(path), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(16000)
        writer.writeframes(b"\\x00" * 32000)
    result = inspect_media(path)
    assert result.modality == "audio"
    assert result.metadata["duration_seconds"] == 1.0


def test_file_size_limit(tmp_path: Path):
    path = tmp_path / "tiny.wav"
    path.write_bytes(b"1234")
    with pytest.raises(MediaValidationError):
        inspect_media(path, max_bytes=3)
