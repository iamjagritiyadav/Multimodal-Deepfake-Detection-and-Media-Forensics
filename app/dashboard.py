"""Streamlit media-intake MVP: no fake deepfake classification scores."""
from pathlib import Path
import tempfile

import streamlit as st

from preprocessing.media_loader import MediaValidationError, inspect_media

st.set_page_config(page_title="VeriFusion AI", page_icon="🔎", layout="wide")
st.title("VeriFusion AI")
st.caption("Digital Media Forensics · Phase 1: Media Intake")
st.info("This prototype validates files and extracts metadata. Deepfake detection models are not yet integrated.")

uploaded = st.file_uploader(
    "Upload an image, audio clip, or video",
    type=["jpg", "jpeg", "png", "wav", "mp3", "flac", "mp4", "mov", "avi", "webm"],
)
if uploaded is not None:
    if uploaded.size > 200 * 1024 * 1024:
        st.error("File exceeds the 200 MB limit.")
    else:
        suffix = Path(uploaded.name).suffix.lower()
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                temporary_path = Path(tmp.name)
                while chunk := uploaded.read(1024 * 1024):
                    tmp.write(chunk)
            info = inspect_media(temporary_path)
            st.success("Media inspection successful")
            st.json(info.to_dict())
            st.caption("SHA-256 can help identify identical file bytes; it does not prove authenticity.")
        except MediaValidationError as exc:
            st.error(str(exc))
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
