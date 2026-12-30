# Phase 1 — Runnable media intake

This milestone implements **file validation and metadata inspection only**, not deepfake detection.

## Setup

Python 3.10+ and an optional FFmpeg installation (for MP3, FLAC and video) are required.

```bash
python -m venv .venv
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
streamlit run app/dashboard.py
```

Accepted inputs: JPEG, PNG, WAV, MP3, FLAC, MP4, MOV, AVI, WEBM. Input size is limited to 200 MB. Images and WAV files are validated by local decoders; other media requires FFprobe installed on PATH. Uploaded media is handled in temporary files, which are removed after inspection.

Output contains media modality, file size, SHA-256 hash, MIME type inferred from extension, and basic format-specific metadata. This information does **not** prove that media is authentic.

## Next steps

1. Add media-duration and resolution limits, stream-level validation, and media decoding safeguards.
2. Integrate and evaluate a licensed visual deepfake classifier using held-out samples.
3. Integrate a verified audio spoofing classifier.
4. Add calibrated multimodal fusion only after baseline evaluation.
5. Add explanations and a forensic evidence report with uncertainty disclosures.
