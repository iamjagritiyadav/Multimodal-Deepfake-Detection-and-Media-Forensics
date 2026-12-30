# Model artifacts
Extract the two exported Kaggle ZIPs into this directory so the files look like:

    artifacts/visual_artifacts/visual_config.json
    artifacts/visual_artifacts/visual_efficientnet_b0.pt
    artifacts/audio_artifacts/audio_config.json
    artifacts/audio_artifacts/wav2vec2_spoof/config.json
    artifacts/audio_artifacts/wav2vec2_spoof/model.safetensors
    artifacts/audio_artifacts/wav2vec2_spoof/preprocessor_config.json

Do not commit checkpoint weights to GitHub directly. Use an authorized deployment artifact store after reviewing model/dataset terms. Missing weights are reported as unavailable. Model metrics and visual/video coverage are experimental and dataset-specific.
