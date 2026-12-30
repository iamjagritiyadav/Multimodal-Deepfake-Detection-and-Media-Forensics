# Kaggle pilot training

1. Download notebooks/visual_baseline.ipynb and notebooks/audio_baseline.ipynb from this repository.
2. Import each into a separate Kaggle notebook, enable GPU + Internet, and attach the appropriate input.
3. Visual: https://www.kaggle.com/competitions/deepfake-detection-challenge/data . Accept the competition terms and attach the labelled training sample. The notebook discovers metadata.json and groups known derivatives by original source before face extraction.
4. Audio: https://zenodo.org/records/6906306 . Obtain ASVspoof 2019 Logical Access (not Physical Access), extract the train/dev/eval FLAC and CM protocol files, and attach a private input dataset according to the applicable terms.
5. Run all cells. Download visual_artifacts.zip and audio_artifacts.zip from /kaggle/working, together with the notebook outputs.
6. Extract those directories under artifacts/ (see artifacts/README.md). Install the requirements and FFmpeg, then start the Streamlit application:

    python -m streamlit run app/dashboard.py

Both notebooks are pilot baselines, not verified production checkpoints. No GPU training has been performed by this repository change. Cross-dataset generalization, deployment calibration, Grad-CAM and paired-data learned fusion remain future work. Model and dataset terms must be checked before public deployment.

For the learned fusion evaluation, request access to FakeAVCeleb from its authors: https://github.com/DASH-Lab/FakeAVCeleb . Keep identities separated when constructing paired fusion training/validation/test splits.
