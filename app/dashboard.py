"""VeriFusion AI: upload, inspect and analyze available model evidence."""
from pathlib import Path
import json
import sys
import tempfile
from dataclasses import replace

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

import pandas as pd
import streamlit as st
from preprocessing.media_loader import MediaValidationError, inspect_media
from fusion.weighted_fusion import fuse_scores

ARTIFACTS=ROOT/"artifacts"
st.set_page_config(page_title="VeriFusion AI",page_icon="🔎",layout="wide")
st.title("VeriFusion AI")
st.caption("Multimodal media forensics")
st.warning("Research prototype. Model scores are not proof of manipulation or authenticity. Do not use them as the sole basis for decisions.")

@st.cache_resource
def visual_model():
    from models.visual_detector import VisualDetector
    return VisualDetector(ARTIFACTS/"visual_artifacts")

@st.cache_resource
def audio_model():
    from models.audio_detector import AudioDetector
    return AudioDetector(ARTIFACTS/"audio_artifacts")

def available_visual():
    base=ARTIFACTS/"visual_artifacts"
    return (base/"visual_config.json").is_file() and (base/"visual_efficientnet_b0.pt").is_file()

def available_audio():
    base=ARTIFACTS/"audio_artifacts"
    return (base/"audio_config.json").is_file() and (base/"wav2vec2_spoof"/"model.safetensors").is_file()

def attempt(detector,available,path,*args):
    if not available:
        return {"status":"checkpoint_unavailable","score":None}
    try:
        return detector().predict(path,*args)
    except Exception as exc:
        return {"status":"inference_error","score":None,"error":type(exc).__name__}

with st.sidebar:
    st.subheader("Model readiness")
    st.write("Visual ·", "Checkpoint present" if available_visual() else "Awaiting trained weights")
    st.write("Audio ·", "Checkpoint present" if available_audio() else "Awaiting trained weights")
    st.caption("Checkpoints must come from the documented training/export notebooks.")

uploaded=st.file_uploader("Upload media",type=["jpg","jpeg","png","mp4","mov","avi","webm","wav","mp3","flac"])
if uploaded is None:
    st.stop()

st.caption(f"{uploaded.name} · {uploaded.size/(1024*1024):.2f} MB")
if not st.button("Analyze media",type="primary",use_container_width=True):
    st.stop()

if uploaded.size>200*1024*1024:
    st.error("File exceeds the 200 MB limit.")
    st.stop()

suffix=Path(uploaded.name).suffix.lower()
temporary_path=None
with st.spinner("Inspecting and analyzing available modalities…"):
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix,delete=False) as tmp:
            temporary_path=Path(tmp.name)
            uploaded.seek(0)
            while chunk:=uploaded.read(1024*1024):
                tmp.write(chunk)
        info=replace(inspect_media(temporary_path),name=Path(uploaded.name).name)
        visual={"status":"not_applicable","score":None}
        audio={"status":"not_applicable","score":None}
        if info.modality in ("image","video"):
            visual=attempt(visual_model,available_visual(),temporary_path,info.modality)
        if info.modality=="audio" or (info.modality=="video" and "audio" in info.metadata.get("streams",[])):
            audio=attempt(audio_model,available_audio(),temporary_path,info.metadata.get("duration_seconds",0))
        fusion=fuse_scores(visual.get("score"),audio.get("score"))
        report={"media":info.to_dict(),"visual":visual,"audio":audio,"fusion":fusion,
                "limitations":["Pilot models, not validated for all manipulation methods.","Fusion weights have not been trained or validated on paired audiovisual data.","Model scores are not evidence of definitive authenticity."]}
    except MediaValidationError as exc:
        st.error(str(exc))
        st.stop()
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

def score_label(result):
    return f"{result['score']*100:.1f}%" if result.get("score") is not None else "Unavailable"

st.subheader("Forensic model evidence")
left,center,right=st.columns(3)
left.metric("Visual manipulation score",score_label(visual))
left.caption(visual["status"].replace("_"," "))
center.metric("Synthetic speech score",score_label(audio))
center.caption(audio["status"].replace("_"," "))
right.metric("Experimental fusion score",score_label(fusion))
right.caption(fusion["status"].replace("_"," "))

if fusion.get("disagreement"):
    st.warning("The modalities disagree. Review individual evidence rather than relying on the fused score.")
if fusion.get("reason"):
    st.caption(fusion["reason"])
if visual.get("scope"):
    st.caption(visual["scope"])
if audio.get("scope"):
    st.caption(audio["scope"])

if visual.get("timeline"):
    st.subheader("Visual frame score timeline")
    df=pd.DataFrame(visual["timeline"]).set_index("seconds")
    st.line_chart(df)
    st.caption(f"{visual['samples_scored']} / {visual['samples_attempted']} sampled frames yielded face evidence.")
if audio.get("start_seconds") is not None:
    st.subheader("Analyzed audio window")
    st.write(f"{audio['start_seconds']:.2f}s to {audio['end_seconds']:.2f}s")

with st.expander("File information and report",expanded=True):
    st.json(report)
st.download_button("Export forensic report",data=json.dumps(report,indent=2),file_name="verifusion_report.json",mime="application/json")
