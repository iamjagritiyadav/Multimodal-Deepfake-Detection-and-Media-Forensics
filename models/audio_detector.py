"""Checkpoint-backed Wav2Vec2 speech anti-spoofing inference."""
from pathlib import Path
import json
import math
import shutil
import subprocess

import numpy as np
import torch
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForSequenceClassification


class AudioDetector:
    def __init__(self, directory):
        directory = Path(directory)
        self.config = json.loads((directory / "audio_config.json").read_text())
        if self.config["architecture"] != "wav2vec2_sequence_classification":
            raise ValueError("Unsupported audio architecture.")
        self.temperature = float(self.config["temperature"])
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("Invalid audio calibration temperature.")
        self.processor = Wav2Vec2FeatureExtractor.from_pretrained(directory/"wav2vec2_spoof", local_files_only=True)
        self.model = Wav2Vec2ForSequenceClassification.from_pretrained(directory/"wav2vec2_spoof",local_files_only=True)
        self.model.eval()

    def predict(self, path, duration):
        ffmpeg=shutil.which("ffmpeg")
        if not ffmpeg:
            return {"status":"ffmpeg_unavailable","score":None}
        if not isinstance(duration,(int,float)) or not math.isfinite(duration) or duration<=0:
            return {"status":"unknown_duration","score":None}
        rate=int(self.config["sample_rate"])
        seconds=float(self.config["window_seconds"])
        start=max(0.,(duration-seconds)/2)
        cmd=[ffmpeg,"-nostdin","-v","error","-protocol_whitelist","file,pipe",
             "-ss",str(start),"-i",str(path),"-map","0:a:0","-t",str(seconds),
             "-ac","1","-ar",str(rate),"-f","f32le","pipe:1"]
        try:
            result=subprocess.run(cmd,capture_output=True,check=True,timeout=30)
        except (OSError,subprocess.SubprocessError):
            return {"status":"no_decodable_audio","score":None}
        wave=np.frombuffer(result.stdout,dtype="<f4").copy()
        n=round(rate*seconds)
        if not len(wave) or not np.isfinite(wave).all() or np.max(np.abs(wave))<1e-4:
            return {"status":"no_usable_audio","score":None}
        if len(wave)<n:
            wave=np.pad(wave,(0,n-len(wave)))
        else:
            wave=wave[:n]
        inputs=self.processor(wave,sampling_rate=rate,return_tensors="pt",return_attention_mask=False)
        with torch.inference_mode():
            logits=self.model(input_values=inputs.input_values).logits[0]
            score=float(torch.sigmoid((logits[1]-logits[0])/self.temperature))
        return {"status":"scored","score":score,"model":"Wav2Vec2",
                "start_seconds":start,"end_seconds":min(start+seconds,duration),
                "scope":"Center speech window only; non-speech content and other windows are not validated."}
