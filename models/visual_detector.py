"""EfficientNet-B0 inference matching notebooks/visual_baseline.ipynb."""
from pathlib import Path
import json
import math

import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn
from torchvision import models, transforms


class VisualDetector:
    def __init__(self, directory):
        directory = Path(directory)
        self.config = json.loads((directory / "visual_config.json").read_text())
        if self.config["architecture"] != "efficientnet_b0":
            raise ValueError("Unsupported visual architecture.")
        self.temperature = float(self.config["temperature"])
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("Invalid visual calibration temperature.")
        self.model = models.efficientnet_b0(weights=None)
        self.model.classifier[1] = nn.Linear(self.model.classifier[1].in_features, 2)
        self.model.load_state_dict(torch.load(directory / "visual_efficientnet_b0.pt", map_location="cpu", weights_only=True))
        self.model.eval()
        size = self.config["size"]
        self.transform = transforms.Compose([
            transforms.Resize((size, size)), transforms.ToTensor(),
            transforms.Normalize(self.config["mean"], self.config["std"]),
        ])
        self.cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        if self.cascade.empty():
            raise RuntimeError("OpenCV face cascade unavailable.")

    def crop(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        boxes = self.cascade.detectMultiScale(
            gray, scaleFactor=self.config["face_scale_factor"],
            minNeighbors=self.config["face_min_neighbors"],
            minSize=tuple(self.config["face_min_size"]),
        )
        if not len(boxes):
            return None
        x, y, w, h = max(boxes, key=lambda b: b[2] * b[3])
        m = int(self.config["face_margin"] * max(w, h))
        crop = frame[max(0,y-m):min(frame.shape[0],y+h+m), max(0,x-m):min(frame.shape[1],x+w+m)]
        return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

    def score(self, logit):
        return float(torch.sigmoid(torch.tensor(float(logit) / self.temperature)))

    def predict(self, path, modality):
        if modality == "image":
            with Image.open(path) as img:
                frames = [(0., cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR))]
            attempted = 1
        elif modality == "video":
            cap = cv2.VideoCapture(str(path))
            frames = []
            attempted = 0
            try:
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = cap.get(cv2.CAP_PROP_FPS)
                if total > 0 and fps > 0 and math.isfinite(fps):
                    positions = np.unique(np.linspace(0, total-1, min(self.config["frames"],total)).astype(int))
                    attempted = len(positions)
                    for pos in positions:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, int(pos))
                        ok, frame = cap.read()
                        if ok:
                            frames.append((float(pos/fps),frame))
            finally:
                cap.release()
        else:
            return {"status":"not_applicable","score":None}
        evidence, input_tensors = [], []
        for seconds, frame in frames:
            face = self.crop(frame)
            if face is not None:
                input_tensors.append(self.transform(Image.fromarray(face)))
                evidence.append({"seconds": seconds})
        if not evidence:
            return {"status":"no_face_or_decodable_frames","score":None,"samples_attempted":attempted,"samples_scored":0}
        with torch.inference_mode():
            logits = self.model(torch.stack(input_tensors))
            differences = (logits[:,1]-logits[:,0]).tolist()
        for item, logit in zip(evidence, differences):
            item["score"] = self.score(logit)
        return {"status":"scored","score":self.score(np.mean(differences)),
                "samples_attempted":attempted,"samples_scored":len(evidence),"timeline":evidence,
                "model":"EfficientNet-B0","scope":"Face-centered manipulation only; image use is not validated by the video pilot."}
