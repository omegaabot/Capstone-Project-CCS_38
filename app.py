# app.py
# ------------------------------------------------------------
# Deepfake Detector (Streamlit)
# - Single or multi-image upload
# - Reads threshold from config.json (if available)
# - Elegant, minimal UI with confidence bars
# ------------------------------------------------------------
import os
import json
import time
from io import BytesIO

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

import albumentations as A
from albumentations.pytorch import ToTensorV2
from torchvision import models

import streamlit as st

# ---------------------
# Basics & Styling
# ---------------------
st.set_page_config(page_title="Deepfake Detector", page_icon="🕵️", layout="wide")

CUSTOM_CSS = """
<style>
/* page */
.block-container { padding-top: 2rem; padding-bottom: 3rem; }
h1,h2,h3 { font-weight: 700; letter-spacing: -0.2px; }

/* result card */
.result-card {
  border-radius: 16px;
  padding: 18px 18px 12px 18px;
  border: 1px solid rgba(0,0,0,0.08);
  background: linear-gradient(180deg, #ffffff 0%, #fafafa 100%);
  box-shadow: 0 8px 24px rgba(0,0,0,0.04);
}
.badge {
  display:inline-block; padding:4px 10px; border-radius:999px;
  font-size:12px; font-weight:600; letter-spacing:.2px;
  background:#eef2ff; color:#3b5bdb; border:1px solid #dfe4ff;
}
.pred-label {
  font-weight:800; font-size:20px; margin-left:6px;
}
.conf-wrap { margin-top:8px; }
.conf-bg {
  width:100%; height:10px; border-radius:999px; background:#eee;
}
.conf-fill {
  height:10px; border-radius:999px; background:#3b82f6;
}
.small { color:#6b7280; font-size:12px; }
hr.soft { border:0; height:1px; background:rgba(0,0,0,0.06); margin:12px 0; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------------------
# Model definition
# ---------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

class SimpleClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_features, 2)
    def forward(self, x):
        return self.backbone(x)

# Albumentations pipeline (matches your training)
TF = A.Compose([
    A.SmallestMaxSize(max_size=256),
    A.CenterCrop(224, 224),
    A.Normalize(mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])

@st.cache_resource
def load_model(weights_path: str):
    model = SimpleClassifier().to(DEVICE)
    state = torch.load(weights_path, map_location=DEVICE)
    model.load_state_dict(state)
    model.eval()
    return model

def preprocess(pil_img: Image.Image) -> torch.Tensor:
    arr = np.array(pil_img.convert("RGB"))
    tensor = TF(image=arr)["image"].unsqueeze(0)  # (1,3,224,224)
    return tensor.to(DEVICE, non_blocking=True)

@torch.inference_mode()
def predict(model: nn.Module, tensor: torch.Tensor) -> float:
    """Return P(fake) as float in [0,1]."""
    logits = model(tensor)
    p_fake = torch.softmax(logits, dim=1)[0, 1].item()
    return float(p_fake)

def load_threshold(default_thr: float = 0.5):
    thr = default_thr
    if os.path.exists("config.json"):
        try:
            cfg = json.load(open("config.json"))
            thr = float(cfg.get("threshold_f1", thr))
        except Exception:
            pass
    return thr

# ---------------------
# Sidebar
# ---------------------
st.sidebar.title("⚙️ Settings")

weights_default = "best_model.pth"
weights_path = st.sidebar.text_input("Model weights path", value=weights_default)
thr_from_cfg = load_threshold(0.5)

use_cfg_thr = st.sidebar.checkbox("Use threshold from config.json", value=True,
                                  help="If enabled, reads threshold_f1 from config.json when available.")
thr = thr_from_cfg if use_cfg_thr else st.sidebar.slider("Decision threshold (P(fake) ≥ thr → FAKE)",
                                                         min_value=0.00, max_value=1.00, value=0.50, step=0.01)

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Device:** `{DEVICE}`")
st.sidebar.markdown("**Tip:** Drag & drop multiple images at once.")

# ---------------------
# Header
# ---------------------
st.title("🕵️ Deepfake Detector")
st.caption("ResNet-18, trained on your Real/Fake dataset • Upload images to evaluate. "
           "Outputs the probability of **FAKE** and a final decision based on the threshold.")

# ---------------------
# Model loading
# ---------------------
if not os.path.exists(weights_path):
    st.warning(f"Model weights not found at **{weights_path}**. "
               f"Put your trained file (e.g., best_model.pth) in the project folder and set the correct path.")
    st.stop()

with st.spinner("Loading model..."):
    model = load_model(weights_path)

# ---------------------
# Uploader
# ---------------------
uploads = st.file_uploader("Upload image(s)", type=["jpg", "jpeg", "png", "bmp", "webp"],
                           accept_multiple_files=True)
if not uploads:
    st.info("Drop image files here or click *Browse files*.")
    st.stop()

# ---------------------
# Batch inference
# ---------------------
cols = st.columns(2)  # two-column grid
start = time.time()

for idx, up in enumerate(uploads):
    # read image
    try:
        pil = Image.open(BytesIO(up.read())).convert("RGB")
    except Exception as e:
        st.error(f"Could not read **{up.name}**: {e}")
        continue

    x = preprocess(pil)
    p_fake = predict(model, x)

    decision = "FAKE" if p_fake >= thr else "REAL"
    conf_pct = int(round(p_fake * 100))

    # choose a column
    container = cols[idx % 2].container()
    with container:
        st.image(pil, use_container_width=True)

        # result card
        st.markdown('<div class="result-card">', unsafe_allow_html=True)
        st.markdown(f'<span class="badge">Prediction</span>'
                    f'<span class="pred-label"> {decision}</span>', unsafe_allow_html=True)

        st.markdown('<div class="conf-wrap">', unsafe_allow_html=True)
        st.markdown(f'<div class="small">P(fake) = <b>{p_fake:.4f}</b> • threshold = <b>{thr:.3f}</b></div>',
                    unsafe_allow_html=True)

        # confidence bar
        bar_html = f'''
        <div class="conf-bg">
            <div class="conf-fill" style="width:{conf_pct}%"></div>
        </div>
        <div class="small" style="margin-top:6px;">Confidence: {conf_pct}%</div>
        '''
        st.markdown(bar_html, unsafe_allow_html=True)

        st.markdown('<hr class="soft"/>', unsafe_allow_html=True)
        st.markdown(f'<div class="small">File: {up.name}</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

elapsed = time.time() - start
st.caption(f"Processed **{len(uploads)}** image(s) in **{elapsed:.2f}s** "
           f"({(len(uploads)/max(elapsed,1e-6)):.2f} img/s).")
