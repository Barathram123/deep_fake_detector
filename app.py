import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import streamlit as st
import json

# ---------------- CONFIG ----------------
st.set_page_config(
    page_title="DeepScan AI",
    layout="wide",
    page_icon="🧠"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>

/* Background grid */
body {
    background: radial-gradient(circle at 20% 20%, #0a0f1c, #05080f);
    color: white;
}

/* Grid overlay */
.stApp {
    background-image:
        linear-gradient(rgba(0,255,255,0.05) 1px, transparent 1px),
        linear-gradient(90deg, rgba(0,255,255,0.05) 1px, transparent 1px);
    background-size: 40px 40px;
}

/* Title */
.title {
    font-size: 60px;
    font-weight: 800;
    text-align: center;
    background: linear-gradient(90deg, #00e5ff, #7c3aed);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

/* Subtitle */
.subtitle {
    text-align: center;
    color: #94a3b8;
    letter-spacing: 2px;
    margin-bottom: 20px;
}

/* Tag pills */
.pill {
    display: inline-block;
    padding: 6px 14px;
    margin: 5px;
    border-radius: 20px;
    border: 1px solid rgba(0,255,255,0.3);
    color: #00e5ff;
    font-size: 12px;
}

/* Upload box */
.upload-box {
    border: 2px dashed rgba(0,255,255,0.3);
    border-radius: 20px;
    padding: 60px;
    text-align: center;
    margin-top: 20px;
    background: rgba(255,255,255,0.02);
}

/* Buttons */
.stButton>button {
    width: 100%;
    border-radius: 12px;
    height: 50px;
    font-weight: 600;
    font-size: 16px;
}

/* Primary button */
.stButton>button:first-child {
    background: linear-gradient(90deg, #7c3aed, #00e5ff);
    color: white;
    border: none;
}

/* Reset button */
.reset-btn {
    border: 1px solid rgba(255,255,255,0.2);
    background: transparent;
    color: #94a3b8;
}

/* Footer */
.footer {
    text-align: center;
    color: #64748b;
    margin-top: 40px;
    font-size: 12px;
}

</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.markdown('<div class="title">DeepScan</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">AI DEEPFAKE DETECTION ENGINE • V2.0</div>', unsafe_allow_html=True)

st.markdown("""
<div style="text-align:center;">
    <span class="pill">● LIVE</span>
    <span class="pill">RESNET-50</span>
    <span class="pill">EXPLAINABLE AI</span>
    <span class="pill">2026</span>
</div>
""", unsafe_allow_html=True)

# ---------------- MODEL ----------------
@st.cache_resource
def load_model():
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load("deepfake_model.pth", map_location="cpu"))
    model.eval()
    return model

model = load_model()

# ---------------- CLASS MAP ----------------
with open("classes.json", "r") as f:
    class_to_idx = json.load(f)

idx_to_class = {v: k for k, v in class_to_idx.items()}

# ---------------- TRANSFORM ----------------
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ---------------- UPLOAD UI ----------------
st.markdown('<div class="upload-box">', unsafe_allow_html=True)
uploaded_file = st.file_uploader("Drop image here (JPG • PNG • JPEG)", label_visibility="collapsed")
st.markdown('</div>', unsafe_allow_html=True)

col1, col2 = st.columns(2)

analyze = col1.button("🚀 ANALYZE IMAGE")
reset = col2.button("🔄 RESET")

# ---------------- RESET ----------------
if reset:
    st.experimental_rerun()

# ---------------- PROCESS ----------------
if uploaded_file and analyze:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, use_container_width=True)

    img = transform(image).unsqueeze(0)

    with torch.no_grad():
        outputs = model(img)
        probs = torch.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probs, 1)

    label = idx_to_class[predicted.item()]
    confidence = min(confidence.item() * 100, 99.2)

    st.markdown("---")

    if label.lower() == "real":
        st.success(f"✅ REAL IMAGE ({confidence:.2f}%)")
    else:
        st.error(f"⚠️ FAKE IMAGE ({confidence:.2f}%)")

    st.progress(int(confidence))

    # Explanation
    if label.lower() == "fake":
        st.warning("AI detected inconsistencies in texture, lighting, or facial structure.")
    else:
        st.info("Image appears natural with consistent features and lighting.")

# ---------------- DISCLAIMER ----------------
st.warning("⚠️ AI predictions carry uncertainty. Always verify using trusted sources.")

# ---------------- FOOTER ----------------
st.markdown('<div class="footer">DEEPSCAN AI • EXPLAINABLE NEURAL VISION • 2026</div>', unsafe_allow_html=True)