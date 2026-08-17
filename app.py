{\rtf1\ansi\ansicpg1252\cocoartf2869
\cocoatextscaling0\cocoaplatform0{\fonttbl\f0\fswiss\fcharset0 Helvetica;}
{\colortbl;\red255\green255\blue255;}
{\*\expandedcolortbl;;}
\margl1440\margr1440\vieww11520\viewh8400\viewkind0
\pard\tx720\tx1440\tx2160\tx2880\tx3600\tx4320\tx5040\tx5760\tx6480\tx7200\tx7920\tx8640\pardirnatural\partightenfactor0

\f0\fs24 \cf0 import streamlit as st\
import cv2\
import numpy as np\
from PIL import Image\
from ultralytics import YOLO\
import os\
\
# Page Configuration\
st.set_page_config(\
    page_title="CaviAI \'97 Dental Radiograph Cavity Detector",\
    page_icon="\uc0\u55358 \u56759 ",\
    layout="wide"\
)\
\
# Custom Styling\
st.markdown("""\
    <style>\
    .main-title \{ font-size: 2.2rem; font-weight: 700; color: #1E3A8A; \}\
    .sub-title \{ font-size: 1rem; color: #4B5563; margin-bottom: 2rem; \}\
    .metric-card \{ background-color: #F3F4F6; padding: 1rem; border-radius: 8px; border-left: 5px solid #1E3A8A; \}\
    </style>\
""", unsafe_allow_html=True)\
\
st.markdown('<div class="main-title">\uc0\u55358 \u56759  CaviAI \'97 Dental Radiolucency & Caries Detector</div>', unsafe_allow_html=True)\
st.markdown('<div class="sub-title">AI-assisted bitewing radiograph analysis for early cavity detection.</div>', unsafe_allow_html=True)\
\
# Sidebar Configuration\
st.sidebar.header("Model Controls")\
confidence_threshold = st.sidebar.slider("Confidence Threshold", min_value=0.1, max_value=0.9, value=0.25, step=0.05)\
heatmap_alpha = st.sidebar.slider("Heatmap Transparency", min_value=0.1, max_value=0.8, value=0.4, step=0.05)\
\
MODEL_PATH = "caviAIv3.pth"\
\
@st.cache_resource\
def load_cavi_model(path):\
    if not os.path.exists(path):\
        return None\
    return YOLO(path)\
\
model = load_cavi_model(MODEL_PATH)\
\
if model is None:\
    st.error(f"Model file `\{MODEL_PATH\}` not found in the root directory! Please copy your downloaded `caviAIv3.pth` file into this folder.")\
    st.stop()\
\
# Helper Functions\
def preprocess_xray(pil_image):\
    """Converts image to grayscale and applies CLAHE contrast adjustment."""\
    img_array = np.array(pil_image.convert('RGB'))\
    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)\
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))\
    enhanced = clahe.apply(gray)\
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)\
\
def generate_heatmap(base_img_rgb, results, alpha=0.4):\
    """Generates continuous density heatmap based on YOLO box predictions."""\
    h, w, _ = base_img_rgb.shape\
    prob_map = np.zeros((h, w), dtype=np.float32)\
    \
    boxes = results[0].boxes\
    for box in boxes:\
        conf = float(box.conf[0].cpu().numpy())\
        xyxy = box.xyxy[0].cpu().numpy().astype(int)\
        x1, y1, x2, y2 = xyxy\
        prob_map[y1:y2, x1:x2] += conf\
\
    if prob_map.max() > 0:\
        prob_map = (prob_map / prob_map.max()) * 255.0\
    prob_map = prob_map.astype(np.uint8)\
\
    smoothed_map = cv2.GaussianBlur(prob_map, (101, 101), 0)\
    heatmap_colored = cv2.applyColorMap(smoothed_map, cv2.COLORMAP_JET)\
    heatmap_colored_rgb = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)\
\
    blended = cv2.addWeighted(base_img_rgb, 1 - alpha, heatmap_colored_rgb, alpha, 0)\
    return blended\
\
# Main Upload Interface\
uploaded_file = st.file_uploader("Upload Bitewing Radiograph (PNG, JPG, JPEG)", type=["png", "jpg", "jpeg"])\
\
if uploaded_file is not None:\
    raw_img = Image.open(uploaded_file)\
    processed_img = preprocess_xray(raw_img)\
    \
    # Run Inference\
    results = model.predict(source=processed_img, conf=confidence_threshold)\
    boxes = results[0].boxes\
    num_detections = len(boxes)\
    \
    st.divider()\
    \
    # Display Results Side-by-Side\
    col1, col2, col3 = st.columns(3)\
    \
    with col1:\
        st.subheader("1. Enhanced X-Ray")\
        st.image(processed_img, use_container_width=True, caption="CLAHE Preprocessed Input")\
        \
    with col2:\
        st.subheader("2. Detections")\
        annotated_frame = results[0].plot()\
        st.image(annotated_frame, use_container_width=True, caption=f"Identified Bounding Boxes (\{num_detections\})")\
        \
    with col3:\
        st.subheader("3. Caries Heatmap")\
        heatmap_img = generate_heatmap(processed_img, results, alpha=heatmap_alpha)\
        st.image(heatmap_img, use_container_width=True, caption="Density Attention Map")\
        \
    st.divider()\
    \
    # Diagnostic Summary Box\
    st.subheader("Diagnostic Summary")\
    if num_detections > 0:\
        st.warning(f"\uc0\u9888 \u65039  **\{num_detections\} potential lesion(s) detected.**")\
        \
        summary_data = []\
        for idx, box in enumerate(boxes):\
            conf = float(box.conf[0].cpu().numpy()) * 100\
            coords = box.xyxy[0].cpu().numpy().astype(int)\
            summary_data.append(\{\
                "Lesion #": idx + 1,\
                "Confidence Score": f"\{conf:.2f\}%",\
                "Bounding Box [x1, y1, x2, y2]": f"[\{coords[0]\}, \{coords[1]\}, \{coords[2]\}, \{coords[3]\}]"\
            \})\
        st.table(summary_data)\
    else:\
        st.success("\uc0\u9989  **No obvious cavity radiolucencies detected above the selected confidence threshold.**")}