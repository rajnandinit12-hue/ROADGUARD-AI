import csv
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
import numpy as np
from PIL import Image
from ultralytics import YOLO

# ---------------------------------------------------------
# ROADGUARD AI — redesigned Streamlit interface
# Keep this file in the same GitHub folder as the two .pt
# model files, roadguard_map.html and results_with_gps.csv.
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
CLASSIFIER_PATH = BASE_DIR / "best_classifier.pt"
DETECTOR_PATH = BASE_DIR / "best_detector.pt"
MAP_PATH = BASE_DIR / "roadguard_map.html"
CSV_PATH = BASE_DIR / "results_with_gps.csv"

st.set_page_config(
    page_title="ROADGUARD AI | Smart Road Monitoring",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ----------------------------- DESIGN -----------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
  --navy:#071b35; --navy2:#0b2b4d; --teal:#19c6b2;
  --ink:#10243d; --muted:#61748b; --paper:#f3f7fb;
}
html { scroll-behavior:smooth; }
.stApp { background:var(--paper); color:var(--ink); font-family:'DM Sans',sans-serif; }
header[data-testid="stHeader"] { background:rgba(243,247,251,.92); }
.block-container { padding-top:1rem; padding-bottom:3rem; max-width:1250px; }
h1,h2,h3,h4 { font-family:'Manrope',sans-serif !important; color:var(--ink); }
p,li, label { font-family:'DM Sans',sans-serif; }
#MainMenu, footer {visibility:hidden;}
div[data-testid="stToolbar"] {visibility:hidden; height:0;}
/* top navigation */
.navbar { background:#071b35; border-radius:16px; padding:14px 22px;
 display:flex; align-items:center; justify-content:space-between; gap:18px;
 box-shadow:0 10px 30px rgba(7,27,53,.15); margin-bottom:22px; }
.brand { color:white; font:800 19px Manrope,sans-serif; letter-spacing:1.2px; }
.brand span { color:#19c6b2; }
.navlinks { display:flex; gap:23px; flex-wrap:wrap; }
.navlinks a { color:#d8e5f2; text-decoration:none; font-size:13px; font-weight:700; }
.navlinks a:hover { color:#19c6b2; }
/* hero */
.hero { background:radial-gradient(circle at 82% 20%,#174e70 0,#0b2b4d 32%,#071b35 75%);
 color:white; border-radius:24px; padding:52px 48px; position:relative; overflow:hidden;
 box-shadow:0 18px 42px rgba(7,27,53,.18); }
.hero:after { content:""; position:absolute; width:330px;height:330px;border:1px solid rgba(25,198,178,.25);
 border-radius:50%;right:-85px;top:-105px;box-shadow:0 0 0 35px rgba(25,198,178,.04),0 0 0 75px rgba(25,198,178,.03); }
.eyebrow { color:#6ce7d7; text-transform:uppercase; letter-spacing:2.5px; font-size:11px; font-weight:800; }
.hero h1 { color:white !important; font-size:clamp(34px,5vw,54px) !important; line-height:1.1; margin:12px 0 16px; }
.hero p { color:#d1dfed; font-size:16px; line-height:1.75; max-width:620px; }
.hero-chip { display:inline-block; border:1px solid rgba(255,255,255,.2); color:#eaf5fb;
 padding:8px 12px; border-radius:30px; margin:7px 6px 0 0; font-size:12px; background:rgba(255,255,255,.06); }
.hero-road { height:220px; min-width:210px; display:flex; justify-content:center; align-items:center; }
.road { width:170px;height:210px;background:#243b53;transform:perspective(240px) rotateX(12deg);
 clip-path:polygon(30% 0,70% 0,100% 100%,0 100%); position:relative; border-left:3px solid #a9bac9;border-right:3px solid #a9bac9; }
.road:before { content:"";position:absolute;left:49%;top:0;height:100%;width:4px;
 background:repeating-linear-gradient(to bottom,#f4d36c 0 18px,transparent 18px 34px); }
.scan { position:absolute; width:170px;height:4px;background:#19c6b2;box-shadow:0 0 18px #19c6b2;top:48%; }
.section-kicker { color:#0a9f91; font-size:11px; font-weight:800; letter-spacing:2px; text-transform:uppercase; margin-bottom:5px; }
.section-title { font:800 30px Manrope,sans-serif; color:#10243d; margin:0 0 7px; }
.section-sub { color:#61748b; margin:0 0 20px; line-height:1.6; }
.feature { background:white; border:1px solid #e2eaf1; border-radius:17px; padding:22px; height:100%;
 box-shadow:0 7px 22px rgba(16,36,61,.045); }
.feature-icon { font-size:25px; margin-bottom:10px; }
.feature h3 { font-size:17px; margin:0 0 7px; }
.feature p { color:#64768b; font-size:13px; line-height:1.65; margin:0; }
.panel { background:white; border:1px solid #e2eaf1; border-radius:18px; padding:23px;
 box-shadow:0 7px 22px rgba(16,36,61,.045); }
.panel-dark { background:linear-gradient(135deg,#071b35,#103b5c); color:white; border-radius:22px; padding:28px; }
.panel-dark h2,.panel-dark h3 { color:white !important; }
.metric-card { background:rgba(255,255,255,.08); border:1px solid rgba(255,255,255,.13);
 border-radius:15px; padding:18px; }
.metric-number { color:#65e1d2; font:800 30px Manrope,sans-serif; }
.metric-label { color:#d1dfed; font-size:12px; margin-top:4px; }
.result-pill { display:inline-block; border-radius:30px; background:#e5faf6; color:#087f73;
 padding:7px 12px; font-weight:800; font-size:12px; }
.note { color:#61748b; font-size:12px; line-height:1.6; }
hr { border-color:#dfe8f0; margin:34px 0; }
.stButton>button { border-radius:10px; border:0; background:#0aa997; color:white;
 font-weight:800; padding:.62rem 1.2rem; }
.stButton>button:hover { background:#078779; color:white; border:0; }
.stFileUploader { background:#f8fbfd; border:1px dashed #a9bdce; border-radius:13px; padding:10px; }
div[data-testid="stMetric"] { background:white; border:1px solid #e2eaf1; padding:15px; border-radius:14px; }
.footer { text-align:center; color:#8393a5; font-size:12px; padding:24px 0 5px; }
a { scroll-margin-top:20px; }
@media(max-width:700px) {
 .hero {padding:32px 24px;} .navbar {align-items:flex-start;flex-direction:column;}
 .navlinks {gap:12px;} .hero-road {display:none;}
}
</style>
""", unsafe_allow_html=True)

# Navigation
st.markdown("""
<div class="navbar">
  <div class="brand">ROADGUARD <span>AI</span></div>
  <div class="navlinks">
    <a href="#home">HOME</a><a href="#detection">AI DETECTION</a>
    <a href="#map">ROAD SAFETY MAP</a><a href="#results">RESULTS</a><a href="#about">ABOUT</a>
  </div>
</div>
""", unsafe_allow_html=True)

# Hero
st.markdown("""
<div class="hero" id="home">
 <div class="eyebrow">SMART ROAD MONITORING SYSTEM</div>
 <div style="display:flex;align-items:center;gap:24px;justify-content:space-between">
  <div style="flex:1">
   <h1>Making Roads Safer<br>with Artificial Intelligence.</h1>
   <p>ROADGUARD AI combines computer vision and GPS-tagged road imagery to help identify road conditions, detect potholes and visualise mapped observations.</p>
   <a href="#detection" style="display:inline-block;background:#19c6b2;color:#06243b;padding:12px 20px;border-radius:9px;text-decoration:none;font-weight:800;margin-top:10px">Analyse a Road Image →</a><br>
   <span class="hero-chip">✓ AI Image Classification</span><span class="hero-chip">✓ Pothole Detection</span><span class="hero-chip">✓ GPS Dataset Map</span>
  </div>
  <div class="hero-road"><div class="road"><div class="scan"></div></div></div>
 </div>
</div>
""", unsafe_allow_html=True)

st.markdown('<div style="height:24px"></div><div class="section-kicker">WHAT IT CAN DO</div><div class="section-title">Smarter road-condition insights</div><div class="section-sub">Three capabilities working together to support safer roads.</div>', unsafe_allow_html=True)
f1, f2, f3 = st.columns(3)
with f1:
    st.markdown('<div class="feature"><div class="feature-icon">🕳️</div><h3>Dry Pothole Detection</h3><p>Identify visible dry potholes in uploaded road images using the object-detection model.</p></div>', unsafe_allow_html=True)
with f2:
    st.markdown('<div class="feature"><div class="feature-icon">💧</div><h3>Water-Filled Potholes</h3><p>Recognise water-filled pothole conditions through image classification and detection.</p></div>', unsafe_allow_html=True)
with f3:
    st.markdown('<div class="feature"><div class="feature-icon">🛣️</div><h3>Clean Road Classification</h3><p>Classify an uploaded road image into one of the three learned road-condition categories.</p></div>', unsafe_allow_html=True)

# Models load
@st.cache_resource
def load_models():
    return YOLO(str(CLASSIFIER_PATH)), YOLO(str(DETECTOR_PATH))

models_ready = CLASSIFIER_PATH.exists() and DETECTOR_PATH.exists()
classifier = detector = None
if models_ready:
    try:
        with st.spinner("Preparing ROADGUARD AI models..."):
            classifier, detector = load_models()
    except Exception as e:
        st.error(f"The model files were found, but the models could not load: {e}")
else:
    st.error("One or both model files are missing. Check that best_classifier.pt and best_detector.pt are in the GitHub repository root.")

# Detection
st.markdown('<hr><div id="detection" class="section-kicker">AI-POWERED ANALYSIS</div><div class="section-title">Analyse a road image</div><div class="section-sub">Upload a road photograph to classify its condition and inspect pothole detections.</div>', unsafe_allow_html=True)
left, right = st.columns([1, 1.15], gap="large")
with left:
    st.markdown('<div class="panel"><h3 style="margin-top:0">📤 Upload road photo</h3><p class="note">Supported formats: JPG, JPEG and PNG</p></div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader("Choose a road image", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
    if uploaded_file:
        image_in = Image.open(uploaded_file).convert("RGB")
        st.image(image_in, caption="Uploaded road image", use_container_width=True)
    else:
        image_in = None
        st.markdown('<div class="panel" style="text-align:center;padding:42px 18px"><div style="font-size:42px">📷</div><b>Your road image will appear here</b><p class="note">Upload an image to begin the analysis.</p></div>', unsafe_allow_html=True)
    analyse = st.button("Analyse Road  →", type="primary", use_container_width=True, disabled=(image_in is None or classifier is None or detector is None))

with right:
    st.markdown('<div class="panel"><h3 style="margin-top:0">🧠 AI analysis results</h3><p class="note">The classification and detection models report their results independently.</p></div>', unsafe_allow_html=True)
    if analyse and image_in is not None and classifier is not None and detector is not None:
        with st.spinner("Analysing image with both AI models..."):
            cls_result = classifier.predict(source=image_in, verbose=False)[0]
            probs = cls_result.probs.data.cpu().numpy()
            scores = {str(classifier.names[i]): float(v) for i, v in enumerate(probs)}
            predicted = max(scores, key=scores.get)
            det_result = detector.predict(source=image_in, conf=0.25, imgsz=640, verbose=False)[0]
            annotated = det_result.plot()[:, :, ::-1].copy()
        st.markdown(f'<div class="result-pill">CLASSIFICATION COMPLETE</div><h2 style="margin:13px 0 3px">{predicted.replace("_"," ").title()}</h2><p class="note">Top classification confidence: <b>{scores[predicted]*100:.1f}%</b></p>', unsafe_allow_html=True)
        st.markdown("**Classification confidence by category**")
        class_order = ["clean_road", "dry_pothole", "water_filled_pothole"]
        for label in class_order:
            score = scores.get(label, 0.0)
            st.markdown(f"<div style='display:flex;justify-content:space-between;font-size:12px;margin:9px 0 4px'><b>{label.replace('_',' ').title()}</b><span>{score*100:.1f}%</span></div>", unsafe_allow_html=True)
            st.progress(score)
        boxes = det_result.boxes
        count = len(boxes) if boxes is not None else 0
        st.markdown(f"**Potholes detected:** {count}")
        if count:
            for box in boxes:
                cid = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                st.write(f"• {detector.names[cid].replace('_',' ').title()} — {conf*100:.1f}% confidence")
        else:
            st.info("No potholes were detected above the 0.25 confidence threshold. This does not guarantee that the road is pothole-free.")
        st.image(annotated, caption="Object-detection output (bounding boxes)", use_container_width=True)
    else:
        st.markdown('<div style="padding:38px 8px;text-align:center;color:#708196"><div style="font-size:38px">📊</div><b>Awaiting image analysis</b><p class="note">Your prediction and confidence scores will appear here.</p></div>', unsafe_allow_html=True)

st.caption("Important: the classifier labels the overall image; it does not identify the exact pothole location. The detector attempts to draw bounding boxes for potholes. Model predictions may be incorrect.")

# Map
def get_image_count():
    if not CSV_PATH.exists():
        return 0
    with open(CSV_PATH, encoding="utf-8-sig", newline="") as f:
        return max(sum(1 for _ in csv.reader(f)) - 1, 0)

st.markdown('<hr><div id="map" class="section-kicker">GEOSPATIAL VISUALISATION</div><div class="section-title">Road safety map</div><div class="section-sub">Explore road-image observations associated with GPS metadata in the project dataset.</div>', unsafe_allow_html=True)
m1, m2 = st.columns([1, 2])
with m1:
    st.markdown('<div class="panel"><div style="font-size:26px">📍</div><h3>GPS-tagged dataset</h3><p class="note">The map visualises coordinates associated with the collected road images.</p></div>', unsafe_allow_html=True)
with m2:
    st.metric("Images with GPS metadata", get_image_count())
if MAP_PATH.exists():
    map_html = MAP_PATH.read_text(encoding="utf-8")
    components.html(map_html, height=620, scrolling=True)
else:
    st.warning("The map file roadguard_map.html is missing from the repository.")
st.info("Map limitation: coordinates come from image metadata in the dataset. They are not live GPS tracking and have not been independently field-verified.")

# Results
st.markdown('<hr><div id="results" class="section-kicker">PROJECT OVERVIEW</div><div class="section-title">Dataset at a glance</div><div class="section-sub">A summary of the data currently included with this ROADGUARD AI demonstration.</div>', unsafe_allow_html=True)
count = get_image_count()
r1, r2, r3 = st.columns(3)
r1.metric("Road images in GPS CSV", count)
r2.metric("Road categories", "3")
r3.metric("AI models", "2")
st.markdown("""
<div class="panel-dark">
 <div class="section-kicker" style="color:#65e1d2">HOW THE SYSTEM WORKS</div>
 <h2 style="margin:4px 0 18px">From road image to mapped insight</h2>
 <div style="display:flex;gap:10px;flex-wrap:wrap;align-items:center">
  <div class="metric-card"><div class="metric-number">01</div><div class="metric-label">Upload road image</div></div>
  <div style="color:#65e1d2;font-size:22px">→</div>
  <div class="metric-card"><div class="metric-number">02</div><div class="metric-label">AI image analysis</div></div>
  <div style="color:#65e1d2;font-size:22px">→</div>
  <div class="metric-card"><div class="metric-number">03</div><div class="metric-label">Condition prediction</div></div>
  <div style="color:#65e1d2;font-size:22px">→</div>
  <div class="metric-card"><div class="metric-number">04</div><div class="metric-label">GPS map visualisation</div></div>
 </div>
</div>
""", unsafe_allow_html=True)

# About
st.markdown('<hr><div id="about" class="section-kicker">ABOUT THE PROJECT</div><div class="section-title">Technology for safer roads</div>', unsafe_allow_html=True)
a1, a2 = st.columns(2, gap="large")
with a1:
    st.markdown("""
    <div class="panel">
    <h3>About ROADGUARD AI</h3>
    <p class="note" style="font-size:14px">ROADGUARD AI is a smart road-monitoring prototype that applies computer vision to road images. It combines image classification, pothole object detection and GPS metadata visualisation to support road-condition awareness.</p>
    <h3>Project workflow</h3>
    <p class="note" style="font-size:14px">Road image → preprocessing → AI classification and detection → GPS metadata association → interactive map.</p>
    </div>
    """, unsafe_allow_html=True)
with a2:
    st.markdown("""
    <div class="panel">
    <h3>Technologies used</h3>
    <p class="note" style="font-size:14px">Python · YOLO / Ultralytics · Streamlit · Google Colab · Pillow · NumPy · Folium / HTML map · GPS metadata CSV</p>
    <h3>Current limitations</h3>
    <p class="note" style="font-size:14px">Predictions depend on image quality and training data. Classification describes the whole image. GPS points are dataset metadata, not live vehicle tracking. The prototype is an awareness and demonstration tool, not a replacement for professional road inspection.</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown('<div class="footer">ROADGUARD AI &nbsp;·&nbsp; SMART ROAD MONITORING SYSTEM<br>Building safer roads through computer vision.</div>', unsafe_allow_html=True)
