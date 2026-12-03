import csv
import json
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
import numpy as np
from PIL import Image
from ultralytics import YOLO

# ---------------------------------------------------------
# ROADGUARD AI — redesigned Streamlit interface (v2)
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
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Sora:wght@500;600;700;800&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

:root {
  --navy:#050f1f; --navy2:#0a2342; --blue:#1e6fd9; --teal:#14c8b4; --mint:#7ff0e0; --violet:#7a5cff;
  --ink:#0d1f35; --body:#33485e; --muted:#53687e; --line:#d6e3ef;
}
html { scroll-behavior:smooth; }

/* ---------- keyframes ---------- */
@keyframes fadeUp { from {opacity:0; transform:translateY(18px);} to {opacity:1; transform:translateY(0);} }
@keyframes pulse { 0% {box-shadow:0 0 0 0 rgba(20,200,180,.65);} 70% {box-shadow:0 0 0 10px rgba(20,200,180,0);} 100% {box-shadow:0 0 0 0 rgba(20,200,180,0);} }
@keyframes scanmove { 0% {top:6%; opacity:0;} 10% {opacity:1;} 90% {opacity:1;} 100% {top:94%; opacity:0;} }
@keyframes shimmer { 0% {background-position:0% 50%;} 100% {background-position:200% 50%;} }
@keyframes floaty { 0%,100% {transform:translateY(0);} 50% {transform:translateY(-6px);} }

/* ---------- base ---------- */
.stApp {
  background:
    linear-gradient(rgba(13,31,53,.035) 1px, transparent 1px) 0 0/44px 44px,
    linear-gradient(90deg, rgba(13,31,53,.035) 1px, transparent 1px) 0 0/44px 44px,
    radial-gradient(1000px 520px at 6% -6%, rgba(20,200,180,.16), transparent 60%),
    radial-gradient(1000px 520px at 100% 0%, rgba(122,92,255,.12), transparent 60%),
    linear-gradient(180deg,#f5f9fd 0%,#e8f0f8 100%);
  color:var(--ink);
  font-family:'Inter',sans-serif;
  -webkit-font-smoothing:antialiased;
}
header[data-testid="stHeader"] { background:rgba(245,249,253,.85); backdrop-filter:blur(8px); }
.block-container { padding-top:1rem; padding-bottom:3rem; max-width:1250px; }
h1,h2,h3,h4 { font-family:'Sora',sans-serif !important; color:var(--ink); letter-spacing:-.015em; }
p,li,label,span,div { font-family:'Inter',sans-serif; }
.stApp [data-testid="stMarkdownContainer"] p { color:var(--body); }
#MainMenu, footer {visibility:hidden;}
div[data-testid="stToolbar"] {visibility:hidden; height:0;}

/* ---------- top navigation ---------- */
.navbar { background:linear-gradient(100deg,#050f1f 0%,#0a2342 60%,#0e4a6e 100%);
 border-radius:18px; padding:15px 24px;
 display:flex; align-items:center; justify-content:space-between; gap:18px;
 box-shadow:0 14px 34px rgba(5,15,31,.25); margin-bottom:22px;
 border:1px solid rgba(255,255,255,.08); position:relative; overflow:hidden; }
.navbar:after { content:""; position:absolute; left:0; right:0; bottom:0; height:2px;
 background:linear-gradient(90deg,transparent,#14c8b4,#1e6fd9,#7a5cff,transparent); background-size:200% 100%; animation:shimmer 6s linear infinite; }
.brand { color:#ffffff; font:800 19px Sora,sans-serif; letter-spacing:1.6px; }
.brand span { background:linear-gradient(90deg,#14c8b4,#5aa9ff,#a995ff,#14c8b4); background-size:200% 100%; animation:shimmer 5s linear infinite;
 -webkit-background-clip:text; background-clip:text; -webkit-text-fill-color:transparent; color:#14c8b4; }
.navlinks { display:flex; gap:24px; flex-wrap:wrap; }
.navlinks a { color:#e6f0f9 !important; text-decoration:none; font:600 12px 'JetBrains Mono',monospace;
 letter-spacing:.9px; padding:4px 0; border-bottom:2px solid transparent; transition:all .2s; }
.navlinks a:hover { color:#7ff0e0 !important; border-bottom-color:#14c8b4; }

/* ---------- hero ---------- */
.hero { background:
   radial-gradient(circle at 86% 14%, rgba(20,200,180,.34) 0, transparent 38%),
   radial-gradient(circle at 8% 100%, rgba(30,111,217,.40) 0, transparent 46%),
   radial-gradient(circle at 55% 120%, rgba(122,92,255,.28) 0, transparent 40%),
   linear-gradient(135deg,#050f1f 0%,#0a2342 55%,#0e4468 100%);
 color:#ffffff; border-radius:28px; padding:58px 52px 40px; position:relative; overflow:hidden;
 box-shadow:0 26px 60px rgba(5,15,31,.30); border:1px solid rgba(255,255,255,.09); animation:fadeUp .8s ease both; }
.hero:before { content:""; position:absolute; inset:0;
 background:
   linear-gradient(rgba(127,240,224,.07) 1px, transparent 1px) 0 0/38px 38px,
   linear-gradient(90deg, rgba(127,240,224,.07) 1px, transparent 1px) 0 0/38px 38px;
 -webkit-mask-image:radial-gradient(ellipse at 70% 40%, #000 0%, transparent 75%);
 mask-image:radial-gradient(ellipse at 70% 40%, #000 0%, transparent 75%); pointer-events:none; }
.hero:after { content:""; position:absolute; width:340px;height:340px;border:1px solid rgba(127,240,224,.30);
 border-radius:50%;right:-85px;top:-105px;box-shadow:0 0 0 35px rgba(20,200,180,.05),0 0 0 75px rgba(20,200,180,.035); pointer-events:none; }
.hero > * { position:relative; z-index:1; }
.eyebrow { color:#7ff0e0; text-transform:uppercase; letter-spacing:3px; font:600 11.5px 'JetBrains Mono',monospace; display:flex; align-items:center; gap:10px; }
.eyebrow:before { content:""; width:9px; height:9px; border-radius:50%; background:#14c8b4; animation:pulse 2s infinite; }
.stApp .hero h1 { color:#ffffff !important; font-family:'Sora',sans-serif !important; font-weight:800 !important;
 font-size:clamp(34px,5vw,56px) !important; line-height:1.1; margin:16px 0 18px; letter-spacing:-.025em; }
.stApp .hero p { color:#dce9f5 !important; font-size:16.5px; line-height:1.8; max-width:620px; }
.hero a { box-shadow:0 10px 26px rgba(20,200,180,.38); transition:transform .2s, box-shadow .2s;
 background:linear-gradient(90deg,#14c8b4,#52dccb) !important; color:#04213a !important; }
.hero a:hover { transform:translateY(-2px); box-shadow:0 14px 32px rgba(20,200,180,.55); }
.hero-chip { display:inline-block; border:1px solid rgba(255,255,255,.28); color:#f2f9fd;
 padding:8px 14px; border-radius:30px; margin:10px 6px 0 0; font:600 12px Inter,sans-serif;
 background:rgba(255,255,255,.09); backdrop-filter:blur(4px); }
.hero-road { height:230px; min-width:230px; display:flex; justify-content:center; align-items:center; animation:floaty 5s ease-in-out infinite; }
.road { width:170px;height:215px;background:linear-gradient(180deg,#2e4a68,#192e46);transform:perspective(240px) rotateX(12deg);
 clip-path:polygon(30% 0,70% 0,100% 100%,0 100%); position:relative; border-left:3px solid #b9c9d9;border-right:3px solid #b9c9d9;
 filter:drop-shadow(0 18px 24px rgba(0,0,0,.35)); }
.road:before { content:"";position:absolute;left:49%;top:0;height:100%;width:4px;
 background:repeating-linear-gradient(to bottom,#f6d86f 0 18px,transparent 18px 34px); }
.scan { position:absolute; width:170px;height:4px;background:linear-gradient(90deg,transparent,#14c8b4,transparent);box-shadow:0 0 22px #14c8b4;top:48%; animation:scanmove 3s ease-in-out infinite; }

/* hero technical spec strip */
.spec-strip { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:12px; margin-top:34px; }
.spec { background:rgba(255,255,255,.07); border:1px solid rgba(255,255,255,.16); border-radius:14px; padding:13px 16px; backdrop-filter:blur(6px); }
.spec b { display:block; font:700 22px 'JetBrains Mono',monospace; color:#7ff0e0; letter-spacing:-.5px; }
.spec span { display:block; font:500 11px 'JetBrains Mono',monospace; color:#d3e3f1; letter-spacing:1px; text-transform:uppercase; margin-top:3px; }

/* ---------- section headings ---------- */
.section-kicker { color:#087f73; font:700 11.5px 'JetBrains Mono',monospace; letter-spacing:2.6px; text-transform:uppercase; margin-bottom:8px; display:flex; align-items:center; gap:10px; }
.section-kicker:before { content:""; width:28px; height:3px; border-radius:3px; background:linear-gradient(90deg,#14c8b4,#1e6fd9); }
.section-title { font:800 32px Sora,sans-serif; color:#0d1f35; margin:0 0 8px; letter-spacing:-.025em; }
.section-sub { color:#46596e; font-size:15px; margin:0 0 24px; line-height:1.7; max-width:760px; }

/* ---------- cards & panels ---------- */
.feature { border:1.5px solid transparent; border-radius:20px; padding:26px; height:100%;
 background:linear-gradient(180deg,#ffffff,#f4f9fd) padding-box, linear-gradient(135deg,#14c8b4,#1e6fd9,#7a5cff) border-box;
 box-shadow:0 10px 28px rgba(13,31,53,.08); transition:transform .25s, box-shadow .25s; animation:fadeUp .8s ease both; }
.feature:hover { transform:translateY(-6px); box-shadow:0 22px 44px rgba(13,31,53,.15); }
.feature-icon { width:54px; height:54px; display:flex; align-items:center; justify-content:center; font-size:26px; margin-bottom:14px;
 border-radius:15px; background:linear-gradient(135deg,#dcfaf5,#dde9ff); border:1px solid #c3e6f0; }
.feature h3 { font-size:17.5px; margin:0 0 8px; color:#0d1f35; }
.feature p { color:#3c5268 !important; font-size:13.5px; line-height:1.72; margin:0; }
.panel { background:linear-gradient(180deg,#ffffff 0%,#f6fafd 100%); border:1px solid var(--line); border-radius:20px; padding:24px;
 box-shadow:0 10px 28px rgba(13,31,53,.07); position:relative; overflow:hidden; animation:fadeUp .8s ease both; }
.panel:before { content:""; position:absolute; left:0; top:0; bottom:0; width:4px; background:linear-gradient(180deg,#14c8b4,#1e6fd9); }
.panel h3 { color:#0d1f35; }
.panel-dark { background:
   radial-gradient(circle at 100% 0%, rgba(20,200,180,.26) 0, transparent 45%),
   radial-gradient(circle at 0% 100%, rgba(122,92,255,.22) 0, transparent 45%),
   linear-gradient(135deg,#050f1f 0%,#0a2342 55%,#0e4468 100%);
 color:#ffffff; border-radius:26px; padding:34px; box-shadow:0 22px 48px rgba(5,15,31,.24); border:1px solid rgba(255,255,255,.08); }
.stApp .panel-dark h2, .stApp .panel-dark h3 { color:#ffffff !important; }
.metric-card { background:rgba(255,255,255,.10); border:1px solid rgba(255,255,255,.22);
 border-radius:16px; padding:18px 20px; min-width:170px; backdrop-filter:blur(6px); }
.metric-number { background:linear-gradient(90deg,#7ff0e0,#9cc9ff); -webkit-background-clip:text; background-clip:text;
 -webkit-text-fill-color:transparent; color:#7ff0e0; font:800 30px 'JetBrains Mono',monospace; }
.metric-label { color:#eaf3fb; font:600 13.5px Inter,sans-serif; margin-top:4px; }
.metric-tech { color:#b8d0e6; font:400 11px 'JetBrains Mono',monospace; margin-top:6px; letter-spacing:.2px; line-height:1.5; }
.result-pill { display:inline-block; border-radius:30px; background:linear-gradient(90deg,#d6faf3,#dbe9ff); color:#06665b;
 padding:7px 14px; font:700 11.5px 'JetBrains Mono',monospace; letter-spacing:.8px; border:1px solid #b3eadf; }
.stApp [data-testid="stMarkdownContainer"] p.note, .note { color:#46596e !important; font-size:12.5px; line-height:1.7; }
hr { border:0; height:1px; background:linear-gradient(90deg,transparent,#b9cde0,transparent); margin:42px 0; }

/* ---------- Streamlit widgets ---------- */
.stButton>button { border-radius:13px; border:0; background:linear-gradient(90deg,#0aa997,#1e7fd0,#5b6cf0); background-size:150% 100%; color:#ffffff;
 font:700 15px Inter,sans-serif; padding:.75rem 1.3rem; box-shadow:0 10px 24px rgba(10,169,151,.30); transition:all .25s; }
.stButton>button:hover { background-position:100% 0; color:#ffffff; border:0; transform:translateY(-2px); box-shadow:0 14px 30px rgba(30,127,208,.4); }
.stButton>button:disabled { background:#cbd9e5; color:#62768a; box-shadow:none; transform:none; }
.stButton>button p { color:inherit !important; }
.stFileUploader { background:#f6fbfe; border:1.5px dashed #7ea6c6; border-radius:16px; padding:10px; }
.stFileUploader label, .stFileUploader small, .stFileUploader span { color:#33485e; }
.stFileUploader button { color:#0d1f35; }
div[data-testid="stMetric"] { background:linear-gradient(180deg,#ffffff,#f3f9fd); border:1px solid var(--line); padding:17px 20px; border-radius:18px;
 box-shadow:0 8px 22px rgba(13,31,53,.06); border-left:5px solid #14c8b4; }
div[data-testid="stMetricLabel"] p { color:#46596e !important; font:600 12.5px 'JetBrains Mono',monospace; letter-spacing:.4px; text-transform:uppercase; }
div[data-testid="stMetricValue"] { color:#0d1f35 !important; font-family:'JetBrains Mono',monospace !important; font-weight:700; }
.rg-bar { height:10px; background:#d3e2ee; border-radius:10px; overflow:hidden; margin:0 0 8px; box-shadow:inset 0 1px 2px rgba(13,31,53,.14); }
.rg-fill { height:100%; border-radius:10px; background:linear-gradient(90deg,#14c8b4,#1e6fd9,#7a5cff); }
div[data-testid="stImage"] img { border-radius:16px; box-shadow:0 10px 26px rgba(13,31,53,.14); }
div[data-testid="stCaptionContainer"], .stCaption { color:#46596e !important; font-size:12.5px; }
div[data-testid="stAlert"] { background:linear-gradient(90deg,#e6f3fd,#f1f8fe) !important; border:1px solid #b9d6ee; border-left:5px solid #1e6fd9; border-radius:14px; }
div[data-testid="stAlert"] * { color:#12395c !important; }
div[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) { background:linear-gradient(90deg,#fff4d9,#fffaf0) !important; border-color:#f0d58a; border-left-color:#e0a100; }
div[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) * { color:#5a3d00 !important; }
div[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) { background:linear-gradient(90deg,#fde8e8,#fff3f3) !important; border-color:#f0b8b4; border-left-color:#c62828; }
div[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) * { color:#5c1410 !important; }
div[data-testid="stImageCaption"], figcaption { color:#46596e !important; font-size:12.5px !important; }
.stFileUploader div, .stFileUploader section { background-color:transparent !important; }
.stFileUploader, .stFileUploader * { color:#0d1f35; }
.stFileUploader small, .stFileUploader span { color:#33485e !important; }
.stFileUploader button { background:#ffffff !important; border:1px solid #9bb8d0 !important; color:#0d1f35 !important; border-radius:10px; }
.stFileUploader button * { color:#0d1f35 !important; }
.stFileUploader svg { fill:#33485e; }
iframe { border-radius:20px; box-shadow:0 14px 34px rgba(13,31,53,.14); }
.footer { text-align:center; color:#46596e; font:500 12px 'JetBrains Mono',monospace; letter-spacing:.6px; padding:28px 0 6px; line-height:1.9; }
a { scroll-margin-top:20px; }
@media(max-width:900px) { .spec-strip {grid-template-columns:repeat(2,minmax(0,1fr));} }
@media(max-width:700px) {
 .hero {padding:32px 24px;} .navbar {align-items:flex-start;flex-direction:column;}
 .navlinks {gap:12px;} .hero-road {display:none;}
}
@media (prefers-reduced-motion: reduce) { * { animation:none !important; transition:none !important; } }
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
 <div class="spec-strip">
  <div class="spec"><b>02</b><span>YOLO models</span></div>
  <div class="spec"><b>640px</b><span>Detector input size</span></div>
  <div class="spec"><b>0.25</b><span>Confidence threshold</span></div>
  <div class="spec"><b>03</b><span>Road classes</span></div>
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
            st.markdown(f"<div class='rg-bar'><div class='rg-fill' style='width:{score*100:.1f}%'></div></div>", unsafe_allow_html=True)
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
        st.markdown('<div style="padding:38px 8px;text-align:center;color:#5a6e83"><div style="font-size:38px">📊</div><b>Awaiting image analysis</b><p class="note">Your prediction and confidence scores will appear here.</p></div>', unsafe_allow_html=True)

st.caption("Important: the classifier labels the overall image; it does not identify the exact pothole location. The detector attempts to draw bounding boxes for potholes. Model predictions may be incorrect.")

# Map
def get_image_count():
    if not CSV_PATH.exists():
        return 0
    with open(CSV_PATH, encoding="utf-8-sig", newline="") as f:
        return max(sum(1 for _ in csv.reader(f)) - 1, 0)

def build_map_html():
    """Build an interactive Leaflet map straight from results_with_gps.csv.
    Returns (html, note) or (None, reason)."""
    if not CSV_PATH.exists():
        return None, "results_with_gps.csv not found"
    with open(CSV_PATH, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None, "CSV is empty"
    cols = [c for c in rows[0].keys() if c is not None]
    low = {c: str(c).strip().lower() for c in cols}
    lat_col = next((c for c in cols if low[c] in ("lat", "latitude")), None) or next((c for c in cols if "lat" in low[c]), None)
    lon_col = (next((c for c in cols if low[c] in ("lon", "lng", "long", "longitude")), None)
               or next((c for c in cols if "lon" in low[c] or "lng" in low[c]), None))
    if not lat_col or not lon_col:
        return None, "no latitude/longitude columns found in CSV"
    label_col = None
    for key in ("pred", "class", "label", "condition", "category", "type"):
        label_col = next((c for c in cols if key in low[c] and c not in (lat_col, lon_col)), None)
        if label_col:
            break
    points = []
    for r in rows:
        try:
            lat = float(str(r.get(lat_col, "")).strip())
            lon = float(str(r.get(lon_col, "")).strip())
        except ValueError:
            continue
        if not (-90 <= lat <= 90 and -180 <= lon <= 180) or (lat == 0 and lon == 0):
            continue
        label = (str(r.get(label_col, "")).strip() if label_col else "") or "Observation"
        info = {str(k): str(v)[:120] for k, v in r.items()
                if k is not None and k not in (lat_col, lon_col) and v not in (None, "")}
        info = dict(list(info.items())[:8])
        points.append({"lat": lat, "lon": lon, "label": label, "info": info})
    if not points:
        return None, "no valid GPS rows in CSV"
    payload = json.dumps(points).replace("</", "<\\/")
    template = """<!DOCTYPE html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
html,body,#map{height:100%;margin:0;font-family:Inter,Arial,sans-serif;}
.leaflet-control-layers{border-radius:12px !important;padding:6px 10px;font-size:13px;color:#0d1f35;box-shadow:0 6px 18px rgba(13,31,53,.2) !important;}
.title-box{background:linear-gradient(135deg,#050f1f,#0e4468);color:#fff;padding:9px 14px;border-radius:12px;font:600 12.5px Inter,Arial,sans-serif;box-shadow:0 6px 18px rgba(13,31,53,.3);}
.title-box b{color:#7ff0e0;font-size:16px;}
.leaflet-popup-content{font-size:13px;color:#0d1f35;}
</style></head><body><div id="map"></div>
<script>
var data = __DATA__;
var map = L.map('map', {preferCanvas:true});
var osm = L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',{maxZoom:19,attribution:'&copy; OpenStreetMap contributors'}).addTo(map);
var sat = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',{maxZoom:19,attribution:'Tiles &copy; Esri'});
function esc(s){return String(s).replace(/[&<>"']/g,function(c){return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c];});}
function pretty(s){return s.replace(/_/g,' ').replace(/\\b\\w/g,function(c){return c.toUpperCase();});}
var palette=['#8b5cf6','#06b6d4','#ec4899','#84cc16','#f97316'];
function colorFor(l){var t=l.toLowerCase();
  if(t.indexOf('water')>-1)return '#2f7bff'; if(t.indexOf('dry')>-1)return '#f59e0b';
  if(t.indexOf('clean')>-1)return '#16a34a'; if(t.indexOf('pothole')>-1)return '#e11d48';
  var h=0;for(var i=0;i<t.length;i++){h=(h*31+t.charCodeAt(i))%palette.length;}return palette[h];}
var groups={},counts={},bounds=[];
data.forEach(function(p){
  var c=colorFor(p.label);
  var g=groups[p.label]||(groups[p.label]=L.layerGroup().addTo(map));
  counts[p.label]=(counts[p.label]||0)+1;
  var rows=Object.keys(p.info).map(function(k){return '<tr><td style="color:#5a6e83;padding:2px 10px 2px 0">'+esc(k)+'</td><td><b>'+esc(p.info[k])+'</b></td></tr>';}).join('');
  var html='<div style="font-weight:800;color:'+c+';font-size:14px">'+esc(pretty(p.label))+'</div><div style="margin:3px 0 6px;color:#46596e">'+p.lat.toFixed(6)+', '+p.lon.toFixed(6)+'</div><table>'+rows+'</table>';
  L.circleMarker([p.lat,p.lon],{radius:9,color:'#ffffff',weight:3,fillColor:c,fillOpacity:0.95}).bindPopup(html,{maxWidth:320}).bindTooltip(pretty(p.label)).addTo(g);
  bounds.push([p.lat,p.lon]);
});
if(bounds.length===1){map.setView(bounds[0],16);}else{map.fitBounds(bounds,{padding:[45,45],maxZoom:16});}
var overlays={};
Object.keys(groups).forEach(function(k){overlays['<span style="color:'+colorFor(k)+';font-size:16px">&#9679;</span> '+esc(pretty(k))+' ('+counts[k]+')']=groups[k];});
L.control.layers({'Street map':osm,'Satellite':sat},overlays,{collapsed:false}).addTo(map);
L.control.scale().addTo(map);
var title=L.control({position:'topleft'});
title.onAdd=function(){var d=L.DomUtil.create('div','title-box');d.innerHTML='<b>'+data.length+'</b> GPS observations';return d;};
title.addTo(map);
</script></body></html>"""
    note = f"Map built from CSV columns — latitude: {lat_col}, longitude: {lon_col}, label: {label_col or 'none found'} · {len(points)} points plotted"
    return template.replace("__DATA__", payload), note


st.markdown('<hr><div id="map" class="section-kicker">GEOSPATIAL VISUALISATION</div><div class="section-title">Road safety map</div><div class="section-sub">Explore road-image observations associated with GPS metadata in the project dataset.</div>', unsafe_allow_html=True)
m1, m2 = st.columns([1, 2])
with m1:
    st.markdown('<div class="panel"><div style="font-size:26px">📍</div><h3>GPS-tagged dataset</h3><p class="note">The map visualises coordinates associated with the collected road images.</p></div>', unsafe_allow_html=True)
with m2:
    st.metric("Images with GPS metadata", get_image_count())
map_html, map_note = build_map_html()
if map_html:
    components.html(map_html, height=620, scrolling=False)
    st.caption(map_note)
elif MAP_PATH.exists():
    st.caption(f"Showing the saved map file instead ({map_note}).")
    components.html(MAP_PATH.read_text(encoding="utf-8"), height=620, scrolling=True)
else:
    st.warning("No map could be built: " + map_note)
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
 <div class="section-kicker" style="color:#7ff0e0">HOW THE SYSTEM WORKS</div>
 <h2 style="margin:4px 0 20px">From road image to mapped insight</h2>
 <div style="display:flex;gap:10px;flex-wrap:wrap;align-items:stretch">
  <div class="metric-card"><div class="metric-number">01</div><div class="metric-label">Upload road image</div><div class="metric-tech">JPG / PNG → RGB</div></div>
  <div style="color:#7ff0e0;font-size:22px;align-self:center">→</div>
  <div class="metric-card"><div class="metric-number">02</div><div class="metric-label">AI image analysis</div><div class="metric-tech">YOLO classifier + YOLO detector</div></div>
  <div style="color:#7ff0e0;font-size:22px;align-self:center">→</div>
  <div class="metric-card"><div class="metric-number">03</div><div class="metric-label">Condition prediction</div><div class="metric-tech">class scores · boxes @ conf ≥ 0.25</div></div>
  <div style="color:#7ff0e0;font-size:22px;align-self:center">→</div>
  <div class="metric-card"><div class="metric-number">04</div><div class="metric-label">GPS map visualisation</div><div class="metric-tech">CSV metadata → HTML map</div></div>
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
