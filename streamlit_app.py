
import csv
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
import numpy as np
from PIL import Image
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent

CLASSIFIER_PATH = BASE_DIR / "best_classifier.pt"
DETECTOR_PATH = BASE_DIR / "best_detector.pt"
MAP_PATH = BASE_DIR / "roadguard_map.html"
CSV_PATH = BASE_DIR / "results_with_gps.csv"

st.set_page_config(
    page_title="ROADGUARD AI",
    page_icon="🛣️",
    layout="wide"
)

st.title("🛣️ ROADGUARD AI")
st.subheader("AI-Powered Road Safety Monitoring")
st.write("Detect potholes, classify road conditions and explore GPS locations.")

@st.cache_resource
def load_models():
    classifier = YOLO(str(CLASSIFIER_PATH))
    detector = YOLO(str(DETECTOR_PATH))
    return classifier, detector

if not CLASSIFIER_PATH.exists() or not DETECTOR_PATH.exists():
    st.error("One or both AI model files are missing.")
    st.stop()

with st.spinner("Loading ROADGUARD AI models..."):
    classifier, detector = load_models()

st.success("Both AI models loaded successfully!")

st.divider()
st.header("1. AI Road Analysis")

uploaded_file = st.file_uploader(
    "Upload a road image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded road image", width="stretch")

    if st.button("Analyse Road", type="primary"):

        with st.spinner("Analysing road image..."):

            # Classification
            classification = classifier.predict(
                source=image,
                verbose=False
            )[0]

            probabilities = classification.probs.data.cpu().numpy()

            scores = {
                classifier.names[i]: float(score)
                for i, score in enumerate(probabilities)
            }

            predicted_class = max(scores, key=scores.get)

            # Object detection
            detection = detector.predict(
                source=image,
                conf=0.25,
                imgsz=640,
                verbose=False
            )[0]

            annotated = detection.plot()
            annotated = annotated[:, :, ::-1].copy()

        st.header("2. Classification Results")

        st.write("**Predicted road condition:**", predicted_class)
        st.write(
            "**Classification confidence:**",
            f"{scores[predicted_class] * 100:.2f}%"
        )

        st.write("All classification scores:")
        st.bar_chart(scores)

        st.header("3. Pothole Detection")

        boxes = detection.boxes
        count = len(boxes) if boxes is not None else 0

        st.write("**Detected potholes:**", count)

        if count:
            for box in boxes:
                class_id = int(box.cls[0].item())
                confidence = float(box.conf[0].item())
                label = detector.names[class_id]

                st.write(
                    f"- {label}: {confidence * 100:.2f}% confidence"
                )
        else:
            st.info(
                "No potholes detected above the 0.25 confidence threshold. "
                "This does not guarantee that the road is pothole-free."
            )

        st.image(
            annotated,
            caption="Object detection with bounding boxes",
            width="stretch"
        )

st.divider()
st.header("4. Interactive GPS Map")

def get_image_count():
    if not CSV_PATH.exists():
        return 0

    with open(CSV_PATH, encoding="utf-8-sig") as f:
        return max(sum(1 for _ in csv.reader(f)) - 1, 0)

st.metric("Dataset images with GPS metadata", get_image_count())

if MAP_PATH.exists():
    map_html = MAP_PATH.read_text(encoding="utf-8")
    components.html(map_html, height=650, scrolling=True)
else:
    st.warning("GPS map file is missing.")

st.caption(
    "Locations are derived from dataset image metadata. "
    "They are not live tracking and have not been independently "
    "field-verified."
)

st.divider()
st.header("About ROADGUARD AI")
st.write(
    "ROADGUARD AI combines image classification, pothole object "
    "detection and GPS metadata mapping to support road-condition "
    "monitoring and road safety awareness."
)
