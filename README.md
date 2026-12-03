
# ROADGUARD AI
### AI-Powered Road Safety and Pothole Detection System

ROADGUARD AI is an AI-based road-condition monitoring project that combines image classification, object detection and GPS metadata mapping.

## Features

- Road classification into clean road, dry pothole and water-filled pothole.
- Pothole detection with bounding boxes.
- Confidence scores for AI predictions.
- Interactive GPS map displaying dataset image locations.

## AI Models

1. Classification model: `best_classifier.pt`
2. Object detection model: `best_detector.pt`

## Dataset

The current GPS map contains 85 images matched with GPS metadata:

- 54 dry pothole images
- 20 water-filled pothole images
- 11 clean road images

Locations are derived from image metadata. They are not live tracking and have not been independently field-verified.

## Run Locally

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run streamlit_app.py
```

## Technologies Used

- Python
- Streamlit
- Ultralytics YOLO
- NumPy
- Pillow
- GPS metadata
- Folium map HTML

## Disclaimer

AI predictions are automated assessments and should be independently verified before road maintenance decisions.
