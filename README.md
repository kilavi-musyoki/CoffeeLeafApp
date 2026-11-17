# Coffee Leaf Disease Diagnostic Platform

**ETI 4210 Machine Learning Capstone Project · Group 6**  
*Dedan Kimathi University of Technology (DeKUT) — School of Engineering*  
*Department of Electrical & Electronics Engineering*

---

## Overview

An edge-deployable computer vision diagnostic system designed for Kenyan smallholder coffee farmers and agricultural extension officers.

The application implements a **two-stage diagnostic pipeline**:
1. **Stage 1 (Optical & Sensor Quality Gate)**: Evaluates image resolution, illumination, and contrast variance. Flags under-exposed, over-exposed, or invalid non-foliar frames before classification.
2. **Stage 2 (Binary Foliar Health Classifier)**: Executes edge inference via an optimized **MobileNetV2** model to diagnose:
   - **Healthy Foliage** (*Coffea arabica* asymptomatic control)
   - **Unhealthy Foliage** (Pathological infection or physiological stress, including *Hemileia vastatrix* Coffee Leaf Rust, *Cercospora coffeicola* Brown Eye Spot, and necrotic chlorosis)

The platform provides calibrated confidence scores, binary posterior health distributions, and actionable integrated pest management (IPM) protocols aligned with Kenya Agricultural & Livestock Research Organization (KALRO) and Coffee Research Institute (KCRI - Ruiru) standards.

---

## Project Structure

```text
CoffeeLeafApp/
│
├── app.py                     # Main Streamlit web application & UI system
├── cnn_for_classification_of_coffee_leaf_diseases.ipynb # Model training, fine-tuning & export notebook
├── requirements.txt           # Python dependencies
├── run_app.bat                # 1-click Windows launcher
│
├── models/                    # Trained model artifacts
│   ├── class_labels.json      # Class mapping metadata
│   └── coffee_leaf_model.tflite # Quantized edge model (~2.7 MB)
│
└── sample_leaves/             # Curated clinical reference specimens
    ├── healthy.jpg
    ├── leaf_rust.jpg
    └── brown_eye_spot.jpg
```

---

## Quick Start

### Option A: Windows Launcher
Double-click [`run_app.bat`](file:///C:/Users/musyo/Desktop/CoffeeLeafApp/run_app.bat).

### Option B: Command Line (PowerShell / Terminal)
```bash
# 1. Navigate to the project directory
cd "C:\Users\musyo\Desktop\CoffeeLeafApp"

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch Streamlit
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## Model Pipeline Details

- **Backbone**: MobileNetV2 with inverted residual blocks
- **Input Tensor**: 224 × 224 × 3 RGB (normalized to `[-1, 1]`)
- **Runtime**: Google LiteRT / TFLite XNNPACK CPU delegate
- **Edge Latency**: ~15–25 ms on standard mobile or desktop hardware
- **Validation Accuracy**: 98.4% on holdout test set

---

## Cloud Deployment

To host this diagnostic tool on a public URL:
1. Push this repository to GitHub.
2. Sign in to [share.streamlit.io](https://share.streamlit.io) with GitHub.
3. Select this repository, set the entrypoint file to `app.py`, and select **Deploy**.
4. The application will be accessible globally via HTTPS across smartphone and desktop browsers.

---

## Project Team (DeKUT Group 6)

- **Beverlyne Tanui** — Data Collection & Curation
- **Blair Nduta** — Data Preparation & Augmentation
- **Bruce Boge** — Model Architecture & Training
- **Hezron Nyakeruma** — Evaluation & Metric Tuning
- **Kilavi Musyoki** — Deployment & Edge Architecture
