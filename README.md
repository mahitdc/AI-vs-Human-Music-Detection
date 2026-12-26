# AI vs. Human Music Detection

[![Live App](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://ai-vs-human-music-detection.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

**Live Demo:** **[ai-vs-human-music-detection.streamlit.app](https://ai-vs-human-music-detection.streamlit.app/)**

<p align="center">
  <img src="assets/ai-vs-human-demo.gif" alt="AI vs Human Music Detection Pipeline" width="880"/>
</p>

## Why I Built This

Modern generative music models (Suno, Udio, and similar tools) have gotten good enough that casual listening is no longer a reliable way to tell AI-generated audio apart from human recordings. At the same time, simply throwing raw audio into a heavy deep-learning model often overfits to compression artifacts or specific generator quirks instead of learning broader acoustic differences.

This project takes a **digital signal processing (DSP) + classical ensemble** approach. Instead of treating audio as a black-box waveform, I extract **104 interpretable acoustic features** across **440 songs**—and, in production, slice incoming tracks into **5-second chunks** so predictions reflect the entire song rather than just a lucky intro or chorus.

---

## How It Works

1. **Chunk-by-Chunk Audio Processing (`src/features.py`):**
   When you upload a track (`.mp3`, `.wav`, `.flac`, `.m4a`, or `.ogg`), the inference pipeline splits it into **5-second segments** and computes 104 DSP features per chunk (MFCCs, spectral centroid/bandwidth/rolloff/contrast, chroma, zero-crossing rate, and RMS energy).
2. **Leakage-Free Model Selection (`notebooks/02_train_model.ipynb`):**
   Every candidate model and ensemble was evaluated strictly on the **validation split** (ranked by validation F1 on the AI class, breaking ties with ROC-AUC and accuracy). Once the winning ensemble was locked in, it was refit on `train + validation` and evaluated **once** on the held-out test set.
3. **Song-Level Aggregation (`src/inference.py`):**
   The final classifier—a soft-voting ensemble of **Logistic Regression + XGBoost + Gradient Boosting** (`Vote: LR+XGB+GB`, threshold `0.50`)—scores each 5-second chunk and averages the probabilities to produce a song-level verdict.

---

## Screenshots

### Live Prediction Dashboard
<p align="center">
  <img src="assets/streamlit_live_prediction.png" alt="Streamlit Live Prediction Tab" width="880"/>
</p>

### Track-Level Chunk Analysis & Model Evaluation
<p align="center">
  <img src="reports/figures/THUNDEROUS%20(Demo%201).mp3_analysis.png" alt="Chunk-by-Chunk Track Analysis" width="880"/>
</p>

<p align="center">
  <img src="reports/figures/best_model_cm.png" alt="Held-Out Confusion Matrix" width="430"/>
  <img src="reports/figures/roc_curves_all.png" alt="ROC Curves Across Models" width="430"/>
</p>

---

## Results

| Split | Model | Accuracy | ROC-AUC | Precision (AI) | Recall (AI) | F1 (AI) |
|---|---|---:|---:|---:|---:|---:|
| Validation | `Vote: LR+XGB+GB` | 93.94% | 0.9908 | 89.19% | 100.00% | 0.9429 |
| Held-out Test | `Vote: LR+XGB+GB` | 93.94% | 0.9871 | 91.43% | 96.97% | 0.9412 |

On the held-out test set, the ensemble made **3 false positives** and **1 false negative**, outperforming all standalone models (XGBoost: `0.8889` val F1, Random Forest: `0.8986` val F1, SVM: `0.8657` val F1).

---

## Repository Layout

```text
├── .streamlit/          # Streamlit dark theme configuration
├── app/
│   └── streamlit_app.py # Multi-page dashboard (Live Prediction, Dataset, Results, Methodology)
├── artifacts/           # Saved ensemble model, StandardScaler, feature list, metadata.json
├── data/processed/      # 104-feature full-track and 5s chunked datasets
├── notebooks/           # Dataset creation, training, held-out testing, and scaling experiments
├── reports/
│   ├── figures/         # Confusion matrices, ROC curves, data strategy & demo plots
│   └── metrics/         # Validation leaderboard and 5s held-out evaluation CSVs
├── src/
│   ├── config.py        # Paths and constants
│   ├── features.py      # 104-feature librosa / scipy extraction
│   └── inference.py     # Chunked inference and probability averaging
├── packages.txt         # System dependency (ffmpeg) for Streamlit Cloud
└── requirements.txt     # Python dependencies
```

---

## Running Locally

Make sure `ffmpeg` is installed on your machine (used by `librosa` / `soundfile` to decode compressed formats like MP3 and M4A).

```bash
git clone https://github.com/mahitdc/AI-vs-Human-Music-Detection.git
cd AI-vs-Human-Music-Detection
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

---

## Tech Stack
* **Audio & DSP:** `librosa`, `soundfile`, `scipy`, `numpy`
* **Modeling:** `scikit-learn`, `xgboost`, `pandas`, `joblib`
* **App & Visualization:** `streamlit`, `plotly`
