import json
from pathlib import Path
from threading import RLock
from typing import Any

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from text_processing import clean_text

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "artifacts" / "sentiment_pipeline.pkl"
METRICS_PATH = BASE_DIR / "artifacts" / "metrics.json"
pipeline = joblib.load(MODEL_PATH)
with METRICS_PATH.open(encoding="utf-8") as metrics_file:
    metrics: dict[str, Any] = json.load(metrics_file)
artifact_lock = RLock()
artifact_mtimes = (MODEL_PATH.stat().st_mtime_ns, METRICS_PATH.stat().st_mtime_ns)


def refresh_artifacts() -> None:
    global pipeline, metrics, artifact_mtimes
    current_mtimes = (MODEL_PATH.stat().st_mtime_ns, METRICS_PATH.stat().st_mtime_ns)
    if current_mtimes == artifact_mtimes:
        return
    with artifact_lock:
        current_mtimes = (MODEL_PATH.stat().st_mtime_ns, METRICS_PATH.stat().st_mtime_ns)
        if current_mtimes == artifact_mtimes:
            return
        refreshed_pipeline = joblib.load(MODEL_PATH)
        with METRICS_PATH.open(encoding="utf-8") as metrics_file:
            refreshed_metrics = json.load(metrics_file)
        pipeline = refreshed_pipeline
        metrics = refreshed_metrics
        artifact_mtimes = current_mtimes

app = FastAPI(title="Social Media Sentiment Analysis API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class SentimentRequest(BaseModel):
    text: str


@app.get("/")
def home():
    return {"message": "Sentiment Analysis API is running"}


@app.get("/metrics")
def get_metrics():
    refresh_artifacts()
    return metrics


@app.post("/predict")
def predict_sentiment(data: SentimentRequest):
    refresh_artifacts()
    text = data.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    processed_text = clean_text(text)
    classifier = pipeline.named_steps["classifier"]
    predicted_label = str(pipeline.predict([processed_text])[0]).lower()
    probabilities = pipeline.predict_proba([processed_text])[0]
    label_probabilities = {
        str(label).lower(): float(probability)
        for label, probability in zip(classifier.classes_, probabilities)
    }
    score = label_probabilities.get("positive", 0.0) - label_probabilities.get("negative", 0.0)

    return {
        "text": text,
        "sentiment": predicted_label.capitalize(),
        "score": round(score, 4),
        "confidence": round(max(label_probabilities.values()) * 100, 2),
        "probabilities": {
            label.capitalize(): round(probability * 100, 2)
            for label, probability in label_probabilities.items()
        },
    }
