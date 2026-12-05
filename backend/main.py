
import json
import re
import joblib

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(
    title="Social Media Sentiment Analysis API"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_methods=["*"],
    allow_headers=["*"]
)

# Load trained pipeline
pipeline = joblib.load(
    "artifacts/sentiment_pipeline.pkl"
)

# Load metrics
with open("artifacts/metrics.json", "r") as f:
    metrics = json.load(f)


# Text cleaning
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


# Request schema
class SentimentRequest(BaseModel):
    text: str


@app.get("/")
def home():
    return {
        "message": "Sentiment Analysis API is running"
    }


# Model metrics
@app.get("/metrics")
def get_metrics():
    return metrics


# Sentiment prediction
@app.post("/predict")
def predict_sentiment(data: SentimentRequest):

    text = data.text.strip()

    if not text:
        raise HTTPException(
            status_code=400,
            detail="Text cannot be empty"
        )

    cleaned_text = clean_text(text)

    if not cleaned_text:
        raise HTTPException(
            status_code=400,
            detail="Text contains no valid English characters"
        )

    prediction = pipeline.predict([cleaned_text])[0]

    probabilities = pipeline.predict_proba(
        [cleaned_text]
    )[0]

    confidence = max(probabilities) * 100

    return {
        "text": text,
        "sentiment": str(prediction),
        "confidence": round(float(confidence), 2)
    }
