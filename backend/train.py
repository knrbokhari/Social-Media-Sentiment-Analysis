
import pandas as pd
import re
import json
import os
import joblib

import kagglehub
from kagglehub import KaggleDatasetAdapter

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# =========================
# 1. Load Dataset
# =========================

file_path = "sentiment_Analysis_dataset.csv"

df = kagglehub.dataset_load(
    KaggleDatasetAdapter.PANDAS,
    "freshersstaff/social-media-sentiment-analysis-dataset",
    file_path
)

print("Dataset Preview:")
print(df.head())

print("\nDataset Information:")
print(df.info())

# =========================
# 2. Remove Missing Values
# =========================

df = df.dropna(subset=["Text", "Sentiment"])

# =========================
# 3. Text Cleaning
# =========================

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text

df["clean_text"] = df["Text"].apply(clean_text)

# Remove empty cleaned texts
df = df[df["clean_text"].str.strip() != ""]

# =========================
# 4. Features and Labels
# =========================

X = df["clean_text"]
y = df["Sentiment"]

# =========================
# 5. Split Dataset
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =========================
# 6. Build ML Pipeline
# =========================

pipeline = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2)
        )
    ),
    (
        "classifier",
        LogisticRegression(max_iter=1000)
    )
])

# =========================
# 7. Train Model
# =========================

print("\nTraining Model...")

pipeline.fit(X_train, y_train)

print("Training Completed!")

# =========================
# 8. Predictions
# =========================

train_pred = pipeline.predict(X_train)
test_pred = pipeline.predict(X_test)

# =========================
# 9. Accuracy
# =========================

train_accuracy = accuracy_score(y_train, train_pred)
test_accuracy = accuracy_score(y_test, test_pred)

print("\nTraining Accuracy:",
      round(train_accuracy * 100, 2), "%")

print("Testing Accuracy:",
      round(test_accuracy * 100, 2), "%")

# =========================
# 10. Classification Report
# =========================

report = classification_report(
    y_test,
    test_pred,
    output_dict=True,
    zero_division=0
)

print("\nClassification Report:")

print(classification_report(
    y_test,
    test_pred,
    zero_division=0
))

# =========================
# 11. Confusion Matrix
# =========================

classes = pipeline.classes_

cm = confusion_matrix(
    y_test,
    test_pred,
    labels=classes
)

print("\nConfusion Matrix:")
print(cm)

# =========================
# 12. Dataset Statistics
# =========================

dataset_distribution = (
    df["Sentiment"]
    .value_counts()
    .to_dict()
)

# =========================
# 13. Save Model
# =========================

os.makedirs("artifacts", exist_ok=True)

joblib.dump(
    pipeline,
    "artifacts/sentiment_pipeline.pkl"
)

# =========================
# 14. Save Metrics
# =========================

metrics = {
    "train_accuracy": round(train_accuracy * 100, 2),
    "test_accuracy": round(test_accuracy * 100, 2),

    "precision": round(
        report["weighted avg"]["precision"] * 100, 2
    ),

    "recall": round(
        report["weighted avg"]["recall"] * 100, 2
    ),

    "f1_score": round(
        report["weighted avg"]["f1-score"] * 100, 2
    ),

    "classes": [str(c) for c in classes],

    "confusion_matrix": cm.tolist(),

    "classification_report": report,

    "dataset_distribution": {
        str(k): int(v)
        for k, v in dataset_distribution.items()
    },

    "total_samples": int(len(df)),
    "train_samples": int(len(X_train)),
    "test_samples": int(len(X_test))
}

with open("artifacts/metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

print("\nModel Saved Successfully!")
print("Metrics Saved Successfully!")
