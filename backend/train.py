import json
from pathlib import Path

import joblib
import kagglehub
import pandas as pd
from kagglehub import KaggleDatasetAdapter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

try:
    from .text_processing import clean_text
except ImportError:
    from text_processing import clean_text

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "sentiment_pipeline.pkl"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
DATASET = "jp797498e/twitter-entity-sentiment-analysis"
TRAIN_FILE = "twitter_training.csv"
VALIDATION_FILE = "twitter_validation.csv"


def load_dataset(filename: str) -> pd.DataFrame:
    data = kagglehub.dataset_load(
        KaggleDatasetAdapter.PANDAS,
        DATASET,
        filename,
    )
    if data.shape[1] != 4:
        raise ValueError(f"Expected 4 columns in {filename}; found {data.shape[1]}.")
    data.columns = ["Id", "Entity", "Sentiment", "Text"]
    return data[["Sentiment", "Text"]].copy()


def prepare_dataset(data: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    input_samples = len(data)
    missing_or_blank = data["Text"].isna() | data["Text"].astype(str).str.strip().eq("")
    usable = data.loc[~missing_or_blank].copy()
    usable["Sentiment"] = usable["Sentiment"].astype(str).str.strip().str.lower()
    usable["clean_text"] = usable["Text"].map(clean_text)

    label_counts = usable.groupby("clean_text")["Sentiment"].nunique()
    conflicting_texts = set(label_counts[label_counts > 1].index)
    without_conflicts = usable.loc[~usable["clean_text"].isin(conflicting_texts)].copy()
    duplicate_mask = without_conflicts.duplicated(subset=["clean_text"], keep="first")
    duplicate_text = int(duplicate_mask.sum())
    retained = without_conflicts.loc[~duplicate_mask].reset_index(drop=True)

    cleaning = {
        "input_samples": int(input_samples),
        "removed_missing_or_blank": int(missing_or_blank.sum()),
        "removed_conflicting_labels": int(usable["clean_text"].isin(conflicting_texts).sum()),
        "removed_duplicate_text": duplicate_text,
        "retained_samples": int(len(retained)),
    }
    return retained, cleaning


def preview_rows(data: pd.DataFrame, limit: int = 5) -> list[dict[str, str]]:
    return [
        {"text": str(row.Text), "sentiment": str(row.Sentiment), "clean_text": str(row.clean_text)}
        for row in data.head(limit).itertuples(index=False)
    ]


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading Twitter sentiment datasets from Kaggle...")
    raw_train = load_dataset(TRAIN_FILE)
    raw_validation = load_dataset(VALIDATION_FILE)

    train_data, train_cleaning = prepare_dataset(raw_train)
    validation_data, validation_cleaning = prepare_dataset(raw_validation)
    if train_data.empty or validation_data.empty:
        raise ValueError("Training or validation dataset is empty after cleaning.")

    X = train_data["clean_text"]
    y = train_data["Sentiment"]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=15000, ngram_range=(1, 3), sublinear_tf=True)),
        ("classifier", LogisticRegression(C=2.0, max_iter=1500, solver="saga")),
    ])
    print(f"Training on {len(X_train):,} examples...")
    pipeline.fit(X_train, y_train)

    test_predictions = pipeline.predict(X_test)
    validation_predictions = pipeline.predict(validation_data["clean_text"])
    labels = [str(label) for label in pipeline.named_steps["classifier"].classes_]
    test_report = classification_report(
        y_test,
        test_predictions,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    validation_report = classification_report(
        validation_data["Sentiment"],
        validation_predictions,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )

    metrics = {
        "model": "TF-IDF + Logistic Regression",
        "dataset": "Twitter Entity Sentiment Analysis (Kaggle)",
        "labels": labels,
        "dataset_info": {
            "train": {
                **train_cleaning,
                "raw_samples": int(len(raw_train)),
                "duplicate_count": train_cleaning["removed_duplicate_text"],
                "null_count": train_cleaning["removed_missing_or_blank"],
                "preview_before": preview_rows(
                    raw_train.assign(clean_text=raw_train["Text"].fillna("").map(clean_text))
                ),
                "preview_after": preview_rows(train_data),
            },
            "validation": {
                **validation_cleaning,
                "raw_samples": int(len(raw_validation)),
                "duplicate_count": validation_cleaning["removed_duplicate_text"],
                "null_count": validation_cleaning["removed_missing_or_blank"],
            },
        },
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "validation_samples": int(len(validation_data)),
        "validation_accuracy": round(accuracy_score(validation_data["Sentiment"], validation_predictions) * 100, 2),
        "test_accuracy": round(accuracy_score(y_test, test_predictions) * 100, 2),
        "precision": round(test_report["weighted avg"]["precision"] * 100, 2),
        "recall": round(test_report["weighted avg"]["recall"] * 100, 2),
        "f1_score": round(test_report["weighted avg"]["f1-score"] * 100, 2),
        "test_classification_report": test_report,
        "validation_classification_report": validation_report,
    }

    joblib.dump(pipeline, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Model saved to {MODEL_PATH}")
    print(f"Metrics saved to {METRICS_PATH}")
    print(f"Holdout test accuracy: {metrics['test_accuracy']}%")
    print(f"Kaggle validation accuracy: {metrics['validation_accuracy']}%")


if __name__ == "__main__":
    main()
