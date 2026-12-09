"""Train and evaluate SMS spam classification models."""
from pathlib import Path
import sys

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, ConfusionMatrixDisplay
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "SMSSpamCollection"
OUTPUT_DIR = ROOT / "outputs"
MODEL_DIR = ROOT / "models"
RANDOM_STATE = 42

def load_data():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_FILE}. Run `python download_dataset.py` first."
        )
    data = pd.read_csv(
        DATA_FILE, sep="\t", header=None, names=["label", "message"],
        encoding="utf-8", on_bad_lines="skip"
    )
    data = data.dropna(subset=["label", "message"])
    data["label"] = data["label"].astype(str).str.strip().str.lower()
    data["message"] = data["message"].astype(str)
    data = data[data["label"].isin(["ham", "spam"])]
    if data.empty:
        raise ValueError("No valid ham/spam records were found in the dataset.")
    return data.reset_index(drop=True)

def build_models():
    # TF-IDF is fitted inside each pipeline using training data only.
    return {
        "naive_bayes": Pipeline([
            ("tfidf", TfidfVectorizer(
                lowercase=True, stop_words="english",
                ngram_range=(1, 2), min_df=1, sublinear_tf=True
            )),
            ("classifier", MultinomialNB())
        ]),
        "logistic_regression": Pipeline([
            ("tfidf", TfidfVectorizer(
                lowercase=True, stop_words="english",
                ngram_range=(1, 2), min_df=1, sublinear_tf=True
            )),
            ("classifier", LogisticRegression(
                max_iter=1000, class_weight="balanced",
                random_state=RANDOM_STATE
            ))
        ])
    }

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    data = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        data["message"], data["label"],
        test_size=0.20, random_state=RANDOM_STATE, stratify=data["label"]
    )

    metrics_rows = []
    reports = []
    predictions = pd.DataFrame({
        "message": X_test.reset_index(drop=True),
        "actual_label": y_test.reset_index(drop=True)
    })

    fitted_models = build_models()
    for name, model in fitted_models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        predicted = model.predict(X_test)

        metrics_rows.append({
            "model": name,
            "accuracy": accuracy_score(y_test, predicted),
            "precision_spam": precision_score(y_test, predicted, pos_label="spam", zero_division=0),
            "recall_spam": recall_score(y_test, predicted, pos_label="spam", zero_division=0),
            "f1_spam": f1_score(y_test, predicted, pos_label="spam", zero_division=0)
        })
        reports.append(
            f"MODEL: {name}\n"
            + classification_report(y_test, predicted, labels=["ham", "spam"], zero_division=0)
        )
        predictions[f"{name}_prediction"] = predicted

        display = ConfusionMatrixDisplay.from_predictions(
            y_test, predicted, labels=["ham", "spam"],
            display_labels=["Ham", "Spam"], cmap="Blues", values_format="d"
        )
        display.ax_.set_title(f"Confusion Matrix - {name.replace('_', ' ').title()}")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / f"confusion_matrix_{name}.png", dpi=160)
        plt.close()

    metrics = pd.DataFrame(metrics_rows).sort_values("f1_spam", ascending=False)
    metrics.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
    predictions.to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)
    (OUTPUT_DIR / "classification_report.txt").write_text(
        "\n\n".join(reports), encoding="utf-8"
    )

    best_name = metrics.iloc[0]["model"]
    joblib.dump(fitted_models[best_name], MODEL_DIR / "best_model.joblib")

    summary = (
        f"Total valid messages: {len(data)}\n"
        f"Training messages: {len(X_train)}\n"
        f"Test messages: {len(X_test)}\n"
        f"Random state: {RANDOM_STATE}\n"
        f"Test split: 20% (stratified)\n"
        f"Best model by spam F1-score: {best_name}\n\n"
        f"Class distribution:\n{data['label'].value_counts().to_string()}\n\n"
        f"Model metrics:\n{metrics.to_string(index=False)}\n"
    )
    (OUTPUT_DIR / "run_summary.txt").write_text(summary, encoding="utf-8")
    print("\n" + summary)
    print(f"Outputs saved in: {OUTPUT_DIR}")
    print(f"Best model saved in: {MODEL_DIR / 'best_model.joblib'}")

if __name__ == "__main__":
    main()
