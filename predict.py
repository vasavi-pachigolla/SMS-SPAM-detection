"""Predict whether a single SMS message is spam or ham."""
from pathlib import Path
import argparse
import joblib

ROOT = Path(__file__).resolve().parents[1]
MODEL_FILE = ROOT / "models" / "best_model.joblib"

def main():
    parser = argparse.ArgumentParser(description="Classify an SMS message as spam or ham.")
    parser.add_argument("message", help="SMS text to classify")
    args = parser.parse_args()

    if not MODEL_FILE.exists():
        raise SystemExit("Trained model not found. Run `python src/train.py` first.")

    model = joblib.load(MODEL_FILE)
    prediction = model.predict([args.message])[0]
    print(f"Message: {args.message}")
    print(f"Prediction: {prediction}")

if __name__ == "__main__":
    main()
