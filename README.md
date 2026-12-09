# SMS Spam Detection using Machine Learning

A reproducible text-classification project that classifies SMS messages as **spam** or **ham** (legitimate). It compares Multinomial Naive Bayes and Logistic Regression using TF-IDF text features.

> **Dataset note:** This repository uses the public UCI SMS Spam Collection. The dataset file is not bundled in this starter package because it could not be retrieved in this environment. Run `python download_dataset.py` to download the original file into `data/`. The downloader checks the official UCI source.

## Project highlights

- Loads and validates the UCI SMS Spam Collection.
- Uses a stratified train/test split to preserve class proportions.
- Converts message text into TF-IDF features.
- Trains and compares Multinomial Naive Bayes and Logistic Regression.
- Reports accuracy, precision, recall, F1-score, confusion matrices and per-message predictions.
- Saves the trained best model for reuse.
- Includes a command-line prediction script.

## Repository structure

```text
SMS-Spam-Detection-ML/
├── data/
│   └── README.md
├── outputs/
│   └── README.md
├── src/
│   ├── train.py
│   └── predict.py
├── .gitignore
├── download_dataset.py
├── requirements.txt
└── README.md
```

Generated files are written to `outputs/` when training is run. The trained model is saved to `models/`.

## Requirements

- Python 3.9 or newer
- pip

Install dependencies:

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## 1. Download the dataset

```bash
python download_dataset.py
```

The official dataset contains 5,574 labeled SMS messages. The source file is tab-separated and has two fields per row: `ham`/`spam` label and message text.

## 2. Train and evaluate

```bash
python src/train.py
```

The script uses a fixed random seed (`42`) and a stratified 80/20 split for reproducibility. It writes:

| Output | Description |
|---|---|
| `outputs/model_comparison.csv` | Accuracy, precision, recall and F1 for each model |
| `outputs/classification_report.txt` | Detailed classification report for each model |
| `outputs/confusion_matrix_*.png` | Confusion matrix images |
| `outputs/test_predictions.csv` | Test-set text, true label and model predictions |
| `models/best_model.joblib` | Saved TF-IDF + classifier pipeline |
| `outputs/run_summary.txt` | Dataset and split information |

**Important:** Metrics are produced by running the code on the downloaded dataset. Do not copy previously reported accuracy figures into this README unless they are reproduced by this exact run and split.

## 3. Predict a new message

After training:

```bash
python src/predict.py "Congratulations! You have won a free prize. Call now!"
```

Example output format:

```text
Message: Congratulations! You have won a free prize. Call now!
Prediction: spam
```

The prediction depends on the trained model and may differ across model versions.

## Methodology

1. Read the labeled SMS dataset.
2. Validate labels and remove rows with missing text or labels.
3. Split data into training and test sets using stratification.
4. Fit a TF-IDF vectorizer on training messages only.
5. Train Multinomial Naive Bayes and Logistic Regression pipelines.
6. Evaluate both models on the held-out test set.
7. Save metrics, reports, predictions, confusion matrices and the best-performing pipeline.

The vectorizer is part of each scikit-learn pipeline, preventing vocabulary leakage from the test set into training.

## Dataset attribution and license

Almeida, T. & Hidalgo, J. (2011). **SMS Spam Collection** [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CC84

Dataset page: https://archive.ics.uci.edu/dataset/228/sms

The UCI page lists the dataset license as **Creative Commons Attribution 4.0 International (CC BY 4.0)**. Retain this attribution when redistributing the dataset.

## Limitations

- The corpus consists of historical English SMS messages and may not represent current spam patterns, other languages, or messaging platforms.
- Accuracy alone is not sufficient for a spam filter; false positives and false negatives should also be reviewed.
- This is an educational machine-learning project, not a production-grade security filter.

## Future improvements

- Test on newer and multilingual message datasets.
- Tune model parameters using cross-validation.
- Review false positives and false negatives manually.
- Add a simple web interface and monitoring for changing spam patterns.
