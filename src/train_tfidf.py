"""
train_tfidf.py
--------------
Trains TF-IDF + Logistic Regression and TF-IDF + Linear SVM on the
preprocessed IMDB dataset, evaluates both, and saves the best model.

Usage:
    uv run python src/train_tfidf.py
    uv run python src/train_tfidf.py --model both --max-features 50000
"""

import argparse
import logging
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.svm import LinearSVC

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
LABEL_NAMES = ["negative", "positive"]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_splits(processed_dir: Path) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    log.info("Loading train/test splits from %s", processed_dir)
    train_df = pd.read_csv(processed_dir / "train.csv")
    test_df = pd.read_csv(processed_dir / "test.csv")

    X_train = train_df["clean_review"].fillna("")
    X_test = test_df["clean_review"].fillna("")
    y_train = train_df["label"]
    y_test = test_df["label"]

    log.info("Train: %d rows | Test: %d rows", len(X_train), len(X_test))
    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# TF-IDF
# ---------------------------------------------------------------------------
def build_vectorizer(max_features: int, ngram_range: tuple) -> TfidfVectorizer:
    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        sublinear_tf=True,       # apply log(1 + tf) — helps with long reviews
        min_df=3,                 # ignore very rare tokens
        max_df=0.95,              # ignore near-universal tokens
    )


def fit_vectorizer(
    vectorizer: TfidfVectorizer,
    X_train: pd.Series,
    X_test: pd.Series,
) -> tuple:
    log.info("Fitting TF-IDF vectorizer …")
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    log.info(
        "Vocabulary size: %d | Matrix shape: %s",
        len(vectorizer.vocabulary_),
        X_train_vec.shape,
    )
    return X_train_vec, X_test_vec


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def get_models() -> dict:
    return {
        "logistic_regression": LogisticRegression(
            C=1.0,
            max_iter=1000,
            solver="lbfgs",
            n_jobs=-1,
        ),
        "linear_svm": LinearSVC(
            C=0.1,
            max_iter=2000,
        ),
    }


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate(
    model,
    model_name: str,
    X_test_vec,
    y_test: pd.Series,
    figures_dir: Path,
) -> float:
    y_pred = model.predict(X_test_vec)
    f1 = f1_score(y_test, y_pred, average="weighted")

    log.info("=" * 55)
    log.info("Model: %s", model_name.replace("_", " ").title())
    log.info("Weighted F1: %.4f", f1)
    log.info("\n%s", classification_report(y_test, y_pred, target_names=LABEL_NAMES))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=LABEL_NAMES)
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"{model_name.replace('_', ' ').title()}\nWeighted F1 = {f1:.4f}")
    plt.tight_layout()

    figures_dir.mkdir(parents=True, exist_ok=True)
    fig_path = figures_dir / f"cm_{model_name}.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    log.info("Confusion matrix saved → %s", fig_path)

    return f1


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------
def save_artifact(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)
    log.info("Saved → %s", path)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def run(
    processed_dir: Path,
    models_dir: Path,
    figures_dir: Path,
    model_choice: str,
    max_features: int,
    ngram_range: tuple,
) -> None:
    X_train, X_test, y_train, y_test = load_splits(processed_dir)

    vectorizer = build_vectorizer(max_features, ngram_range)
    X_train_vec, X_test_vec = fit_vectorizer(vectorizer, X_train, X_test)

    all_models = get_models()
    if model_choice != "both":
        all_models = {model_choice: all_models[model_choice]}

    results: dict[str, float] = {}

    for name, model in all_models.items():
        log.info("Training %s …", name.replace("_", " ").title())
        model.fit(X_train_vec, y_train)
        f1 = evaluate(model, name, X_test_vec, y_test, figures_dir)
        results[name] = f1

    # Pick best model
    best_name = max(results, key=results.get)
    best_model = all_models[best_name]
    best_f1 = results[best_name]

    log.info("=" * 55)
    log.info("Best model: %s  (F1 = %.4f)", best_name.replace("_", " ").title(), best_f1)

    # Save vectorizer + best model
    save_artifact(vectorizer, models_dir / "tfidf_vectorizer.pkl")
    save_artifact(best_model, models_dir / "best_model.pkl")
    save_artifact({"name": best_name, "f1": best_f1}, models_dir / "best_model_meta.pkl")

    # Also save each individual model
    for name, model in all_models.items():
        save_artifact(model, models_dir / f"{name}.pkl")

    log.info("Done ✓")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train TF-IDF baseline models.")
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=Path("data/processed"),
        help="Directory with train.csv and test.csv (default: data/processed)",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path("models"),
        help="Directory to save trained models (default: models)",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=Path("reports/figures"),
        help="Directory to save confusion matrix plots (default: reports/figures)",
    )
    parser.add_argument(
        "--model",
        choices=["logistic_regression", "linear_svm", "both"],
        default="both",
        help="Which model to train (default: both)",
    )
    parser.add_argument(
        "--max-features",
        type=int,
        default=100_000,
        help="Max TF-IDF vocabulary size (default: 100000)",
    )
    parser.add_argument(
        "--ngram-range",
        type=str,
        default="1,2",
        help="N-gram range as 'min,max' (default: 1,2 → unigrams + bigrams)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    ngram_min, ngram_max = map(int, args.ngram_range.split(","))
    run(
        processed_dir=args.processed_dir,
        models_dir=args.models_dir,
        figures_dir=args.figures_dir,
        model_choice=args.model,
        max_features=args.max_features,
        ngram_range=(ngram_min, ngram_max),
    )