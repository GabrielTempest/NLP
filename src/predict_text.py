"""
predict_text.py
---------------
Interactive CLI demo: type a movie review and get a sentiment prediction.
Loads the saved TF-IDF vectorizer + best model from models/.

Usage:
    uv run python src/predict_text.py
    uv run python src/predict_text.py --text "This movie was absolutely fantastic!"
    uv run python src/predict_text.py --model models/logistic_regression.pkl
"""

import argparse
import logging
import pickle
import re
import string
import sys
from pathlib import Path

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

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
# NLTK assets
# ---------------------------------------------------------------------------
NLTK_PACKAGES = ["stopwords", "wordnet", "omw-1.4"]


def ensure_nltk_assets() -> None:
    for pkg in NLTK_PACKAGES:
        try:
            nltk.data.find(f"corpora/{pkg}")
        except LookupError:
            nltk.download(pkg, quiet=True)


# ---------------------------------------------------------------------------
# Text cleaning (must mirror setup_data.py exactly)
# ---------------------------------------------------------------------------
_STOP_WORDS: set[str] | None = None


def _get_stop_words() -> set[str]:
    global _STOP_WORDS
    if _STOP_WORDS is None:
        _STOP_WORDS = set(stopwords.words("english"))
    return _STOP_WORDS


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)           # HTML tags
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)  # URLs
    text = re.sub(r"\d+", " ", text)                # digits
    text = text.translate(
        str.maketrans(string.punctuation, " " * len(string.punctuation))
    )
    text = re.sub(r"\s+", " ", text).strip()

    tokens = text.split()
    sw = _get_stop_words()
    tokens = [t for t in tokens if t not in sw and len(t) > 1]

    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(t) for t in tokens]

    return " ".join(tokens)


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
def load_pickle(path: Path):
    if not path.exists():
        log.error("File not found: %s", path)
        sys.exit(1)
    with open(path, "rb") as f:
        return pickle.load(f)


def load_artifacts(
    vectorizer_path: Path,
    model_path: Path,
):
    log.info("Loading vectorizer from %s", vectorizer_path)
    vectorizer = load_pickle(vectorizer_path)
    log.info("Loading model from %s", model_path)
    model = load_pickle(model_path)
    return vectorizer, model


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
LABEL_DISPLAY = {
    1: ("POSITIVE", "🟢"),
    0: ("NEGATIVE", "🔴"),
}


def predict(text: str, vectorizer, model) -> dict:
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])
    label = int(model.predict(vec)[0])

    # Confidence: use decision_function if available (SVM), else predict_proba (LR)
    confidence = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(vec)[0]
        confidence = float(max(proba))
    elif hasattr(model, "decision_function"):
        score = model.decision_function(vec)[0]
        # Convert raw SVM score to a rough 0-1 confidence via sigmoid
        import math
        confidence = 1 / (1 + math.exp(-abs(score)))

    sentiment, icon = LABEL_DISPLAY[label]
    return {
        "sentiment": sentiment,
        "icon": icon,
        "confidence": confidence,
        "cleaned_text": cleaned,
    }


def display_result(result: dict, original_text: str) -> None:
    print()
    print("─" * 50)
    print(f"  Input     : {original_text[:80]}{'…' if len(original_text) > 80 else ''}")
    print(f"  Sentiment : {result['icon']}  {result['sentiment']}")
    if result["confidence"] is not None:
        print(f"  Confidence: {result['confidence']:.1%}")
    print("─" * 50)
    print()


# ---------------------------------------------------------------------------
# Interactive loop
# ---------------------------------------------------------------------------
BANNER = """
╔══════════════════════════════════════════════╗
║       🎬  IMDB Sentiment Analyser  🎬        ║
║  Type a movie review to get a prediction.   ║
║  Commands: 'quit' or 'exit' to stop.        ║
╚══════════════════════════════════════════════╝
"""


def run_interactive(vectorizer, model) -> None:
    print(BANNER)
    while True:
        try:
            text = input("Review > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not text:
            continue
        if text.lower() in {"quit", "exit", "q"}:
            print("Goodbye!")
            break

        result = predict(text, vectorizer, model)
        display_result(result, text)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict sentiment of a movie review using the trained TF-IDF model."
    )
    parser.add_argument(
        "--text",
        type=str,
        default=None,
        help="Review text to classify. If omitted, starts interactive mode.",
    )
    parser.add_argument(
        "--vectorizer",
        type=Path,
        default=Path("models/tfidf_vectorizer.pkl"),
        help="Path to saved TF-IDF vectorizer (default: models/tfidf_vectorizer.pkl)",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/best_model.pkl"),
        help="Path to saved model (default: models/best_model.pkl)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    ensure_nltk_assets()
    vectorizer, model = load_artifacts(args.vectorizer, args.model)

    if args.text:
        # Single prediction mode
        result = predict(args.text, vectorizer, model)
        display_result(result, args.text)
    else:
        # Interactive mode
        run_interactive(vectorizer, model)