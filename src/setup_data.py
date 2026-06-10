"""
setup_data.py
-------------
Loads the raw IMDB dataset, cleans and preprocesses the reviews,
and saves train/test splits to data/processed/.

Usage:
    uv run python src/setup_data.py
    uv run python src/setup_data.py --input data/raw/IMDB\ Dataset.csv --test-size 0.2
"""

import argparse
import logging
import re
import string
from pathlib import Path

import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split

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
# NLTK assets (downloaded once, then cached)
# ---------------------------------------------------------------------------
NLTK_PACKAGES = ["stopwords", "wordnet", "omw-1.4"]


def download_nltk_assets() -> None:
    for pkg in NLTK_PACKAGES:
        try:
            nltk.data.find(f"corpora/{pkg}")
        except LookupError:
            log.info("Downloading NLTK package: %s", pkg)
            nltk.download(pkg, quiet=True)


# ---------------------------------------------------------------------------
# Text cleaning helpers
# ---------------------------------------------------------------------------
_STOP_WORDS = None  # lazy-loaded


def _get_stop_words() -> set[str]:
    global _STOP_WORDS
    if _STOP_WORDS is None:
        _STOP_WORDS = set(stopwords.words("english"))
    return _STOP_WORDS


def remove_html(text: str) -> str:
    """Strip HTML tags (e.g. <br />, <b>, etc.)."""
    return re.sub(r"<[^>]+>", " ", text)


def remove_urls(text: str) -> str:
    return re.sub(r"https?://\S+|www\.\S+", " ", text)


def remove_punctuation(text: str) -> str:
    return text.translate(str.maketrans(string.punctuation, " " * len(string.punctuation)))


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def lemmatize_tokens(tokens: list[str]) -> list[str]:
    lemmatizer = WordNetLemmatizer()
    return [lemmatizer.lemmatize(t) for t in tokens]


def clean_text(text: str, lemmatize: bool = True, remove_stops: bool = True) -> str:
    """
    Full cleaning pipeline for a single review string.

    Steps:
        1. Lowercase
        2. Remove HTML tags
        3. Remove URLs
        4. Remove punctuation / digits
        5. Tokenize
        6. Remove stop words  (optional)
        7. Lemmatize          (optional)
        8. Rejoin tokens
    """
    text = text.lower()
    text = remove_html(text)
    text = remove_urls(text)
    # Remove digits
    text = re.sub(r"\d+", " ", text)
    text = remove_punctuation(text)
    text = normalize_whitespace(text)

    tokens = text.split()

    if remove_stops:
        sw = _get_stop_words()
        tokens = [t for t in tokens if t not in sw and len(t) > 1]

    if lemmatize:
        tokens = lemmatize_tokens(tokens)

    return " ".join(tokens)


# ---------------------------------------------------------------------------
# Dataset loading & encoding
# ---------------------------------------------------------------------------
LABEL_MAP = {"positive": 1, "negative": 0}


def load_raw(path: Path) -> pd.DataFrame:
    log.info("Loading raw dataset from %s", path)
    df = pd.read_csv(path)

    # Validate expected columns
    if "review" not in df.columns or "sentiment" not in df.columns:
        raise ValueError(
            f"Expected columns ['review', 'sentiment'], got {list(df.columns)}"
        )

    log.info("Loaded %d rows", len(df))
    log.info("Class distribution:\n%s", df["sentiment"].value_counts().to_string())
    return df


def encode_labels(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["label"] = df["sentiment"].map(LABEL_MAP)
    if df["label"].isna().any():
        unknown = df.loc[df["label"].isna(), "sentiment"].unique()
        raise ValueError(f"Unknown sentiment values: {unknown}")
    return df


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def run(
    input_path: Path,
    output_dir: Path,
    test_size: float = 0.2,
    random_state: int = 42,
    lemmatize: bool = True,
    remove_stops: bool = True,
) -> None:
    download_nltk_assets()

    df = load_raw(input_path)
    df = encode_labels(df)

    # Clean reviews (can take ~1–2 min for 50k rows)
    log.info("Cleaning reviews (lemmatize=%s, remove_stops=%s) …", lemmatize, remove_stops)
    df["clean_review"] = df["review"].apply(
        lambda t: clean_text(t, lemmatize=lemmatize, remove_stops=remove_stops)
    )

    # Split
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df["label"],
    )
    log.info("Split → train: %d rows | test: %d rows", len(train_df), len(test_df))

    # Save
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train.csv"
    test_path = output_dir / "test.csv"
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    log.info("Saved → %s", train_path)
    log.info("Saved → %s", test_path)
    log.info("Done ✓")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess the IMDB dataset.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/IMDB Dataset.csv"),
        help="Path to raw CSV (default: data/raw/IMDB Dataset.csv)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed"),
        help="Directory for processed train/test CSVs (default: data/processed)",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of data for the test set (default: 0.2)",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    parser.add_argument(
        "--no-lemmatize",
        action="store_true",
        help="Skip lemmatization (faster, slightly lower quality)",
    )
    parser.add_argument(
        "--keep-stopwords",
        action="store_true",
        help="Keep stop words (useful if you plan to use n-grams)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        input_path=args.input,
        output_dir=args.output_dir,
        test_size=args.test_size,
        random_state=args.random_state,
        lemmatize=not args.no_lemmatize,
        remove_stops=not args.keep_stopwords,
    )