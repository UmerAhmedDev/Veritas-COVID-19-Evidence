import re
import unicodedata
import pandas as pd
import nltk
from nltk.corpus import stopwords, words as nltk_words
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)
nltk.download("words", quiet=True)

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()
english_vocab = set(w.lower() for w in nltk_words.words())

label_map = {
    "SUPPORT": "SUPPORTED",
    "SUPPORTS": "SUPPORTED",
    "SUPPORTED": "SUPPORTED",

    "REFUTE": "REFUTED",
    "REFUTES": "REFUTED",
    "REFUTED": "REFUTED",

    "NOINFO": "NEUTRAL",
    "NO INFO": "NEUTRAL",
    "NOT ENOUGH INFO": "NEUTRAL",
    "NEUTRAL": "NEUTRAL",

    "0": "SUPPORTED",
    "1": "REFUTED",
    "2": "NEUTRAL",

    0: "SUPPORTED",
    1: "REFUTED",
    2: "NEUTRAL",
}


def normalize_text(text):
    text = unicodedata.normalize("NFKC", str(text))
    text = text.replace("\n", " ").replace("\t", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_label(label):
    if label in label_map:
        return label_map[label]

    key = str(label).strip().upper()

    if key not in label_map:
        raise ValueError(f"Unknown label found: {label}")

    return label_map[key]


def clean_text(text):
    """
    Lowercase, strip punctuation, drop stopwords, lemmatize.
    Kept for any downstream lexical analysis -- NOT fed into the
    sentence-transformer embeddings, since those models perform best
    on natural, un-stemmed sentences.
    """
    text = normalize_text(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    tokens = word_tokenize(text)
    cleaned_tokens = []

    for token in tokens:
        if token not in stop_words:
            token = lemmatizer.lemmatize(token)
            cleaned_tokens.append(token)

    return " ".join(cleaned_tokens)


def analyze_text_quality(text, min_tokens=3, min_valid_ratio=0.4):
    """
    Heuristic gibberish / junk-input detector built on NLTK's English
    word list. Catches keyboard mashing, random character strings, and
    inputs that are too short to mean anything -- before they ever
    reach the classifier.

    Returns a dict with:
      is_gibberish     -> bool
      reason           -> human-readable explanation (or None)
      token_count      -> number of alphabetic tokens found
      valid_word_ratio -> fraction of tokens recognized as real words
    """
    normalized = normalize_text(text).lower()
    stripped = re.sub(r"[^a-z0-9\s]", " ", normalized)
    tokens = word_tokenize(stripped)
    alpha_tokens = [t for t in tokens if t.isalpha()]

    if len(alpha_tokens) == 0:
        return {
            "is_gibberish": True,
            "reason": "No recognizable words found.",
            "token_count": 0,
            "valid_word_ratio": 0.0,
        }

    valid_count = sum(
        1 for t in alpha_tokens
        if t in english_vocab or t in stop_words
    )
    valid_ratio = valid_count / len(alpha_tokens)

    if len(alpha_tokens) < min_tokens:
        return {
            "is_gibberish": True,
            "reason": "Text is too short to evaluate.",
            "token_count": len(alpha_tokens),
            "valid_word_ratio": round(valid_ratio, 3),
        }

    if valid_ratio < min_valid_ratio:
        return {
            "is_gibberish": True,
            "reason": "Text doesn't look like recognizable English.",
            "token_count": len(alpha_tokens),
            "valid_word_ratio": round(valid_ratio, 3),
        }

    return {
        "is_gibberish": False,
        "reason": None,
        "token_count": len(alpha_tokens),
        "valid_word_ratio": round(valid_ratio, 3),
    }


def load_dataset(path):
    df = pd.read_csv(path)

    required_columns = ["claim", "evidence", "label"]

    for col in required_columns:
        if col not in df.columns:
            raise ValueError(
                f"Missing column: {col}. Your CSV columns are: {list(df.columns)}"
            )

    df = df[required_columns].copy()
    df = df.dropna()

    df["claim"] = df["claim"].apply(normalize_text)
    df["evidence"] = df["evidence"].apply(normalize_text)
    df["label"] = df["label"].apply(normalize_label)

    df = df.drop_duplicates()
    df = df.reset_index(drop=True)

    return df