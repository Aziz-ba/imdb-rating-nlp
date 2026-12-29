"""Data loading and text cleaning for the IMDb rating task."""
import re
import string
import pandas as pd

def clean_text(text: str) -> str:
    """Lowercase and strip punctuation.

    Punctuation is replaced with a space (not removed outright), so a hyphen
    or comma between words doesn't glue them into one token, e.g.
    "page-turner, well-told" -> "page turner well told" rather than
    "pageturner welltold".
    """
    text = str(text).lower()
    text = re.sub(f"[{re.escape(string.punctuation)}]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def load_data(csv_path: str) -> pd.DataFrame:
    """Load a movies CSV and return columns: description, rating.

    Accepts the Kaggle 'IMDB-Movie-Data.csv' schema (Title/Description/Rating)
    or the bundled sample (title/description/rating).
    """
    df = pd.read_csv(csv_path)
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.rename(columns={"imdb_rating": "rating"})
    df = df[["description", "rating"]].dropna()
    df = df[df["description"].str.len() > 10]
    df["clean"] = df["description"].apply(clean_text)
    return df.reset_index(drop=True)

def clip_rating(rating: float, lo: float = 1.0, hi: float = 10.0) -> float:
    """Clamp a predicted rating to the valid IMDb scale (Ridge can regress outside it)."""
    return max(lo, min(hi, rating))
