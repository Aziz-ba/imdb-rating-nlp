import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_model_use_points_to_notebook_instead_of_crashing():
    result = subprocess.run(
        [sys.executable, str(ROOT / "src" / "train.py"),
         "--data", str(ROOT / "data" / "sample_movies.csv"), "--model", "use"],
        capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "notebooks/imdb_rating_nlp.ipynb" in result.stderr


def test_model_distilbert_points_to_notebook_instead_of_crashing():
    result = subprocess.run(
        [sys.executable, str(ROOT / "src" / "train.py"),
         "--data", str(ROOT / "data" / "sample_movies.csv"), "--model", "distilbert"],
        capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "notebooks/imdb_rating_nlp.ipynb" in result.stderr


def test_model_tfidf_still_trains_normally():
    result = subprocess.run(
        [sys.executable, str(ROOT / "src" / "train.py"),
         "--data", str(ROOT / "data" / "sample_movies.csv"), "--model", "tfidf"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0
    assert "Metrics:" in result.stdout
