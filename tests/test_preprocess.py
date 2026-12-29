import pathlib
import pandas as pd
import pytest
from preprocess import clean_text, load_data, clip_rating


def test_clean_text_lowercases_and_strips_punctuation():
    assert clean_text("Hello, World!") == "hello world"


def test_clean_text_separates_hyphenated_and_adjacent_words():
    assert clean_text("A page-turner, well-told.") == "a page turner well told"


def test_load_data_returns_expected_columns(tmp_path):
    csv = tmp_path / "movies.csv"
    csv.write_text("Title,Description,Rating\nA Film,A great movie indeed,8.5\nAnother,A decent one too,7.0\n")
    df = load_data(str(csv))
    assert set(["description", "rating", "clean"]).issubset(df.columns)
    assert len(df) == 2


def test_load_data_drops_short_descriptions(tmp_path):
    csv = tmp_path / "movies.csv"
    csv.write_text("Title,Description,Rating\nA,Hi,8.0\nB,A proper description here,7.5\n")
    df = load_data(str(csv))
    assert len(df) == 1
    assert "proper" in df["description"].iloc[0]


def test_clip_rating_clamps_out_of_range_values():
    assert clip_rating(12.4) == 10.0
    assert clip_rating(-1.5) == 1.0
    assert clip_rating(6.7) == 6.7
