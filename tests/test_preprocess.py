import pathlib
import pandas as pd
import pytest
from preprocess import clean_text, load_data


def test_clean_text_lowercases_and_strips_punctuation():
    assert clean_text("Hello, World!") == "hello world"


def test_load_data_returns_expected_columns(tmp_path):
    csv = tmp_path / "movies.csv"
    csv.write_text("Title,Description,Rating\nA Film,A great movie,8.5\nAnother,Short one,7.0\n")
    df = load_data(str(csv))
    assert set(["description", "rating", "clean"]).issubset(df.columns)
    assert len(df) == 2


def test_load_data_drops_short_descriptions(tmp_path):
    csv = tmp_path / "movies.csv"
    csv.write_text("Title,Description,Rating\nA,Hi,8.0\nB,A proper description here,7.5\n")
    df = load_data(str(csv))
    assert len(df) == 1
    assert "proper" in df["description"].iloc[0]
