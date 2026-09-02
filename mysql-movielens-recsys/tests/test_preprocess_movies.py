"""Unit tests for the title -> year parser used before LOAD DATA."""

import pytest

from preprocess_movies import parse_year


@pytest.mark.parametrize(
    ("title", "year"),
    [
        ("Toy Story (1995)", 1995),
        ("Heat (1995) ", 1995),                 # trailing space
        ("Some Series (2006–2007)", 2006),      # en-dash range
        ("Open Range (2006-)", 2006),           # hyphen, open-ended range
        ("Unbalanced (1983))", 1983),           # one stray closing parenthesis
        ("Film (1850)", 1850),
        ("Film (2030)", 2030),
    ],
)
def test_parse_year_accepts_documented_forms(title, year):
    assert parse_year(title) == year


@pytest.mark.parametrize(
    "title",
    [
        "No Year Here",
        "Middle (1999) Not At End",
        "Out Of Range (1849)",
        "Out Of Range (2031)",
        "Three Digits (999)",
    ],
)
def test_parse_year_returns_none_when_not_a_trailing_valid_year(title):
    assert parse_year(title) is None
