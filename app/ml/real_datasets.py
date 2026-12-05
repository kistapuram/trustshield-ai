"""Loader for the optional public SMS dataset (``data/spam.csv``)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"
SMS_SPAM = "spam.csv"


def available():
    """Which optional data files are present."""
    return {"sms_spam": (DATA_DIR / SMS_SPAM).exists()}


def load_sms_spam(path=None):
    """Return ``(texts, labels)`` where 1 == spam.

    The Kaggle export carries a latin-1 encoding and three unnamed trailing
    columns, both handled here.
    """
    path = Path(path or DATA_DIR / SMS_SPAM)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. See data/README.txt")

    df = pd.read_csv(path, encoding="latin-1")
    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]
    cols = list(df.columns)[:2]
    df = df[cols].dropna()
    df.columns = ["label", "text"]

    labels = (df["label"].astype(str).str.strip().str.lower() == "spam").astype(int)
    texts = df["text"].astype(str).tolist()
    return texts, labels.to_numpy()
