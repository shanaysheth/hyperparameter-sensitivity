"""Load the five datasets and split them.

Nothing here learns from the data: encoding, scaling and column selection all
happen inside the model pipeline.
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

STUDENT_CATEGORICAL = [
    "Marital status",
    "Application mode",
    "Course",
    "Previous qualification",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
]


def _abalone():
    frame = pd.read_csv(DATA_DIR / "abalone.csv")
    frame["target"] = (frame.pop("rings") >= 10).astype(int)
    return frame, "target", ["sex"]


def _credit_default():
    frame = pd.read_csv(DATA_DIR / "credit_default.csv").drop(columns="ID")
    return frame, "default.payment.next.month", ["SEX", "EDUCATION", "MARRIAGE"]


def _diabetes():
    frame = pd.read_csv(DATA_DIR / "diabetes.csv.gz")
    return frame, "Diabetes_binary", []


def _mushroom():
    frame = pd.read_csv(DATA_DIR / "mushrooms.csv")
    return frame, "class", [c for c in frame.columns if c != "class"]


def _student_dropout():
    frame = pd.read_csv(DATA_DIR / "student_dropout.csv", encoding="utf-8-sig")
    return frame, "Target", STUDENT_CATEGORICAL


LOADERS = {
    "abalone": _abalone,
    "credit_default": _credit_default,
    "diabetes": _diabetes,
    "mushroom": _mushroom,
    "student_dropout": _student_dropout,
}


def load(name):
    """Return (features, target, categorical column names), duplicates removed."""
    frame, target, categorical = LOADERS[name]()
    frame = frame.drop_duplicates().reset_index(drop=True)
    return frame.drop(columns=target), frame[target], categorical


def split(X, y, train_cap=config.TRAIN_CAP, seed=config.SPLIT_SEED):
    """Stratified train/test split, then cap the training part only."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=seed
    )
    if train_cap is not None and len(X_train) > train_cap:
        X_train, _, y_train, _ = train_test_split(
            X_train, y_train, train_size=train_cap, stratify=y_train, random_state=seed
        )
    return X_train, X_test, y_train, y_test
