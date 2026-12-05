"""Load the station-hours, split them once, and fingerprint the training rows."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from bike_data import FEATURES, TARGET, make_station_hours


@dataclass(frozen=True)
class Split:
    train: pd.DataFrame
    valid: pd.DataFrame
    test: pd.DataFrame

    def xy(self, part: str) -> tuple[pd.DataFrame, pd.Series]:
        df = getattr(self, part)
        return df[FEATURES], df[TARGET]


def load_data() -> pd.DataFrame:
    """The 6,000 rows everyone uses: default arguments only."""
    return make_station_hours()


def split_data(df: pd.DataFrame, seed: int) -> Split:
    """Stratified 60/20/20 split into train, validation and test rows."""
    train, rest = train_test_split(
        df, test_size=0.4, stratify=df[TARGET], random_state=seed
    )
    valid, test = train_test_split(
        rest, test_size=0.5, stratify=rest[TARGET], random_state=seed
    )
    return Split(train=train, valid=valid, test=test)


def fingerprint(df: pd.DataFrame) -> str:
    """A SHA-256 hash of the rows, their order and their row labels."""
    hashed = pd.util.hash_pandas_object(df, index=True).to_numpy()
    return hashlib.sha256(hashed.tobytes()).hexdigest()
