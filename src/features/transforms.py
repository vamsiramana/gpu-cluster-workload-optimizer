"""Scaling, encoding, and derived feature transforms."""

import logging
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder

logger = logging.getLogger(__name__)


def scale_features(df: pd.DataFrame, columns: list[str]):
    scaler = StandardScaler()
    df = df.copy()
    df[columns] = scaler.fit_transform(df[columns])
    return df, scaler


# Not used
def encode_categoricals(df: pd.DataFrame, columns: list[str]):
    encoders = {}
    df = df.copy()
    for col in columns:
        le = LabelEncoder()
        df[col] = np.asarray(le.fit_transform(df[col].astype(str)))
        encoders[col] = le
    return df, encoders


def handle_missing(df: pd.DataFrame, strategy: str = "median") -> pd.DataFrame:
    df = df.copy()
    num_cols = df.select_dtypes(include=[np.number]).columns
    if strategy == "median":
        df[num_cols] = df[num_cols].fillna(df[num_cols].median())
    elif strategy == "zero":
        df[num_cols] = df[num_cols].fillna(0)
    return df


def log_transform(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Apply log1p transform to specified columns to reduce right-skew."""
    df = df.copy()
    for col in columns:
        if col not in df.columns:
            logger.warning("log_transform: column '%s' not found in DataFrame, skipping", col)
            continue
        neg_count = (df[col] < 0).sum()
        if neg_count > 0:
            logger.warning(
                "log_transform: column '%s' has %d negative values that will be clipped to 0",
                col, neg_count,
            )
        df[col] = np.log1p(df[col].clip(lower=0))
    return df
