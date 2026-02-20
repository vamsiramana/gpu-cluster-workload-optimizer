"""Scaling, encoding, and derived feature transforms."""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder


def scale_features(df: pd.DataFrame, columns: list[str]):
    scaler = StandardScaler()
    df = df.copy()
    df[columns] = scaler.fit_transform(df[columns])
    return df, scaler


def encode_categoricals(df: pd.DataFrame, columns: list[str]):
    encoders = {}
    df = df.copy()
    for col in columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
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
