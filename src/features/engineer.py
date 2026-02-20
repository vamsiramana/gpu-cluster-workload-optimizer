"""Feature engineering for GPU cluster traces."""

import pandas as pd
import numpy as np


def compute_resource_ratios(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["cpu_util_ratio"] = df["cpu_request"] / df["cpu_limit"].replace(0, np.nan)
    df["gpu_util_ratio"] = df["gpu_request"] / df["gpu_limit"].replace(0, np.nan)
    df["rdma_util_ratio"] = df["rdma_request"] / df["rdma_limit"].replace(0, np.nan)
    return df


def compute_app_level_features(df: pd.DataFrame) -> pd.DataFrame:
    agg = df.groupby("app_name").agg(
        instance_count=("instance_name", "count"),
        avg_cpu=("cpu_request", "mean"),
        std_cpu=("cpu_request", "std"),
        avg_gpu=("gpu_request", "mean"),
        std_gpu=("gpu_request", "std"),
        avg_rdma=("rdma_request", "mean"),
        total_gpu=("gpu_request", "sum"),
    ).reset_index()
    agg["std_cpu"] = agg["std_cpu"].fillna(0)
    agg["std_gpu"] = agg["std_gpu"].fillna(0)
    return agg


def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    df = compute_resource_ratios(df)
    # TODO: add temporal features, instance type encoding
    return df
