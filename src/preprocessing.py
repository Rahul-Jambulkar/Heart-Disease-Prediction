"""Preprocessing utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Clip numeric values by training quantiles to reduce outlier impact."""

    def __init__(self, lower: float = 0.01, upper: float = 0.99):
        self.lower = lower
        self.upper = upper
        self.lower_bounds_: np.ndarray | None = None
        self.upper_bounds_: np.ndarray | None = None

    def fit(self, X, y=None):
        X_arr = np.asarray(X, dtype=float)
        self.lower_bounds_ = np.nanquantile(X_arr, self.lower, axis=0)
        self.upper_bounds_ = np.nanquantile(X_arr, self.upper, axis=0)
        return self

    def transform(self, X):
        X_arr = np.asarray(X, dtype=float)
        return np.clip(X_arr, self.lower_bounds_, self.upper_bounds_)


def clean_dataframe(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    """Clean inconsistent values and duplicates."""
    out = df.copy()
    out.columns = [c.strip() for c in out.columns]
    out = out.drop_duplicates().reset_index(drop=True)
    out[target_col] = pd.to_numeric(out[target_col], errors="coerce")
    out = out[out[target_col].isin([0, 1])]
    out[target_col] = out[target_col].astype(int)
    return out


def split_feature_types(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Identify categorical and numerical columns."""
    categorical_cols = [
        c
        for c in df.columns
        if (df[c].dtype == "object" or str(df[c].dtype).startswith("category"))
    ]
    numeric_cols = [c for c in df.columns if c not in categorical_cols]
    return categorical_cols, numeric_cols


def build_baseline_preprocessor(feature_df: pd.DataFrame) -> ColumnTransformer:
    """Create preprocessing pipeline for baseline models."""
    categorical_cols, numeric_cols = split_feature_types(feature_df)

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("clipper", QuantileClipper()),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols),
        ],
        remainder="drop",
    )


@dataclass
class ANFISPreprocessor:
    """Simple preprocessor for ANFIS selected features."""

    feature_names: list[str]
    medians_: np.ndarray | None = None
    lower_: np.ndarray | None = None
    upper_: np.ndarray | None = None
    mean_: np.ndarray | None = None
    std_: np.ndarray | None = None

    def fit(self, X: pd.DataFrame) -> "ANFISPreprocessor":
        arr = X[self.feature_names].to_numpy(dtype=float)
        self.medians_ = np.nanmedian(arr, axis=0)
        inds = np.where(np.isnan(arr))
        arr[inds] = np.take(self.medians_, inds[1])

        self.lower_ = np.quantile(arr, 0.01, axis=0)
        self.upper_ = np.quantile(arr, 0.99, axis=0)
        arr = np.clip(arr, self.lower_, self.upper_)

        self.mean_ = arr.mean(axis=0)
        self.std_ = arr.std(axis=0)
        self.std_[self.std_ == 0.0] = 1.0
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        arr = X[self.feature_names].to_numpy(dtype=float)
        inds = np.where(np.isnan(arr))
        arr[inds] = np.take(self.medians_, inds[1])
        arr = np.clip(arr, self.lower_, self.upper_)
        return (arr - self.mean_) / self.std_
