"""Data loading utilities for heart disease prediction."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd
import requests

TARGET_COLUMN = "TenYearCHD"

DATASET_URLS: Iterable[str] = (
    "https://raw.githubusercontent.com/OpenMined/TenSEAL/main/tutorials/data/framingham.csv",
    "https://raw.githubusercontent.com/OpenMined/TenSEAL/master/tutorials/data/framingham.csv",
    "https://raw.githubusercontent.com/dark-peak-analytics/R4ScHARR/master/data/df_framingham.csv",
)


def download_dataset(output_path: Path) -> Path:
    """Download Framingham heart disease dataset from public mirrors."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        return output_path

    last_error = None
    for url in DATASET_URLS:
        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            output_path.write_bytes(response.content)
            preview_df = pd.read_csv(output_path, nrows=10)
            if TARGET_COLUMN in preview_df.columns:
                return output_path
        except Exception as exc:  # noqa: BLE001
            last_error = exc

    raise RuntimeError(
        "Unable to download dataset automatically. "
        f"Last error: {last_error}. "
        f"Please place dataset at: {output_path}"
    )


def load_dataset(csv_path: Path) -> pd.DataFrame:
    """Load and validate dataset."""
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Expected target column '{TARGET_COLUMN}' in dataset.")
    return df
