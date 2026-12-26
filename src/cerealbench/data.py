"""Data loading, missing-value handling, and Min--Max scaling for CerealBench.

The Kaggle ``80 Cereals`` file contains 77 rows despite its name. Values of
``-1`` in ``carbo``, ``sugars``, and ``potass`` are sentinels for missing
measurements, not numeric zeroes.  The primary analysis imputes each
feature's median and then Min--Max scales all nine features jointly to
``[0, 1]``.  Mean imputation and complete-case analysis are supported as
pre-specified sensitivity analyses.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

# Nine nutritional features, in the order used throughout the paper.
FEATURES: tuple[str, ...] = (
    "calories",
    "protein",
    "fat",
    "sodium",
    "fiber",
    "carbo",
    "sugars",
    "potass",
    "vitamins",
)

ImputeStrategy = Literal["median", "mean", "complete"]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CSV = PROJECT_ROOT / "data" / "cereal.csv"


@dataclass(frozen=True)
class CerealData:
    """Prepared analysis matrix and its provenance."""

    X: np.ndarray
    names: np.ndarray
    frame: pd.DataFrame
    features: tuple[str, ...]
    impute: str
    n_missing_cells: int
    n_complete_case_rows: int
    missing_by_feature: dict[str, int]
    imputed_values: dict[str, float]
    raw_min: dict[str, float]
    raw_max: dict[str, float]

    def to_metadata(self) -> dict:
        return {
            "n": int(self.X.shape[0]),
            "d": int(self.X.shape[1]),
            "impute": self.impute,
            "n_missing_cells": self.n_missing_cells,
            "n_complete_case_rows": self.n_complete_case_rows,
            "missing_by_feature": self.missing_by_feature,
            "imputed_values": {k: float(v) for k, v in self.imputed_values.items()},
            "raw_min": {k: float(v) for k, v in self.raw_min.items()},
            "raw_max": {k: float(v) for k, v in self.raw_max.items()},
        }


def load_raw(path: str | Path | None = None) -> pd.DataFrame:
    """Load the 77-row cereal table and validate its schema."""
    csv_path = Path(path) if path is not None else DEFAULT_CSV
    df = pd.read_csv(csv_path)
    expected = {"name", *FEATURES}
    missing_columns = expected.difference(df.columns)
    if missing_columns:
        raise ValueError(f"Missing expected columns: {sorted(missing_columns)}")
    if len(df) != 77:
        raise ValueError(f"Expected 77 cereal rows, found {len(df)}")
    if df["name"].duplicated().any():
        raise ValueError("Cereal names must be unique")
    return df


def prepare_data(
    impute: ImputeStrategy = "median", path: str | Path | None = None
) -> CerealData:
    """Return the scaled design matrix for the requested missing-data policy.

    Parameters
    ----------
    impute:
        ``"median"`` (primary): replace ``-1`` sentinels by the feature
        median over all 77 rows; ``"mean"``: feature mean; ``"complete"``:
        drop the three rows with any sentinel and retain the 74 complete
        rows.
    """
    if impute not in {"median", "mean", "complete"}:
        raise ValueError(f"Unknown imputation strategy: {impute!r}")
    raw = load_raw(path)
    values = raw.loc[:, FEATURES].astype("float64").replace(-1.0, np.nan)
    missing_mask = values.isna()
    n_missing_cells = int(missing_mask.to_numpy().sum())
    missing_by_feature = {
        feature: int(missing_mask[feature].sum()) for feature in FEATURES
    }
    n_complete = int((~missing_mask.any(axis=1)).sum())

    raw_min = values.min().to_dict()
    raw_max = values.max().to_dict()
    imputed_values: dict[str, float] = {}
    frame = raw.copy()
    if impute == "complete":
        keep = ~missing_mask.any(axis=1)
        frame = raw.loc[keep].reset_index(drop=True)
        values = values.loc[keep].reset_index(drop=True)
    else:
        for feature in FEATURES:
            fill = float(getattr(values[feature], impute)())
            imputed_values[feature] = fill
            values[feature] = values[feature].fillna(fill)
        # Keep a human-readable prepared frame with the actual (imputed)
        # feature values; assign floats after preserving the raw text columns.
        frame[list(FEATURES)] = values.to_numpy(dtype="float64")

    values = values.astype("float32")
    lo = values.min(axis=0)
    hi = values.max(axis=0)
    span = hi - lo
    if (span <= 0).any():
        raise ValueError("Every feature must have a non-zero range")
    X = ((values - lo) / span).to_numpy(dtype=np.float32, copy=True)
    if not np.isfinite(X).all():
        raise ValueError("Prepared matrix contains non-finite values")
    if X.min() < 0.0 or X.max() > 1.0:
        raise ValueError("Min--Max scaling failed to produce [0, 1] values")

    return CerealData(
        X=X,
        names=frame["name"].to_numpy(dtype=str),
        frame=frame,
        features=FEATURES,
        impute=impute,
        n_missing_cells=n_missing_cells,
        n_complete_case_rows=n_complete,
        missing_by_feature=missing_by_feature,
        imputed_values=imputed_values,
        raw_min={k: float(v) for k, v in raw_min.items()},
        raw_max={k: float(v) for k, v in raw_max.items()},
    )
