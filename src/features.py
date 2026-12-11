"""Data cleaning, feature engineering, and training-only label outlier filtering."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor

RANDOM_SEED = 42

EQUIPMENT_ORDER = ["Dry Van", "Flatbed", "Reefer"]

STAGE1_SPLINE_COLS = ["log_distance", "weight_clean", "distance_ratio"]
STAGE2_FEATURE_COLS = [
    "distance",
    "haversine_miles",
    "distance_ratio",
    "log_distance",
    "dx",
    "dy",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "weight_clean",
    "equipment_code",
    "weight_missing",
    "weight_negative",
    "day_of_week",
]


def haversine_miles(
    lat1: pd.Series | np.ndarray,
    lon1: pd.Series | np.ndarray,
    lat2: pd.Series | np.ndarray,
    lon2: pd.Series | np.ndarray,
) -> np.ndarray:
    """Compute great-circle distance in miles between pickup and delivery coordinates."""
    r_miles = 3958.8
    lat1_r = np.radians(np.asarray(lat1, dtype=float))
    lon1_r = np.radians(np.asarray(lon1, dtype=float))
    lat2_r = np.radians(np.asarray(lat2, dtype=float))
    lon2_r = np.radians(np.asarray(lon2, dtype=float))
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return 2.0 * r_miles * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


@dataclass
class FreightFeatureBuilder:
    """Leakage-free feature transformer fitted on training data only.

    Excludes city names, load_id, raw date/month, quote_signal, and market_index.
    """

    equipment_medians_: dict[str, float] = field(default_factory=dict)
    global_weight_median_: float = 0.0
    equipment_categories_: list[str] = field(default_factory=lambda: list(EQUIPMENT_ORDER))

    def fit(self, df: pd.DataFrame) -> "FreightFeatureBuilder":
        """Learn per-equipment weight medians from the training fold only."""
        abs_weight = df["weight"].abs()
        self.global_weight_median_ = float(abs_weight.median())
        self.equipment_medians_ = {
            eq: float(abs_weight[df["equipment"] == eq].median())
            for eq in df["equipment"].dropna().unique()
        }
        seen_eq = sorted(df["equipment"].dropna().unique().tolist())
        # Keep a deterministic order starting with standard equipment types
        ordered = [eq for eq in EQUIPMENT_ORDER if eq in seen_eq]
        extras = [eq for eq in seen_eq if eq not in ordered]
        self.equipment_categories_ = ordered + extras
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean weight/distance anomalies and build deterministic features."""
        out = pd.DataFrame(index=df.index)

        # Weight cleaning: flag missing and negative values, take abs(), impute with train median per equipment
        raw_weight = pd.to_numeric(df["weight"], errors="coerce")
        out["weight_missing"] = raw_weight.isna().astype(int)
        out["weight_negative"] = (raw_weight < 0).fillna(False).astype(int)
        abs_weight = raw_weight.abs().astype(float)

        imputed_weight = abs_weight.copy()
        for eq, med in self.equipment_medians_.items():
            mask = imputed_weight.isna() & (df["equipment"] == eq)
            imputed_weight.loc[mask] = med
        imputed_weight = imputed_weight.fillna(self.global_weight_median_)
        out["weight_clean"] = imputed_weight.astype(float)

        # Geometry and distance features (city-agnostic so unseen cities generalize)
        dist = pd.to_numeric(df["distance"], errors="coerce").astype(float)
        hav = haversine_miles(
            df["pickup_lat"], df["pickup_lon"], df["delivery_lat"], df["delivery_lon"]
        )
        out["distance"] = dist.to_numpy(dtype=float)
        out["haversine_miles"] = hav
        out["distance_ratio"] = np.clip(out["distance"] / np.clip(hav, 1.0, None), 1.0, 2.0)
        out["log_distance"] = np.log(np.clip(out["distance"], 1.0, None))

        out["pickup_lat"] = df["pickup_lat"].astype(float)
        out["pickup_lon"] = df["pickup_lon"].astype(float)
        out["delivery_lat"] = df["delivery_lat"].astype(float)
        out["delivery_lon"] = df["delivery_lon"].astype(float)
        out["dx"] = out["delivery_lon"] - out["pickup_lon"]
        out["dy"] = out["delivery_lat"] - out["pickup_lat"]

        # Equipment encoding + one-hot dummies for linear/spline stage
        eq_map = {eq: idx for idx, eq in enumerate(self.equipment_categories_)}
        out["equipment_code"] = df["equipment"].map(eq_map).fillna(-1).astype(int)
        for eq in self.equipment_categories_[1:]:
            col_name = f"eq_{eq.lower().replace(' ', '_')}"
            out[col_name] = (df["equipment"] == eq).astype(float)

        # Calendar feature: day_of_week only (day_of_month removed; no raw trend/month)
        dates = pd.to_datetime(df["date"])
        out["day_of_week"] = dates.dt.dayofweek.astype(int)

        return out

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit on df and return transformed features."""
        return self.fit(df).transform(df)


def fit_outlier_mask(
    df_train: pd.DataFrame,
    features_train: pd.DataFrame,
    sigma_threshold: float = 5.0,
) -> tuple[np.ndarray, int]:
    """Identify clean training rows using HuberRegressor on log(rate/distance).

    Returns (keep_mask, n_dropped). Must be called on training folds only.
    """
    log_dist = features_train["log_distance"].to_numpy()
    eq_cols = [c for c in features_train.columns if c.startswith("eq_")]
    eq_mat = features_train[eq_cols].to_numpy(dtype=float) if eq_cols else np.empty((len(df_train), 0))
    weight_scaled = features_train["weight_clean"].to_numpy() / 10_000.0

    X = np.column_stack([log_dist, log_dist ** 2, eq_mat, weight_scaled])
    y = np.log(df_train["posted_rate"].to_numpy(dtype=float) / features_train["distance"].to_numpy(dtype=float))

    huber = HuberRegressor(max_iter=500, alpha=1e-4)
    huber.fit(X, y)
    residuals = y - huber.predict(X)
    mad = float(np.median(np.abs(residuals - np.median(residuals))))
    robust_sigma = 1.4826 * mad
    keep_mask = np.abs(residuals) <= sigma_threshold * robust_sigma
    n_dropped = int((~keep_mask).sum())
    return keep_mask, n_dropped
