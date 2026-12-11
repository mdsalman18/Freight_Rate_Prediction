"""Generate validation and December chart predictions with strict schema assertions."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# Import model classes into __main__ so joblib can unpickle artifacts saved by train.py
from train import SplineRidgeCleanModel, TwoStageStackModel  # noqa: F401

RANDOM_SEED = 42
TRAIN_PATH = Path("data/train_test.csv")
VAL_PATH = Path("data/validation.csv")
TEMPLATE_PATH = Path("data/validation_predictions_template.csv")
VAL_OUT_PATH = Path("validation_predictions.csv")
DEC_PATH = Path("data/december_chart_inputs.csv")
MODEL_PATH = Path("artifacts/freight_rate_model.joblib")

UNSEEN_CITIES = {
    "Allentown",
    "Charlotte",
    "Chicago",
    "Jackson",
    "Knoxville",
    "Laredo",
    "Norfolk",
    "San Diego",
}


def lookup_city_coords(
    train_df: pd.DataFrame, val_df: pd.DataFrame, city: str, role: str
) -> tuple[float, float]:
    """Look up (lat, lon) for a city from train/validation records."""
    combined = pd.concat([train_df, val_df], ignore_index=True)
    lat_col = f"{role}_lat"
    lon_col = f"{role}_lon"
    sub = combined.loc[combined[role] == city, [lat_col, lon_col]].dropna()
    if sub.empty:
        raise ValueError(f"Could not find coordinates for {role} city '{city}'")
    return float(sub[lat_col].median()), float(sub[lon_col].median())


def print_prediction_summary(val_df: pd.DataFrame, val_preds: np.ndarray) -> None:
    """Print validation prediction summary stats ($ and $/mile) across slices."""
    work = val_df.copy()
    work["pred"] = val_preds
    work["rpm"] = work["pred"] / work["distance"]
    work["month"] = pd.to_datetime(work["date"]).dt.to_period("M").astype(str)
    work["dist_band"] = pd.cut(
        work["distance"],
        bins=[0, 250, 500, 1000, 100000],
        labels=["<250", "250-500", "500-1000", "1000+"],
    ).astype(str)
    work["city_group"] = np.where(
        work["pickup"].isin(UNSEEN_CITIES) | work["delivery"].isin(UNSEEN_CITIES),
        "Unseen city",
        "Seen cities only",
    )
    dates = pd.to_datetime(work["date"])
    dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    work["day_of_week"] = dates.dt.dayofweek.map(lambda d: f"{d}_{dow_names[d]}")
    work["week_of_month"] = pd.cut(
        dates.dt.day, bins=[0, 7, 14, 21, 31], labels=["W1 (1-7)", "W2 (8-14)", "W3 (15-21)", "W4 (22-31)"]
    ).astype(str)

    for group_col in ["equipment", "dist_band", "month", "city_group", "day_of_week", "week_of_month"]:
        tbl = work.groupby(group_col).agg(
            n_rows=("pred", "size"),
            mean_rate=("pred", "mean"),
            median_rate=("pred", "median"),
            mean_rpm=("rpm", "mean"),
            median_rpm=("rpm", "median"),
        )
        print(f"\n-- Validation predictions by {group_col} --")
        print(tbl.round(3).to_string())


def print_december_pattern(dec_df: pd.DataFrame) -> None:
    """Print December $/mile by day_of_week and week_of_month."""
    work = dec_df.copy()
    work["rpm"] = work["predicted_rate"] / work["distance"]
    dates = pd.to_datetime(work["date"])
    dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    work["day_of_week"] = dates.dt.dayofweek.map(lambda d: f"{d}_{dow_names[d]}")
    work["week_of_month"] = pd.cut(
        dates.dt.day, bins=[0, 7, 14, 21, 31], labels=["W1 (1-7)", "W2 (8-14)", "W3 (15-21)", "W4 (22-31)"]
    ).astype(str)

    for group_col in ["day_of_week", "week_of_month"]:
        tbl = work.groupby(group_col).agg(
            n_rows=("predicted_rate", "size"),
            mean_rate=("predicted_rate", "mean"),
            mean_rpm=("rpm", "mean"),
        )
        print(f"\n-- December predictions by {group_col} --")
        print(tbl.round(3).to_string())


def main() -> None:
    """Load trained model, predict validation and December inputs, and assert all checks."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model artifact not found: {MODEL_PATH}. Run src/train.py first.")

    model = joblib.load(MODEL_PATH)
    train_df = pd.read_csv(TRAIN_PATH)
    val_df = pd.read_csv(VAL_PATH)
    template_df = pd.read_csv(TEMPLATE_PATH)

    # 1. Validation predictions
    val_preds = model.predict(val_df)
    out_val = pd.DataFrame(
        {
            "load_id": val_df["load_id"].astype(str),
            "predicted_rate": np.round(val_preds, 2),
        }
    )
    out_val.to_csv(VAL_OUT_PATH, index=False)

    # 2. December chart predictions
    dec_df = pd.read_csv(DEC_PATH)
    expected_dec_cols = [
        "pickup",
        "delivery",
        "distance",
        "equipment",
        "weight",
        "date",
        "predicted_rate",
    ]
    assert list(dec_df.columns) == expected_dec_cols, "Unexpected columns in december_chart_inputs.csv"

    p_lat, p_lon = lookup_city_coords(train_df, val_df, "Lexington", "pickup")
    d_lat, d_lon = lookup_city_coords(train_df, val_df, "Fort Wayne", "delivery")

    dec_in = dec_df.copy()
    dec_in["pickup_lat"] = p_lat
    dec_in["pickup_lon"] = p_lon
    dec_in["delivery_lat"] = d_lat
    dec_in["delivery_lon"] = d_lon

    dec_preds = model.predict(dec_in)
    dec_out = dec_df[expected_dec_cols].copy()
    dec_out["predicted_rate"] = np.round(dec_preds, 2)
    dec_out.to_csv(DEC_PATH, index=False)

    # 3. Strict post-write assertions on saved files
    check_val = pd.read_csv(VAL_OUT_PATH)
    assert list(check_val.columns) == ["load_id", "predicted_rate"], "Invalid validation columns"
    assert len(check_val) == 12_000, f"Expected 12,000 rows, got {len(check_val)}"
    assert check_val["load_id"].tolist() == template_df["load_id"].tolist(), (
        "load_id order does not match validation_predictions_template.csv"
    )
    assert not check_val["predicted_rate"].isna().any(), "NaN in validation predicted_rate"
    assert np.isfinite(check_val["predicted_rate"]).all(), "Non-finite validation predicted_rate"
    assert (check_val["predicted_rate"] > 0).all(), "Non-positive validation predicted_rate"

    check_dec = pd.read_csv(DEC_PATH)
    assert list(check_dec.columns) == expected_dec_cols, "December column order mismatch"
    assert len(check_dec) == 31, f"Expected 31 December rows, got {len(check_dec)}"
    assert not check_dec["predicted_rate"].isna().any(), "NaN in December predicted_rate"
    assert np.isfinite(check_dec["predicted_rate"]).all(), "Non-finite December predicted_rate"
    assert (check_dec["predicted_rate"] > 0).all(), "Non-positive December predicted_rate"

    print(
        f"All assertions passed! Wrote {VAL_OUT_PATH} ({len(check_val):,} rows) and {DEC_PATH} ({len(check_dec)} rows)."
    )
    dec_rpm = check_dec["predicted_rate"] / check_dec["distance"]
    print(
        f"December rate range: ${check_dec['predicted_rate'].min():.2f}..${check_dec['predicted_rate'].max():.2f} "
        f"(${dec_rpm.min():.3f}..${dec_rpm.max():.3f}/mi)"
    )
    print_prediction_summary(val_df, check_val["predicted_rate"].to_numpy())
    print_december_pattern(check_dec)


if __name__ == "__main__":
    main()
