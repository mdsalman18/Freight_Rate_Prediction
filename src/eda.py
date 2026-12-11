"""Exploratory data analysis, anomaly verification, and figure generation."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor, LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_SEED = 42
TRAIN_PATH = Path("data/train_test.csv")
VAL_PATH = Path("data/validation.csv")
DEC_PATH = Path("data/december_chart_inputs.csv")
FIG_DIR = Path("reports/figures")
REPORTS_DIR = Path("reports")


def haversine_miles(
    lat1: pd.Series, lon1: pd.Series, lat2: pd.Series, lon2: pd.Series
) -> np.ndarray:
    """Compute great-circle distance in miles between two lat/lon pairs."""
    r_miles = 3958.8
    lat1_r, lon1_r = np.radians(lat1), np.radians(lon1)
    lat2_r, lon2_r = np.radians(lat2), np.radians(lon2)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return 2.0 * r_miles * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def detect_corrupted_rows(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, float]:
    """Flag extreme rate-per-mile rows using HuberRegressor on log(rate/distance)."""
    # Fit a robust linear baseline on distance and equipment so outliers stand out clearly
    log_dist = np.log(df["distance"].to_numpy())
    eq_dummies = pd.get_dummies(df["equipment"], drop_first=True, dtype=float).to_numpy()
    weight_clean = df["weight"].abs().fillna(df["weight"].abs().median()).to_numpy() / 10000.0
    X = np.column_stack([log_dist, log_dist ** 2, eq_dummies, weight_clean])
    y = np.log(df["posted_rate"].to_numpy() / df["distance"].to_numpy())

    huber = HuberRegressor(max_iter=500, alpha=1e-4)
    huber.fit(X, y)
    residuals = y - huber.predict(X)
    mad = np.median(np.abs(residuals - np.median(residuals)))
    robust_sigma = 1.4826 * mad
    is_corrupt = np.abs(residuals) > 5.0 * robust_sigma
    return is_corrupt, residuals, float(robust_sigma)


def check_corruption_predictability(df: pd.DataFrame, is_corrupt: np.ndarray) -> float:
    """Verify via 5-fold CV AUC whether corrupted labels are predictable from features."""
    num_cols = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "distance", "market_index", "quote_signal"]
    work = df[num_cols].copy()
    work["abs_weight"] = df["weight"].abs().fillna(df["weight"].abs().median())
    work["dow"] = pd.to_datetime(df["date"]).dt.dayofweek
    work["month"] = pd.to_datetime(df["date"]).dt.month
    eq = pd.get_dummies(df["equipment"], drop_first=True, dtype=float)
    X = pd.concat([work, eq], axis=1).to_numpy()

    clf = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=500, random_state=RANDOM_SEED),
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    aucs = cross_val_score(clf, X, is_corrupt.astype(int), cv=cv, scoring="roc_auc")
    return float(np.mean(aucs))


def make_figures(
    train: pd.DataFrame,
    val: pd.DataFrame,
    is_corrupt: np.ndarray,
    residuals: np.ndarray,
    monthly_df: pd.DataFrame,
) -> None:
    """Generate and save all EDA figures to reports/figures/."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 160})

    # 1. Rate per mile histogram + residual distribution showing corrupted rows
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    rpm = train["posted_rate"] / train["distance"]
    axes[0].hist(rpm[~is_corrupt], bins=60, color="#1f77b4", alpha=0.85, label="Clean rows")
    axes[0].hist(rpm[is_corrupt], bins=60, color="#d62728", alpha=0.85, label="Corrupted (>5 sigma)")
    axes[0].set_title("Posted Rate per Mile Distribution")
    axes[0].set_xlabel("Rate per Mile ($/mi)")
    axes[0].set_ylabel("Load Count")
    axes[0].legend()

    axes[1].hist(residuals[~is_corrupt], bins=60, color="#1f77b4", alpha=0.85, label="Clean")
    axes[1].hist(residuals[is_corrupt], bins=60, color="#d62728", alpha=0.85, label="Corrupted")
    axes[1].set_title("Log(Rate/Mile) Huber Residuals")
    axes[1].set_xlabel("Residual")
    axes[1].set_ylabel("Load Count")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "rate_per_mile_corruption.png")
    plt.close(fig)

    # 2. Rate per mile by equipment, month, and distance band (clean rows for clarity)
    clean = train.loc[~is_corrupt].copy()
    clean["rpm"] = clean["posted_rate"] / clean["distance"]
    clean["month"] = clean["date"].dt.to_period("M").astype(str)
    clean["dist_band"] = pd.cut(
        clean["distance"],
        bins=[0, 250, 500, 1000, 10000],
        labels=["<250", "250-500", "500-1000", "1000+"],
    )

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    eq_means = clean.groupby("equipment")["rpm"].median().sort_values()
    axes[0].bar(eq_means.index, eq_means.values, color="#064A56")
    axes[0].set_title("Median $/mi by Equipment (Clean)")
    axes[0].set_ylabel("Median $/mi")

    m_means = clean.groupby("month")["rpm"].median()
    axes[1].plot(m_means.index, m_means.values, marker="o", color="#064A56")
    axes[1].set_title("Median $/mi by Month (Clean)")
    axes[1].tick_params(axis="x", rotation=45)

    d_means = clean.groupby("dist_band", observed=False)["rpm"].median()
    axes[2].bar(d_means.index.astype(str), d_means.values, color="#2a9d8f")
    axes[2].set_title("Median $/mi by Distance Band (Clean)")
    axes[2].set_xlabel("Distance (miles)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "rate_per_mile_by_group.png")
    plt.close(fig)

    # 3. Distance vs Haversine ratio and weight anomalies
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ratio = train["distance"] / train["haversine_miles"].clip(lower=1.0)
    axes[0].hist(ratio.clip(upper=3.0), bins=60, color="#264653", alpha=0.88)
    axes[0].axvline(1.0, color="#e76f51", linestyle="--", label="1.0 (straight line)")
    axes[0].axvline(2.0, color="#d62728", linestyle="--", label="2.0 (clip cap)")
    axes[0].set_title("Distance / Haversine Ratio (clipped at 3.0 for plot)")
    axes[0].set_xlabel("Ratio")
    axes[0].legend()

    w = train["weight"].dropna()
    axes[1].hist(w, bins=60, color="#457b9d", alpha=0.88)
    axes[1].axvline(0, color="#d62728", linestyle="--", label=f"Negative weights: {(w < 0).sum()}")
    axes[1].set_title("Weight Distribution (Raw, Non-Null)")
    axes[1].set_xlabel("Weight (lbs)")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "distance_vs_haversine_and_weight.png")
    plt.close(fig)

    # 4. quote_signal trap: monthly correlation sign-flip & daily std collapse
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.3))
    colors = ["#2a9d8f" if v >= 0 else "#d62728" for v in monthly_df["corr_quote_res"]]
    axes[0].bar(monthly_df["month"], monthly_df["corr_quote_res"], color=colors)
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_title("quote_signal vs Price Residual Correlation by Month")
    axes[0].set_ylabel("Pearson r")
    axes[0].tick_params(axis="x", rotation=45)

    train_daily_sd = train.groupby("date")["quote_signal"].std()
    val_daily_sd = val.groupby("date")["quote_signal"].std()
    axes[1].plot(train_daily_sd.index, train_daily_sd.values, label="Train (Jan-Oct)", color="#1f77b4")
    axes[1].plot(val_daily_sd.index, val_daily_sd.values, label="Validation (Nov-Dec)", color="#d62728")
    axes[1].set_title("quote_signal Daily Std Dev (Collapses in Nov-Dec)")
    axes[1].set_ylabel("Daily Std Dev")
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "quote_signal_trap.png")
    plt.close(fig)

    # 5. market_index effect by month
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    colors_m = ["#2a9d8f" if v >= 0 else "#d62728" for v in monthly_df["corr_market_res"]]
    ax.bar(monthly_df["month"], monthly_df["corr_market_res"], color=colors_m)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("market_index vs Price Residual Correlation by Month")
    ax.set_ylabel("Pearson r")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "market_index_by_month.png")
    plt.close(fig)


def main() -> None:
    """Run full EDA, print verified summary statistics, and save figures."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(TRAIN_PATH)
    val = pd.read_csv(VAL_PATH)
    dec = pd.read_csv(DEC_PATH)

    train["date"] = pd.to_datetime(train["date"])
    val["date"] = pd.to_datetime(val["date"])

    train["haversine_miles"] = haversine_miles(
        train["pickup_lat"], train["pickup_lon"], train["delivery_lat"], train["delivery_lon"]
    )
    val["haversine_miles"] = haversine_miles(
        val["pickup_lat"], val["pickup_lon"], val["delivery_lat"], val["delivery_lon"]
    )

    print("=== SHAPES & DATES ===")
    print(f"train_test: {train.shape}, dates {train['date'].min().date()} .. {train['date'].max().date()}")
    print(f"validation: {val.shape}, dates {val['date'].min().date()} .. {val['date'].max().date()}")
    print(f"december  : {dec.shape}")

    print("\n=== DTYPES & MISSING ===")
    print("Train missing:\n", train.isna().sum()[train.isna().sum() > 0])
    print("Val missing:\n", val.isna().sum()[val.isna().sum() > 0])
    print(f"Train exact duplicates: {train.duplicated().sum()}, load_id duplicates: {train['load_id'].duplicated().sum()}")
    print(f"Val exact duplicates  : {val.duplicated().sum()}, load_id duplicates: {val['load_id'].duplicated().sum()}")

    print("\n=== WEIGHT & DISTANCE ANOMALIES ===")
    print(f"Train weight < 0: {(train['weight'] < 0).sum()}, NaN: {train['weight'].isna().sum()}")
    print(f"Val weight < 0  : {(val['weight'] < 0).sum()}, NaN: {val['weight'].isna().sum()}")
    train_ratio = train["distance"] / train["haversine_miles"].clip(lower=1.0)
    val_ratio = val["distance"] / val["haversine_miles"].clip(lower=1.0)
    print(f"Train dist/haversine ratio quantiles (0.01, 0.5, 0.99, max): {np.quantile(train_ratio, [0.01, 0.5, 0.99, 1.0]).round(3)}")
    print(f"Val dist/haversine ratio quantiles   (0.01, 0.5, 0.99, max): {np.quantile(val_ratio, [0.01, 0.5, 0.99, 1.0]).round(3)}")

    print("\n=== TRAIN VS VALIDATION CITY SHIFT ===")
    train_cities = set(train["pickup"]).union(set(train["delivery"]))
    val_cities = set(val["pickup"]).union(set(val["delivery"]))
    unseen_cities = sorted(val_cities - train_cities)
    unseen_val_rows = val["pickup"].isin(unseen_cities) | val["delivery"].isin(unseen_cities)
    print(f"Unseen cities in validation ({len(unseen_cities)}): {unseen_cities}")
    print(f"Validation rows touching unseen cities: {unseen_val_rows.sum()} / {len(val)} ({unseen_val_rows.mean()*100:.2f}%)")

    print("\n=== LABEL CORRUPTION CHECK ===")
    is_corrupt, residuals, robust_sigma = detect_corrupted_rows(train)
    n_corrupt = int(is_corrupt.sum())
    n_high = int((residuals > 5.0 * robust_sigma).sum())
    n_low = int((residuals < -5.0 * robust_sigma).sum())
    auc = check_corruption_predictability(train, is_corrupt)
    rpm = train["posted_rate"] / train["distance"]
    print(f"Corrupted rows (>5 sigma): {n_corrupt} / {len(train)} ({n_corrupt/len(train)*100:.2f}%) | high={n_high}, low={n_low}")
    print(f"Median $/mi clean={rpm[~is_corrupt].median():.3f}, high_corrupt={rpm[residuals > 5*robust_sigma].median():.3f}, low_corrupt={rpm[residuals < -5*robust_sigma].median():.3f}")
    print(f"Corruption predictability 5-fold CV ROC-AUC: {auc:.4f} (expected ~0.50)")

    print("\n=== MONTHLY SIGNAL TRAPS (quote_signal & market_index) ===")
    train["month"] = train["date"].dt.to_period("M").astype(str)
    train["residual"] = residuals
    monthly_rows = []
    for m, grp in train.groupby("month"):
        clean_grp = grp.loc[~is_corrupt[grp.index]]
        corr_q_res = clean_grp["quote_signal"].corr(clean_grp["residual"])
        corr_m_res = clean_grp["market_index"].corr(clean_grp["residual"])
        corr_m_rate = clean_grp["market_index"].corr(clean_grp["posted_rate"])
        monthly_rows.append(
            {
                "month": m,
                "n_rows": len(grp),
                "quote_daily_sd_mean": float(grp.groupby("date")["quote_signal"].std().mean()),
                "corr_quote_res": float(corr_q_res),
                "corr_market_res": float(corr_m_res),
                "corr_market_rate": float(corr_m_rate),
            }
        )
    monthly_df = pd.DataFrame(monthly_rows)
    print(monthly_df.to_string(index=False))
    monthly_df.to_csv(REPORTS_DIR / "eda_monthly_signals.csv", index=False)

    train_q_sd = float(train.groupby("date")["quote_signal"].std().mean())
    val_q_sd = float(val.groupby("date")["quote_signal"].std().mean())
    print(f"\nquote_signal mean daily SD: train={train_q_sd:.4f}, val={val_q_sd:.4f}")

    # Save structured summary for downstream reporting
    summary = {
        "train_rows": int(len(train)),
        "val_rows": int(len(val)),
        "train_weight_neg": int((train["weight"] < 0).sum()),
        "train_weight_nan": int(train["weight"].isna().sum()),
        "val_weight_neg": int((val["weight"] < 0).sum()),
        "val_weight_nan": int(val["weight"].isna().sum()),
        "unseen_cities": unseen_cities,
        "unseen_val_rows": int(unseen_val_rows.sum()),
        "corrupt_rows": n_corrupt,
        "corrupt_pct": round(n_corrupt / len(train) * 100, 3),
        "corrupt_high": n_high,
        "corrupt_low": n_low,
        "corrupt_auc": round(auc, 4),
        "quote_daily_sd_train": round(train_q_sd, 4),
        "quote_daily_sd_val": round(val_q_sd, 4),
    }
    with open(REPORTS_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    make_figures(train, val, is_corrupt, residuals, monthly_df)
    print(f"\nSaved 5 EDA figures to {FIG_DIR}/")


if __name__ == "__main__":
    main()
