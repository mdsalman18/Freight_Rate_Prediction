"""Time-based cross-validation, ablations (V1/V2/No-DOM), model selection, and final training."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    median_absolute_error,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold
from sklearn.preprocessing import SplineTransformer, StandardScaler

from features import (
    STAGE1_SPLINE_COLS,
    STAGE2_FEATURE_COLS,
    FreightFeatureBuilder,
    fit_outlier_mask,
)

RANDOM_SEED = 42
TRAIN_PATH = Path("data/train_test.csv")
ARTIFACTS_DIR = Path("artifacts")
REPORTS_DIR = Path("reports")
MODEL_ARTIFACT_PATH = ARTIFACTS_DIR / "freight_rate_model.joblib"

SELECTION_FOLDS = [
    ("2025-06", "2025-05-31", "2025-06-01", "2025-06-30"),
    ("2025-07", "2025-06-30", "2025-07-01", "2025-07-31"),
    ("2025-08", "2025-07-31", "2025-08-01", "2025-08-31"),
]

ROLLING_JUL_OCT_FOLDS = [
    ("2025-07", "2025-06-30", "2025-07-01", "2025-07-31"),
    ("2025-08", "2025-07-31", "2025-08-01", "2025-08-31"),
    ("2025-09", "2025-08-31", "2025-09-01", "2025-09-30"),
    ("2025-10", "2025-09-30", "2025-10-01", "2025-10-31"),
]

CONFIRM_SPLIT = ("2025-09..10", "2025-08-31", "2025-09-01", "2025-10-31")
TWO_MONTH_SPLIT = ("2025-07..08", "2025-06-30", "2025-07-01", "2025-08-31")


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    clean_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute dollar-space regression metrics, plus diagnostic MAE on clean rows."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    wmape = float(np.sum(np.abs(y_true - y_pred)) / np.sum(np.abs(y_true)) * 100.0)
    out = {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MedAE": float(median_absolute_error(y_true, y_pred)),
        "WMAPE_pct": wmape,
        "MAPE_pct": float(mean_absolute_percentage_error(y_true, y_pred) * 100.0),
        "RMSE": float(root_mean_squared_error(y_true, y_pred)),
    }
    if clean_mask is not None and np.any(clean_mask):
        out["MAE_clean"] = float(mean_absolute_error(y_true[clean_mask], y_pred[clean_mask]))
    return out


def _distance_band(distance: pd.Series) -> pd.Series:
    return pd.cut(
        distance,
        bins=[0, 250, 500, 1000, 100000],
        labels=["<250", "250-500", "500-1000", "1000+"],
    ).astype(str)


def _lane_key(df: pd.DataFrame) -> pd.Series:
    return df["pickup"].astype(str) + ">" + df["delivery"].astype(str)


class MedianBaselineModel:
    """Model 1: Simple median $/mile per (equipment, distance_band)."""

    def fit(self, df_train: pd.DataFrame) -> "MedianBaselineModel":
        work = df_train[["equipment", "distance", "posted_rate"]].copy()
        work["rpm"] = work["posted_rate"] / work["distance"]
        work["band"] = _distance_band(work["distance"])
        self.group_medians_ = work.groupby(["equipment", "band"])["rpm"].median().to_dict()
        self.global_median_ = float(work["rpm"].median())
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        bands = _distance_band(df["distance"])
        rpm = [
            self.group_medians_.get((eq, b), self.global_median_)
            for eq, b in zip(df["equipment"], bands)
        ]
        return np.asarray(rpm, dtype=float) * df["distance"].to_numpy(dtype=float)


class RidgeLogRateModel:
    """Model 2: Ridge regression on log(posted_rate) using all rows."""

    def __init__(self, alpha: float = 10.0) -> None:
        self.alpha = alpha
        self.fb = FreightFeatureBuilder()
        self.scaler = StandardScaler()
        self.ridge = Ridge(alpha=alpha, random_state=RANDOM_SEED)

    def fit(self, df_train: pd.DataFrame) -> "RidgeLogRateModel":
        X_df = self.fb.fit_transform(df_train)
        self.feature_cols_ = [c for c in X_df.columns if c != "equipment_code"]
        X = self.scaler.fit_transform(X_df[self.feature_cols_].to_numpy(dtype=float))
        y = np.log(df_train["posted_rate"].to_numpy(dtype=float))
        self.ridge.fit(X, y)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X_df = self.fb.transform(df)
        X = self.scaler.transform(X_df[self.feature_cols_].to_numpy(dtype=float))
        return np.exp(self.ridge.predict(X))


class LightGBML1RawModel:
    """Model 3: LightGBM L1 on raw posted_rate using all rows."""

    def __init__(self) -> None:
        self.fb = FreightFeatureBuilder()
        self.model = lgb.LGBMRegressor(
            objective="regression_l1",
            n_estimators=600,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=50,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=RANDOM_SEED,
            n_jobs=-1,
            verbose=-1,
        )

    def fit(self, df_train: pd.DataFrame) -> "LightGBML1RawModel":
        X_df = self.fb.fit_transform(df_train)
        self.model.fit(X_df[STAGE2_FEATURE_COLS], df_train["posted_rate"].to_numpy(dtype=float))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X_df = self.fb.transform(df)
        preds = self.model.predict(X_df[STAGE2_FEATURE_COLS])
        return np.clip(preds, 1.0, None)


class SplineRidgeCleanModel:
    """Model 4: Spline-Ridge on log(rate/distance) fitted on Huber-cleaned training rows."""

    def __init__(self, alpha: float = 10.0, use_onehot_dow: bool = True) -> None:
        self.alpha = alpha
        self.use_onehot_dow = use_onehot_dow
        self.fb = FreightFeatureBuilder()
        self.spline = SplineTransformer(
            n_knots=7, degree=3, knots="quantile", include_bias=False
        )
        self.scaler = StandardScaler()
        self.ridge = Ridge(alpha=alpha, random_state=RANDOM_SEED)
        self.n_dropped_: int = 0

    def _build_design_matrix(self, X_df: pd.DataFrame, fit: bool = False) -> np.ndarray:
        spline_in = X_df[STAGE1_SPLINE_COLS].to_numpy(dtype=float)
        spline_out = self.spline.fit_transform(spline_in) if fit else self.spline.transform(spline_in)

        eq_cols = [c for c in X_df.columns if c.startswith("eq_")]
        eq_mat = X_df[eq_cols].to_numpy(dtype=float)
        log_dist = X_df["log_distance"].to_numpy(dtype=float)[:, None]
        eq_inter = eq_mat * log_dist

        if self.use_onehot_dow:
            dow_block = np.column_stack(
                [(X_df["day_of_week"].to_numpy() == d).astype(float) for d in range(7)]
            )
        else:
            dow_block = X_df["day_of_week"].to_numpy(dtype=float)[:, None]

        linear_cols = [
            "dx",
            "dy",
            "pickup_lat",
            "pickup_lon",
            "delivery_lat",
            "delivery_lon",
            "weight_missing",
            "weight_negative",
        ]
        linear_mat = X_df[linear_cols].to_numpy(dtype=float)
        raw_mat = np.hstack([spline_out, eq_mat, eq_inter, linear_mat, dow_block])
        return self.scaler.fit_transform(raw_mat) if fit else self.scaler.transform(raw_mat)

    def fit(self, df_train: pd.DataFrame) -> "SplineRidgeCleanModel":
        X_df = self.fb.fit_transform(df_train)
        keep_mask, n_dropped = fit_outlier_mask(df_train, X_df)
        self.n_dropped_ = n_dropped

        df_clean = df_train.loc[keep_mask]
        X_clean = X_df.loc[keep_mask]
        X_design = self._build_design_matrix(X_clean, fit=True)
        y_clean = np.log(
            df_clean["posted_rate"].to_numpy(dtype=float)
            / X_clean["distance"].to_numpy(dtype=float)
        )
        self.ridge.fit(X_design, y_clean)
        return self

    def predict_log_rpm(self, X_df: pd.DataFrame) -> np.ndarray:
        """Predict log(rate / distance) from pre-transformed features."""
        X_design = self._build_design_matrix(X_df, fit=False)
        return self.ridge.predict(X_design)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X_df = self.fb.transform(df)
        log_rpm = self.predict_log_rpm(X_df)
        return np.exp(log_rpm) * X_df["distance"].to_numpy(dtype=float)


class TwoStageStackModel:
    """Two-Stage Stack: Stage 1 Spline-Ridge + optional OOF shrunk lane effect + Stage 2 LightGBM."""

    def __init__(
        self,
        stage2_objective: str = "regression",
        alpha: float = 10.0,
        use_onehot_dow: bool = False,
        use_lane_effect: bool = False,
        lane_smoothing: float = 8.0,
        include_dom: bool = False,
    ) -> None:
        self.stage2_objective = stage2_objective
        self.use_onehot_dow = use_onehot_dow
        self.use_lane_effect = use_lane_effect
        self.lane_smoothing = lane_smoothing
        self.include_dom = include_dom

        self.stage1 = SplineRidgeCleanModel(alpha=alpha, use_onehot_dow=use_onehot_dow)
        self.stage2_cols = list(STAGE2_FEATURE_COLS) + (["day_of_month"] if include_dom else [])
        self.stage2 = lgb.LGBMRegressor(
            objective=stage2_objective,
            n_estimators=500,
            learning_rate=0.02,
            num_leaves=7,
            min_child_samples=100,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            random_state=RANDOM_SEED,
            n_jobs=-1,
            verbose=-1,
        )
        self.lane_effects_: dict[str, float] = {}
        self.n_dropped_: int = 0

    def _stage2_matrix(self, X_df: pd.DataFrame, df_raw: pd.DataFrame) -> pd.DataFrame:
        mat = X_df[STAGE2_FEATURE_COLS].copy()
        if self.include_dom:
            mat["day_of_month"] = pd.to_datetime(df_raw["date"]).dt.day.astype(int).to_numpy()
        return mat

    @staticmethod
    def _fit_shrunk_lane_map(
        lanes: np.ndarray, residuals: np.ndarray, smoothing: float
    ) -> dict[str, float]:
        frame = pd.DataFrame({"lane": lanes, "res": residuals})
        agg = frame.groupby("lane")["res"].agg(["sum", "count"])
        agg["effect"] = agg["sum"] / (agg["count"] + smoothing)
        return agg["effect"].to_dict()

    def fit(self, df_train: pd.DataFrame) -> "TwoStageStackModel":
        X_df = self.stage1.fb.fit_transform(df_train)
        keep_mask, n_dropped = fit_outlier_mask(df_train, X_df)
        self.n_dropped_ = n_dropped
        self.stage1.n_dropped_ = n_dropped

        df_clean = df_train.loc[keep_mask]
        X_clean = X_df.loc[keep_mask]
        X_design = self.stage1._build_design_matrix(X_clean, fit=True)
        y_clean = np.log(
            df_clean["posted_rate"].to_numpy(dtype=float)
            / X_clean["distance"].to_numpy(dtype=float)
        )
        self.stage1.ridge.fit(X_design, y_clean)

        r1 = y_clean - self.stage1.ridge.predict(X_design)

        if self.use_lane_effect:
            lanes_clean = _lane_key(df_clean).to_numpy()
            # Out-of-fold lane encoding so Stage 2 never sees in-sample lane targets
            oof_lane = np.zeros(len(r1), dtype=float)
            kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
            for tr_idx, val_idx in kf.split(r1):
                fold_map = self._fit_shrunk_lane_map(
                    lanes_clean[tr_idx], r1[tr_idx], self.lane_smoothing
                )
                oof_lane[val_idx] = [fold_map.get(ln, 0.0) for ln in lanes_clean[val_idx]]

            self.lane_effects_ = self._fit_shrunk_lane_map(
                lanes_clean, r1, self.lane_smoothing
            )
            r2 = r1 - oof_lane
        else:
            self.lane_effects_ = {}
            r2 = r1

        self.stage2.fit(self._stage2_matrix(X_clean, df_clean), r2)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X_df = self.stage1.fb.transform(df)
        stage1_pred = self.stage1.predict_log_rpm(X_df)
        if self.use_lane_effect:
            lanes = _lane_key(df)
            lane_pred = np.asarray(
                [self.lane_effects_.get(ln, 0.0) for ln in lanes], dtype=float
            )
        else:
            lane_pred = 0.0
        stage2_pred = self.stage2.predict(self._stage2_matrix(X_df, df))
        return np.exp(stage1_pred + lane_pred + stage2_pred) * X_df["distance"].to_numpy(
            dtype=float
        )


def evaluate_folds(
    df: pd.DataFrame,
    folds: list[tuple[str, str, str, str]],
    model_factories: dict[str, Callable[[], object]],
    suite_name: str,
) -> pd.DataFrame:
    """Run expanding-window time folds and return per-fold metrics including MAE_clean."""
    rows = []
    for fold_label, train_end, test_start, test_end in folds:
        tr = df[df["date"] <= train_end].copy()
        te = df[(df["date"] >= test_start) & (df["date"] <= test_end)].copy()
        y_te = te["posted_rate"].to_numpy(dtype=float)

        # Diagnostic clean-row mask on test fold only (never used in training or row dropping)
        fb_diag = FreightFeatureBuilder()
        X_te_diag = fb_diag.fit_transform(te)
        te_clean_mask, _ = fit_outlier_mask(te, X_te_diag)

        for name, factory in model_factories.items():
            model = factory()
            model.fit(tr)
            preds = model.predict(te)
            m = compute_metrics(y_te, preds, clean_mask=te_clean_mask)
            rows.append({"suite": suite_name, "fold": fold_label, "model": name, **m})
    return pd.DataFrame(rows)


def run_unseen_city_check(
    df: pd.DataFrame, model_factory: Callable[[], object], label: str
) -> pd.DataFrame:
    """Hold out 8 training cities completely to verify seen vs unseen-city generalization."""
    rng = np.random.default_rng(RANDOM_SEED)
    all_cities = sorted(set(df["pickup"]).union(set(df["delivery"])))
    held_out = sorted(rng.choice(all_cities, size=8, replace=False).tolist())

    tr_full = df[df["date"] <= "2025-08-31"]
    te = df[df["date"] >= "2025-09-01"]
    tr = tr_full[~(tr_full["pickup"].isin(held_out) | tr_full["delivery"].isin(held_out))].copy()

    model = model_factory()
    model.fit(tr)
    te_preds = model.predict(te)

    te_unseen_mask = te["pickup"].isin(held_out) | te["delivery"].isin(held_out)
    rows = []
    for group_name, mask in [("Seen cities", ~te_unseen_mask), ("Held-out unseen cities", te_unseen_mask)]:
        m = compute_metrics(te.loc[mask, "posted_rate"].to_numpy(), te_preds[mask.to_numpy()])
        rows.append({"variant": label, "group": group_name, "n_rows": int(mask.sum()), **m})
    return pd.DataFrame(rows)


def run_seasonality_and_bias_checks(df: pd.DataFrame, model_factory: Callable[[], object]) -> dict[str, float]:
    """Verify Thursday-vs-Sunday ratio, week1-vs-week4 drift by month, and Sep-Oct bias."""
    clean_fb = FreightFeatureBuilder()
    X_all = clean_fb.fit_transform(df)
    keep_mask, _ = fit_outlier_mask(df, X_all)
    clean = df.loc[keep_mask].copy()
    clean["rpm"] = clean["posted_rate"] / clean["distance"]
    clean["month"] = clean["date"].dt.to_period("M").astype(str)
    clean["dow"] = clean["date"].dt.dayofweek
    clean["dom"] = clean["date"].dt.day

    # Thursday (3) vs Sunday (6) % difference per month
    thu_sun_diffs = []
    w1_w4_diffs = []
    for m, g in clean.groupby("month"):
        thu = g.loc[g["dow"] == 3, "rpm"].median()
        sun = g.loc[g["dow"] == 6, "rpm"].median()
        thu_sun_diffs.append((m, float((thu / sun - 1.0) * 100.0)))

        w1 = g.loc[g["dom"] <= 7, "rpm"].median()
        w4 = g.loc[g["dom"] >= 22, "rpm"].median()
        w1_w4_diffs.append((m, float((w4 / w1 - 1.0) * 100.0)))

    # Sep-Oct level bias
    tr = df[df["date"] <= "2025-08-31"].copy()
    te = df[df["date"] >= "2025-09-01"].copy()
    model = model_factory()
    model.fit(tr)
    te_preds = model.predict(te)
    bias_pct = float((te_preds.mean() / te["posted_rate"].mean() - 1.0) * 100.0)

    print("\n=== SEASONALITY & LEVEL BIAS VERIFICATION ===")
    print("Thursday vs Sunday median $/mi % diff by month:", [(m, round(v, 2)) for m, v in thu_sun_diffs])
    print("Week 4 (>=22) vs Week 1 (<=7) median $/mi % diff by month:", [(m, round(v, 2)) for m, v in w1_w4_diffs])
    print(f"Sep-Oct mean prediction bias vs actual: {bias_pct:.2f}%")
    return {
        "thu_vs_sun_min_pct": round(min(v for _, v in thu_sun_diffs), 2),
        "thu_vs_sun_max_pct": round(max(v for _, v in thu_sun_diffs), 2),
        "sep_oct_mean_bias_pct": round(bias_pct, 2),
    }


def main() -> None:
    """Run all CV suites, apply the strict decision rule, and refit the chosen model."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(TRAIN_PATH)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    model_factories: dict[str, Callable[[], object]] = {
        "1_MedianBaseline": lambda: MedianBaselineModel(),
        "2_RidgeLogRate": lambda: RidgeLogRateModel(alpha=10.0),
        "3_LightGBML1Raw": lambda: LightGBML1RawModel(),
        "4_SplineRidgeClean": lambda: SplineRidgeCleanModel(alpha=10.0, use_onehot_dow=True),
        "5_TwoStageStack_Current": lambda: TwoStageStackModel(
            stage2_objective="regression", use_onehot_dow=False, use_lane_effect=False, include_dom=True
        ),
        "6_V1_OneHotDOW": lambda: TwoStageStackModel(
            stage2_objective="regression", use_onehot_dow=True, use_lane_effect=False, include_dom=True
        ),
        "7_V2_LaneEffect": lambda: TwoStageStackModel(
            stage2_objective="regression", use_onehot_dow=True, use_lane_effect=True, include_dom=True
        ),
        "8_V2_NoDOM": lambda: TwoStageStackModel(
            stage2_objective="regression", use_onehot_dow=True, use_lane_effect=True, include_dom=False
        ),
    }

    print("=== 1. PRE-SEP SELECTION FOLDS (Jun, Jul, Aug) ===")
    sel_df = evaluate_folds(df, SELECTION_FOLDS, model_factories, "selection_pre_sep")
    sel_summary = (
        sel_df.groupby("model")[["MAE", "MAE_clean", "MedAE", "WMAPE_pct", "MAPE_pct", "RMSE"]]
        .mean()
        .sort_values("MAE")
    )
    print(sel_summary.round(3).to_string())

    print("\n=== 2. CONFIRMATION SPLIT (Jan-Aug -> Sep-Oct) ===")
    conf_df = evaluate_folds(df, [CONFIRM_SPLIT], model_factories, "confirm_sep_oct")
    print(conf_df[["model", "MAE", "MAE_clean", "MedAE", "WMAPE_pct", "MAPE_pct", "RMSE"]].sort_values("MAE").round(3).to_string(index=False))

    print("\n=== 3. ROLLING JUL-OCT FOLDS (Jul, Aug, Sep, Oct) ===")
    roll_df = evaluate_folds(df, ROLLING_JUL_OCT_FOLDS, model_factories, "rolling_jul_oct")
    roll_summary = (
        roll_df.groupby("model")[["MAE", "MAE_clean", "MedAE", "WMAPE_pct", "MAPE_pct", "RMSE"]]
        .mean()
        .sort_values("MAE")
    )
    print(roll_summary.round(3).to_string())

    all_metrics = pd.concat([sel_df, conf_df, roll_df], ignore_index=True)
    all_metrics.to_csv(REPORTS_DIR / "metrics.csv", index=False)

    # Apply Decision Rule: better on pre-Sep mean MAE AND not worse on Sep-Oct confirmation MAE
    conf_indexed = conf_df.set_index("model")
    base_sel_mae = float(sel_summary.loc["5_TwoStageStack_Current", "MAE"])
    base_conf_mae = float(conf_indexed.loc["5_TwoStageStack_Current", "MAE"])

    candidates = ["8_V2_NoDOM", "7_V2_LaneEffect", "6_V1_OneHotDOW"]
    adopted = "5_TwoStageStack_Current"
    for cand in candidates:
        c_sel = float(sel_summary.loc[cand, "MAE"])
        c_conf = float(conf_indexed.loc[cand, "MAE"])
        passes = (c_sel < base_sel_mae) and (c_conf <= base_conf_mae)
        print(
            f"Decision check {cand}: pre-Sep MAE {c_sel:.3f} vs {base_sel_mae:.3f}, "
            f"confirm MAE {c_conf:.3f} vs {base_conf_mae:.3f} -> PASS={passes}"
        )
        if passes:
            # Among passing candidates, pick the lowest pre-Sep MAE
            if adopted == "5_TwoStageStack_Current" or c_sel < float(sel_summary.loc[adopted, "MAE"]):
                adopted = cand

    print(f"\n>>> ADOPTED MODEL: {adopted} <<<")

    print(f"\n=== 4. UNSEEN-CITY CHECK ({adopted}) ===")
    city_df = run_unseen_city_check(df, model_factories[adopted], adopted)
    print(city_df.round(3).to_string(index=False))
    city_df.to_csv(REPORTS_DIR / "unseen_city_check.csv", index=False)

    season_info = run_seasonality_and_bias_checks(df, model_factories[adopted])

    print(f"\n=== 5. FINAL FIT ({adopted}) ON ALL 48,000 ROWS ===")
    final_model = model_factories[adopted]()
    final_model.fit(df)
    print(
        f"Final fit dropped {final_model.n_dropped_} / {len(df)} corrupted training rows "
        f"({final_model.n_dropped_/len(df)*100:.2f}%)."
    )
    joblib.dump(final_model, MODEL_ARTIFACT_PATH)
    print(f"Saved final model artifact to {MODEL_ARTIFACT_PATH}")

    meta = {
        "adopted_model": adopted,
        "base_pre_sep_mae": round(base_sel_mae, 3),
        "base_confirm_mae": round(base_conf_mae, 3),
        "adopted_pre_sep_mae": round(float(sel_summary.loc[adopted, "MAE"]), 3),
        "adopted_confirm_mae": round(float(conf_indexed.loc[adopted, "MAE"]), 3),
        "final_train_rows": int(len(df)),
        "final_dropped_rows": int(final_model.n_dropped_),
        **season_info,
    }
    with open(REPORTS_DIR / "train_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()
