# Spotter Freight Rate Prediction

Reproducible, leakage-free ML pipeline for predicting freight `posted_rate` across future time horizons and unseen lanes.

## Data Placement (Not Committed to Git)

`data/*.csv` and `artifacts/` are excluded in `.gitignore`. Before running the pipeline, place these four CSV files in `data/`:

- `data/train_test.csv`
- `data/validation.csv`
- `data/december_chart_inputs.csv`
- `data/validation_predictions_template.csv`

## Exact Run Commands

```bash
python -m pip install -r requirements.txt
python src/eda.py
python src/train.py
python src/predict.py
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

## Solution Summary

- **Final Model (`8_V2_NoDOM`)**: Stage-1 quantile `SplineRidge` (with 7 one-hot `day_of_week` columns, `log_distance`, `weight_clean`, clipped `distance_ratio`, equipment interactions, and coordinates) + 5-fold out-of-fold shrunk additive lane effect (`sum(residual) / (count + 8)`; `0.0` for unseen lanes) + Stage-2 shallow `LightGBM` (`num_leaves=7`, `lr=0.02`, `500` trees, L2) on remaining residuals **without** `day_of_month`.
- **Why `day_of_month` Was Removed**: Within-month drift is inconsistent across months (`+0.88%` to `+4.04%` week-4 vs week-1 in most months, but `-2.57%` in July and `-0.53%` in August), so removing it improved MAE across every suite (`139.49` vs `143.92` pre-Sep, `96.06` vs `96.50` Sep–Oct, `99.43` vs `103.31` rolling Jul–Oct).
- **Verified Metrics (`8_V2_NoDOM`)**:
  - **Pre-Sep Selection (Jun–Aug mean)**: `MAE = $139.49` (`$84.32` clean), `MedAE = $64.26`, `WMAPE = 5.719%`, `RMSE = $659.05`
  - **Confirmation (Jan–Aug → Sep–Oct)**: `MAE = $96.06` (`$40.07` clean), `MedAE = $26.73`, `WMAPE = 4.015%`, `RMSE = $629.87`
  - **Rolling Jul–Oct (mean)**: `MAE = $99.43` (`$45.48` clean), `MedAE = $30.76`, `WMAPE = 4.165%`, `RMSE = $626.02`
  - **Unseen-City Holdout (8 cities)**: Seen `MAE = $94.85` (`MedAE = $26.77`, `WMAPE = 4.008%`) vs Unseen `MAE = $104.42` (`MedAE = $30.64`, `WMAPE = 4.238%`)
- **Noise Floor & Excluded Traps**: Drops `1.41%` (`677 / 48,000`) corrupted training labels (`AUC = 0.4971`) inside training folds only; these set an irreducible floor (`~$40–45` clean MAE vs `~$96–99` overall). Excludes `quote_signal` (monthly sign flips; Nov–Dec SD drops) and `market_index` (positive every month `0.11–0.47`, but spikes rolling MAE from `$107.43` to `$132.65`). Eight variants were compared on the same folds, so reported scores are slightly optimistic.
