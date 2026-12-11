# Spotter Freight Rate Prediction

This repo predicts truckload freight rates (`posted_rate`) for future loads in November and December 2025, using 48,000 historical loads from January through October 2025.

## Setup

The raw CSVs and trained model files are kept out of Git (`.gitignore` excludes `data/*.csv` and `artifacts/`). Put the four data files in `data/` before running anything:

- `data/train_test.csv`
- `data/validation.csv`
- `data/december_chart_inputs.csv`
- `data/validation_predictions_template.csv`

Then install the dependencies and run the scripts in order:

```bash
python -m pip install -r requirements.txt
python src/eda.py
python src/train.py
python src/predict.py
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

## Files in This Repo

```text
├── README.md
├── requirements.txt
├── score.py                          # Provided validation & chart script (untouched)
├── data/                             # Local CSVs (ignored by Git)
├── src/
│   ├── eda.py                        # Checks data quality, signal traps, and saves charts
│   ├── features.py                   # Cleans weight/distance and builds features on train only
│   ├── train.py                      # Time-based CV, ablations, model selection, final fit
│   └── predict.py                    # Writes validation_predictions.csv and December predictions
├── artifacts/                        # Saved joblib model (ignored by Git)
├── reports/
│   ├── figures/                      # EDA charts
│   ├── candidate_december.png        # Copy of the scorer's December chart
│   ├── metrics.csv                   # Full CV numbers across all models and splits
│   ├── Assessment_Report.docx        # Written report
│   └── loom_script.md                # 2:30 walkthrough script
├── scorer_results/
│   └── candidate_december.png        # Output from score.py
└── validation_predictions.csv        # Final 12,000 predictions
```

## How the Model Works (in Plain Terms)

- **What it predicts**: Instead of predicting total dollars directly, it predicts `log(rate / distance)` and multiplies `exp(prediction) * distance` at the end. That keeps rate-per-mile behavior consistent across short and long hauls.
- **Final model (`8_V2_NoDOM`)**:
  1. **Stage 1**: A smooth spline-ridge regression on distance, weight, distance ratio, equipment type, coordinates (`lat/lon`, `dx`, `dy`), and 7 day-of-week flags.
  2. **Lane adjustment**: A shrunk residual average per `pickup > delivery` lane (`sum(residual) / (count + 8)`), computed out-of-fold during training so Stage 2 doesn't overfit. Unseen lanes get `0`.
  3. **Stage 2**: A shallow 7-leaf LightGBM model on the remaining residuals, **without** `day_of_month`.
- **Why `day_of_month` was dropped**: Rates drifted up from week 1 to week 4 in most months, but drifted *down* in July (`-2.57%`) and August (`-0.53%`). Removing `day_of_month` improved error on every split (`$99.43` vs `$103.31` MAE on rolling Jul–Oct).
- **What we left out on purpose**:
  - **City names**: 8 cities in validation (`12.06%` of rows) never appear in training, so we use coordinates and distance instead.
  - **`quote_signal`**: Its correlation with price flips from positive to negative across months and its daily spread drops in Nov–Dec, so we can't trust it going forward.
  - **`market_index`**: Positive every month (`0.11–0.47`), but adding it spiked rolling Jul–Oct MAE from `$107.43` to `$132.65`.
  - **Corrupted training prices**: `1.41%` of training rows (`677 / 48,000`) have extreme corrupted rates (~3.5x high or ~0.29x low) that are unpredictable (`AUC = 0.497`). We filter them out during training with a Huber check (`>5 sigma`), while keeping every row in validation. On clean rows, Sep–Oct MAE is `$40.07` vs `$96.06` overall.

## Key Numbers (`8_V2_NoDOM`)

- **Pre-Sep Selection (Jun–Aug mean)**: MAE `$139.49` (`$84.32` clean), MedAE `$64.26`, WMAPE `5.72%`, RMSE `$659.05`
- **Sep–Oct Confirmation**: MAE `$96.06` (`$40.07` clean), MedAE `$26.73`, WMAPE `4.02%`, RMSE `$629.87`
- **Rolling Jul–Oct (mean)**: MAE `$99.43` (`$45.48` clean), MedAE `$30.76`, WMAPE `4.17%`, RMSE `$626.02`
- **Unseen-City Holdout (8 cities)**: Seen `$94.85` MAE vs Unseen `$104.42` MAE
