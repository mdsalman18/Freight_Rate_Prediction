# Loom Walkthrough Script (2:30)

**Target length**: ~360 words (~2.5 minutes at a natural speaking pace).

---

### 0:00 – 0:25 | Key Findings & Time-Based Split
"Hi, I'm walking through my solution for the Spotter Freight Rate Prediction assessment. We train on 48,000 loads from January through October 2025 and predict 12,000 future loads in November and December, where 12% of rows touch 8 cities never seen in training. Because validation is strictly in the future, I used expanding time-based splits only: pre-September selection on June–August, a September–October confirmation split, and rolling July–October folds. Since 8 model variants were compared on the same folds, the reported scores are slightly optimistic."

### 0:25 – 1:05 | Label Corruption & Two Excluded Signals
"Three data issues shaped the pipeline. First, `1.41%` of training labels—677 rows—are corrupted, roughly `3.5x` too high or `0.3x` too low, and a 5-fold classifier gets `0.497` ROC-AUC trying to predict them. That creates an irreducible floor: clean-row MAE is `$40` to `$45`, while overall MAE is `$96` to `$99`. We drop `>5 sigma` outliers using a training-only Huber filter inside each fold, never dropping validation rows.

Second, I excluded two trap signals. `quote_signal` flips correlation sign across months—negative in Apr, May, Jul, Oct and positive in Jan–Mar, Jun, Sep—and its daily variation drops in Nov–Dec; its CV harm is small (`+2.5` MAE), so the real reason to drop it is untrustworthiness. `market_index` is positive every month (`0.11–0.47`), weakest in September (`0.11`), and adding it spiked rolling MAE from `$107` to `$133`."

### 1:05 – 1:50 | Code Walkthrough (`features.py` & `train.py`)
"In `src/features.py`, `FreightFeatureBuilder` fits on training folds only: `abs(weight)` with flags, per-equipment median imputation, `haversine_miles`, `distance_ratio` clipped to `[1, 2]`, and coordinates instead of city names so unseen cities generalize (`$104.42` vs `$94.85` MAE).

In `src/train.py`, our final `8_V2_NoDOM` model combines Stage-1 quantile `SplineRidge` (with 7 one-hot day-of-week columns), a 5-fold out-of-fold shrunk lane effect (`k=8`), and a Stage-2 shallow 7-leaf LightGBM **without** `day_of_month`—because within-month drift flips negative in July and removing it improved rolling MAE from `$103.31` to `$99.43`."

### 1:50 – 2:30 | December Forecast & Scorer
"For the 31-day December Lexington-to-Fort Wayne chart, predictions range from `$816.69` to `$834.38` (`$2.269–$2.318/mi`). Because no market data exists and `day_of_month` is removed, there is no month-position trend—only a solid weekly pattern where Thursday beats Sunday by `~2%` every month, though the level may sit slightly low (`-2.14%` bias in Sep–Oct). `score.py` passes cleanly. Thanks!"
