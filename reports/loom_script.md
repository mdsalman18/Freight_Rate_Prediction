# Loom Walkthrough Script (~2:30)

### 0:00 – 0:25 | The Problem & How I Validated It
"Hey, I'm going to walk through how I built the freight rate prediction model for Spotter. We have 48,000 training loads from January to October 2025, and we need to predict 12,000 future loads in November and December. Because the test set is strictly in the future—and 12% of those loads touch 8 cities that aren't in the training data at all—I didn't use random K-fold. Instead, I used expanding time splits: June through August for selection, September–October as a confirmation split, and rolling July–October folds. I did compare 8 model variants on these same folds, so the numbers are slightly optimistic."

### 0:25 – 1:05 | Data Issues & Two Trap Columns
"Looking at the data, three things stood out right away. First, about 1.4% of training prices—677 rows—are badly corrupted, either roughly 3.5 times too high or a third too low. I ran a quick classifier to see if they were predictable and got a 0.497 AUC, meaning they're pure random noise. They create an error floor: on clean rows our Sep–Oct MAE is around 40 dollars, versus 96 dollars overall. So during training I filter out those >5 sigma outliers using a Huber model, but I never drop any validation rows.

Second, I dropped two columns that looked helpful at first but broke out of time. `quote_signal` flips correlation sign from month to month—positive in some months, negative in others—and its daily spread drops in Nov–Dec, so we just can't trust it. `market_index` is actually positive every month, weakest in September at 0.11, but adding it blew up our rolling MAE from 107 dollars to 133 dollars."

### 1:05 – 1:50 | Walking Through `features.py` & `train.py`
"In `src/features.py`, everything is fitted on the training fold only. I take `abs(weight)`, add missing and negative flags, impute missing weights with the training median per equipment, compute haversine distance, clip the distance ratio to `[1, 2]`, and use lat/lon coordinates instead of city names so unseen cities still work—on a holdout of 8 cities, MAE is 104 dollars versus 95 dollars on seen cities.

In `src/train.py`, the final model (`8_V2_NoDOM`) predicts `log(rate / distance)`. Stage 1 is a spline-ridge model with one-hot day-of-week. Then I add a shrunk lane effect (`sum / (count + 8)`) computed out-of-fold so Stage 2 doesn't overfit. Stage 2 is a shallow 7-leaf LightGBM on the leftover residuals. I also removed `day_of_month` because within-month trends flipped negative in July, and dropping it brought rolling MAE down from 103 dollars to 99 dollars."

### 1:50 – 2:30 | December Chart & Wrap-Up
"For the December Lexington-to-Fort Wayne chart, predictions sit between 817 and 834 dollars—about 2.27 to 2.32 dollars a mile. Because there's no market data for December and no `day_of_month` feature, the weeks are flat and it only shows a clean weekday pattern, with Thursday about 2% higher than Sunday, which held in every training month. One caveat: the overall level might be slightly low, since the model under-predicted Sep–Oct by about 2.1%. `score.py` passes all checks cleanly. Thanks for watching!"
