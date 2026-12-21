# Heart Rate Forecasting from a Wearable Patch

Short-term forecasting of minute-by-minute heart rate recorded by a **Lifetouch** wearable chest patch, using ARIMA, evaluated honestly against a simple baseline.

## Why it matters

In remote patient monitoring, a wearable records vital signs continuously. A short-term forecast can help flag when a patient's heart rate is heading somewhere unusual, so staff can check on them sooner instead of reacting after the fact.

## What the notebook does

1. **Cleans the series:** puts readings on a regular 1-minute grid and fills short gaps.
2. **Splits chronologically:** first 80% for training, last 20% for testing, *before* any cleaning or model selection, so no information from the test period leaks into the model.
3. **Handles outliers on the training data only:** clips readings outside 1.5 × IQR and lists them for review, since a spike can be a genuine clinical event rather than sensor noise.
4. **Checks stationarity** with both the ADF and KPSS tests to justify first differencing (d = 1).
5. **Chooses the ARIMA order by AIC** on the training data only.
6. **Walk-forward evaluation:** for each test minute, predicts the next minute using only earlier readings, the way a live monitoring system would.
7. **Compares against a naive baseline** ("next minute = this minute") using MAE and RMSE in beats per minute.
8. **Forecasts the next 20 minutes** with a 95% prediction interval.

## Results

| Method | MAE (bpm) | RMSE (bpm) |
|---|---|---|
| Naive (last value) | *run notebook* | *run notebook* |
| ARIMA | *run notebook* | *run notebook* |

## Data

The dataset is **not included** in this repository. It contains vital signs (heart rate, respiration rate, SpO2, pulse) recorded once per minute over just under 4 hours. To run the notebook, place the file at `data/PT_Train.csv`.

## How to run

Open the notebook in Google Colab with the badge at the top, create a `data/` folder and upload `PT_Train.csv` into it, then run all cells. To run locally, install the packages in the repository's `requirements.txt`.

## Limitations and next steps

- One recording session: results may not generalise to other patients.
- Univariate: respiration rate and SpO2 are not used. A multivariate model (VAR or an LSTM) could use them.
- A practical next step is an alert rule on the forecast interval, e.g. warn when the upper bound crosses a clinical threshold.

## Tools

Python, pandas, NumPy, statsmodels (ARIMA, ADF, KPSS), scikit-learn (metrics), Matplotlib.
