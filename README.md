# Audience Forecasting and Anomaly Detection

Synthetic daily audience series with trend, weekly seasonality and noise. Holt-Winters additive forecasting is compared with a seasonal naive baseline on a chronological 56-day holdout. Isolation Forest learns training fitted residuals and flags holdout forecast residuals. Three synthetic spikes are injected into observed holdout data. Metrics: MAE, RMSE, baseline MAE, anomaly precision, recall and F1.

## Run locally
Python 3.11 recommended.
```sh
pip install -r requirements.txt
python -m pytest -q
streamlit run app.py
```
Dashboard includes adjustable series length and seed, forecast comparison, detected anomalies and CSV export.

## Limitations
Synthetic data and injected spikes only. In-sample fitted residuals may underestimate future forecast uncertainty. No real audience validation, prediction intervals, live feeds or production monitoring. Tests use a fixed seed and do not establish performance across all settings.
