# Stock Market Prediction for the Next 6 Months

Comparison of machine learning, deep learning and time-series models on SBI stock prices.

## Models
- Price forecasting: LSTM, GRU, LSTM-GRU, Random Forest, XGBoost, E-SVR, SVM (SVR), KNN, Linear Regression, ARIMA, Prophet
- Up/down classification: Logistic Regression, Gaussian Naive Bayes

## Run (Python 3.10 to 3.12)
```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python download_data.py
python run_all.py
```
Metrics, plots and forecasts are saved in `results/`.

## Method notes
- Chronological 80/20 train/test split.
- Window models use the previous 60 closing prices; their test scores are one-day-ahead.
- ARIMA, Prophet and Linear Regression test scores cover the whole test period at once, so they are not directly comparable with the one-day-ahead scores.
- 6-month forecasts are illustrative only and are not investment advice.
