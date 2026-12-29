import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from prophet import Prophet
from common import HORIZON, finish, load

close = load()["Close"]
split = int(len(close) * 0.8)


def forecast(series, dates):
    index = series.index.tz_localize(None)
    model = Prophet().fit(pd.DataFrame({"ds": index, "y": series.to_numpy()}))
    return model.predict(pd.DataFrame({"ds": dates}))["yhat"].to_numpy()


test = close.iloc[split:]
future_dates = pd.bdate_range(close.index[-1], periods=HORIZON + 1)[1:]
finish("Prophet", close, test, forecast(close.iloc[:split], test.index),
       forecast(close, future_dates))
