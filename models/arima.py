import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from statsmodels.tsa.arima.model import ARIMA
from common import HORIZON, finish, load

close = load()["Close"]
split = int(len(close) * 0.8)


def forecast(series, steps):
    return ARIMA(series.to_numpy(), order=(5, 1, 0)).fit().forecast(steps)


finish("ARIMA", close, close.iloc[split:],
       forecast(close.iloc[:split], len(close) - split), forecast(close, HORIZON))
