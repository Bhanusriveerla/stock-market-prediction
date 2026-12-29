import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from sklearn.linear_model import LinearRegression
from common import HORIZON, finish, load

# Price trend against time.
close = load()["Close"]
days = np.arange(len(close) + HORIZON).reshape(-1, 1)
split = int(len(close) * 0.8)
model = LinearRegression().fit(days[:split], close.iloc[:split])
predicted = model.predict(days[split:len(close)])
model.fit(days[:len(close)], close)
finish("LinearRegression", close, close.iloc[split:], predicted,
       model.predict(days[len(close):]))
