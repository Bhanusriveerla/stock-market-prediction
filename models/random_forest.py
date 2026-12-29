import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sklearn.ensemble import RandomForestRegressor
from common import run_window_model

model = RandomForestRegressor(n_estimators=100, random_state=42)
run_window_model("RandomForest", model.fit, model.predict)
