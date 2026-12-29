import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xgboost import XGBRegressor
from common import run_window_model

model = XGBRegressor(n_estimators=100, random_state=42)
run_window_model("XGBoost", model.fit, model.predict)
