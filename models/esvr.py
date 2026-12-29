import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectFromModel
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVR
from common import run_window_model

# Enhanced SVR: Random Forest picks the 10 most useful lags, then RBF SVR.
forest = RandomForestRegressor(n_estimators=100, random_state=42)
model = make_pipeline(SelectFromModel(forest, max_features=10, threshold=-float("inf")),
                      SVR(kernel="rbf"))
run_window_model("E_SVR", model.fit, model.predict)
