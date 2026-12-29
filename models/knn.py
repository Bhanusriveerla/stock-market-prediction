import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sklearn.neighbors import KNeighborsRegressor
from common import run_window_model

model = KNeighborsRegressor(n_neighbors=5)
run_window_model("KNN", model.fit, model.predict)
