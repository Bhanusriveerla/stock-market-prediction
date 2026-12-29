import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sklearn.svm import SVR
from common import run_window_model

model = SVR(kernel="rbf", C=100, gamma=0.1)
run_window_model("SVM", model.fit, model.predict)
