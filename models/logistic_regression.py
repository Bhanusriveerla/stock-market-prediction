import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common import direction_data, run_classifier

run_classifier("LogisticRegression",
               make_pipeline(StandardScaler(), LogisticRegression()), *direction_data())
