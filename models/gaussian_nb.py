import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sklearn.naive_bayes import GaussianNB
from common import direction_data, run_classifier

run_classifier("GaussianNB", GaussianNB(), *direction_data())
