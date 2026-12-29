import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tensorflow.keras.layers import LSTM, Dropout
from common import run_keras

run_keras("LSTM", [LSTM(50, return_sequences=True), Dropout(0.2), LSTM(50), Dropout(0.2)])
