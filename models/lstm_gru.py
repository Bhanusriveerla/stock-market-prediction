import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tensorflow.keras.layers import GRU, LSTM
from common import run_keras

run_keras("LSTM_GRU", [LSTM(50, return_sequences=True), GRU(50)])
