import os
from pathlib import Path


DEFAULT_BASE_DIR = Path(__file__).resolve().parent.parent / "server"
BASE_DIR = Path(os.getenv("BASE_DIR", str(DEFAULT_BASE_DIR))).resolve()
UPLOAD_DIR = str(BASE_DIR / "uploaded_files")
MODEL_DIR = str(BASE_DIR / "model")
IMAGE_DIR = str(BASE_DIR / "view-model-architecture")
MODEL_IMG_DIR = str(BASE_DIR / "model-images")

DEFAULT_DATASET_DIR = BASE_DIR / "uploaded_files" / "demand-forecasting-kernels-only"
DATA_PATH = str(DEFAULT_DATASET_DIR / "train.csv")
TEST_DATA_PATH = str(DEFAULT_DATASET_DIR / "test.csv")

MODEL_SAVE_PATH = str(Path(MODEL_DIR) / "result" / "demand_lstm_model.keras")
SCALER_SAVE_PATH = str(Path(MODEL_DIR) / "result" / "demand_scaler.pkl")
METADATA_PATH = str(Path(MODEL_DIR) / "result" / "demand_metadata.json")
MODEL_PLOT_PATH = str(Path(IMAGE_DIR) / "demand_forecast.png")
MODEL_SHAPES_PLOT_PATH = str(Path(IMAGE_DIR) / "aiops_monitor.png")
PREDICTION_PLOT_PATH = MODEL_PLOT_PATH
