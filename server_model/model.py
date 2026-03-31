import json
import math
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from keras.callbacks import EarlyStopping, ReduceLROnPlateau
from keras.layers import LSTM, Dense, Dropout, Input
from keras.models import Sequential, load_model
from keras.optimizers import Adam
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler

try:
    from config import METADATA_PATH, MODEL_PLOT_PATH, MODEL_SAVE_PATH, SCALER_SAVE_PATH
except ModuleNotFoundError:
    from ..config import METADATA_PATH, MODEL_PLOT_PATH, MODEL_SAVE_PATH, SCALER_SAVE_PATH


LOOKBACK = 42
VALIDATION_DAYS = 90
TRAIN_STRIDE = 5
EPOCHS = 12
BATCH_SIZE = 128
FEATURE_COLUMNS = [
    "sales_scaled",
    "day_sin",
    "day_cos",
    "month_sin",
    "month_cos",
    "store_norm",
    "item_norm",
    "discount_rate",
    "event_flag",
]


def validate_dataset(dataset: pd.DataFrame) -> pd.DataFrame:
    required_columns = {"date", "store", "item", "sales"}
    missing = required_columns.difference(dataset.columns)
    if missing:
        raise ValueError(f"CSV must contain columns: {', '.join(sorted(required_columns))}")

    frame = dataset.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame["sales"] = pd.to_numeric(frame["sales"], errors="coerce")
    frame = frame.dropna(subset=["date", "store", "item", "sales"])
    frame["store"] = frame["store"].astype(int)
    frame["item"] = frame["item"].astype(int)

    if "discount_rate" not in frame.columns:
        frame["discount_rate"] = 0.0
    if "event_flag" not in frame.columns:
        frame["event_flag"] = 0

    frame["discount_rate"] = pd.to_numeric(frame["discount_rate"], errors="coerce").fillna(0.0)
    frame["discount_rate"] = frame["discount_rate"].clip(lower=0.0, upper=1.0)
    frame["event_flag"] = pd.to_numeric(frame["event_flag"], errors="coerce").fillna(0)
    frame["event_flag"] = (frame["event_flag"] > 0).astype(np.float32)

    frame = frame.sort_values(["store", "item", "date"]).reset_index(drop=True)
    return frame


def build_feature_frame(dataset: pd.DataFrame) -> pd.DataFrame:
    frame = validate_dataset(dataset)
    frame["day_of_week"] = frame["date"].dt.dayofweek
    frame["month"] = frame["date"].dt.month
    frame["day_sin"] = np.sin(2 * np.pi * frame["day_of_week"] / 7)
    frame["day_cos"] = np.cos(2 * np.pi * frame["day_of_week"] / 7)
    frame["month_sin"] = np.sin(2 * np.pi * frame["month"] / 12)
    frame["month_cos"] = np.cos(2 * np.pi * frame["month"] / 12)
    frame["store_norm"] = frame["store"] / frame["store"].max()
    frame["item_norm"] = frame["item"] / frame["item"].max()
    return frame


def get_split_date(frame: pd.DataFrame) -> pd.Timestamp:
    return frame["date"].max() - pd.Timedelta(days=VALIDATION_DAYS - 1)


def fit_scaler(frame: pd.DataFrame) -> MinMaxScaler:
    split_date = get_split_date(frame)
    train_sales = frame.loc[frame["date"] < split_date, ["sales"]]
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(train_sales)
    return scaler


def apply_scaler(frame: pd.DataFrame, scaler: MinMaxScaler) -> pd.DataFrame:
    scaled = frame.copy()
    scaled["sales_scaled"] = scaler.transform(scaled[["sales"]]).astype(np.float32)
    return scaled


def build_sequence_arrays(frame: pd.DataFrame, split_date: pd.Timestamp):
    train_X, train_y = [], []
    valid_X, valid_y = [], []
    valid_rows = []

    for (store, item), group in frame.groupby(["store", "item"], sort=False):
        group = group.sort_values("date").reset_index(drop=True)
        features = group[FEATURE_COLUMNS].values.astype(np.float32)
        targets = group["sales_scaled"].values.astype(np.float32)
        raw_sales = group["sales"].values.astype(np.float32)
        dates = group["date"]

        for idx in range(LOOKBACK, len(group)):
            target_date = dates.iloc[idx]
            sequence = features[idx - LOOKBACK:idx]
            target_value = targets[idx]

            if target_date < split_date:
                if ((idx - LOOKBACK) % TRAIN_STRIDE) == 0:
                    train_X.append(sequence)
                    train_y.append(target_value)
            else:
                valid_X.append(sequence)
                valid_y.append(target_value)
                valid_rows.append(
                    {
                        "date": target_date,
                        "store": int(store),
                        "item": int(item),
                        "actual": float(raw_sales[idx]),
                    }
                )

    if not train_X or not valid_X:
        raise ValueError("Unable to build train/validation sequences from the uploaded dataset.")

    return (
        np.array(train_X, dtype=np.float32),
        np.array(train_y, dtype=np.float32),
        np.array(valid_X, dtype=np.float32),
        np.array(valid_y, dtype=np.float32),
        pd.DataFrame(valid_rows),
    )


def build_lstm_model(input_shape):
    model = Sequential(
        [
            Input(shape=input_shape),
            LSTM(64, return_sequences=True),
            Dropout(0.15),
            LSTM(32),
            Dropout(0.1),
            Dense(1),
        ]
    )
    model.compile(optimizer=Adam(learning_rate=1e-3), loss="huber")
    return model


def compute_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    rmse = math.sqrt(mean_squared_error(actual, predicted))
    mae = mean_absolute_error(actual, predicted)
    safe_actual = np.where(actual == 0, 1, actual)
    mape = float(np.mean(np.abs((actual - predicted) / safe_actual)) * 100)
    return {
        "rmse": round(float(rmse), 4),
        "mae": round(float(mae), 4),
        "mape": round(mape, 4),
    }


def prepare_prediction_frame(dataset: pd.DataFrame, scaler: MinMaxScaler):
    feature_frame = apply_scaler(build_feature_frame(dataset), scaler)
    split_date = get_split_date(feature_frame)
    _, _, valid_X, valid_y, valid_rows = build_sequence_arrays(feature_frame, split_date)
    return feature_frame, valid_X, valid_y, valid_rows


def save_artifacts(model, scaler: MinMaxScaler, metadata: dict):
    Path(MODEL_SAVE_PATH).parent.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_SAVE_PATH)
    joblib.dump(scaler, SCALER_SAVE_PATH)
    Path(METADATA_PATH).write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def train_and_save(dataset: pd.DataFrame):
    feature_frame = build_feature_frame(dataset)
    scaler = fit_scaler(feature_frame)
    feature_frame = apply_scaler(feature_frame, scaler)
    split_date = get_split_date(feature_frame)
    train_X, train_y, valid_X, valid_y, valid_rows = build_sequence_arrays(feature_frame, split_date)

    model = build_lstm_model((LOOKBACK, len(FEATURE_COLUMNS)))
    model.fit(
        train_X,
        train_y,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=(valid_X, valid_y),
        callbacks=[
            EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
            ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5),
        ],
        verbose=0,
    )

    valid_pred_scaled = model.predict(valid_X, verbose=0)
    valid_pred = scaler.inverse_transform(valid_pred_scaled).flatten()
    valid_actual = scaler.inverse_transform(valid_y.reshape(-1, 1)).flatten()

    prediction_frame = valid_rows.copy()
    prediction_frame["predicted"] = valid_pred
    prediction_frame["abs_error"] = np.abs(prediction_frame["actual"] - prediction_frame["predicted"])
    metrics = compute_metrics(valid_actual, valid_pred)

    metadata = {
        "lookback": LOOKBACK,
        "validation_days": VALIDATION_DAYS,
        "train_stride": TRAIN_STRIDE,
        "feature_columns": FEATURE_COLUMNS,
        "split_date": split_date.strftime("%Y-%m-%d"),
        "baseline_rmse": metrics["rmse"],
        "baseline_mae": metrics["mae"],
        "baseline_mape": metrics["mape"],
        "train_sequences": int(len(train_X)),
        "validation_sequences": int(len(valid_X)),
        "train_start": feature_frame["date"].min().strftime("%Y-%m-%d"),
        "train_end": feature_frame["date"].max().strftime("%Y-%m-%d"),
    }
    save_artifacts(model, scaler, metadata)
    return model, scaler, metrics, prediction_frame, metadata


def load_artifacts():
    if not Path(MODEL_SAVE_PATH).exists() or not Path(SCALER_SAVE_PATH).exists() or not Path(METADATA_PATH).exists():
        raise FileNotFoundError("Model artifacts are missing. Train the model first.")
    model = load_model(MODEL_SAVE_PATH)
    scaler = joblib.load(SCALER_SAVE_PATH)
    metadata = json.loads(Path(METADATA_PATH).read_text(encoding="utf-8"))
    return model, scaler, metadata


def artifacts_match_current_features(metadata: dict) -> bool:
    return metadata.get("feature_columns") == FEATURE_COLUMNS


def forecast_validation(dataset: pd.DataFrame, retrain: bool = False):
    if retrain or not Path(MODEL_SAVE_PATH).exists():
        model, scaler, _, prediction_frame, metadata = train_and_save(dataset)
    else:
        model, scaler, metadata = load_artifacts()
        if not artifacts_match_current_features(metadata):
            model, scaler, _, prediction_frame, metadata = train_and_save(dataset)
        else:
            _, valid_X, valid_y, valid_rows = prepare_prediction_frame(dataset, scaler)
            valid_pred_scaled = model.predict(valid_X, verbose=0)
            valid_pred = scaler.inverse_transform(valid_pred_scaled).flatten()
            valid_actual = scaler.inverse_transform(valid_y.reshape(-1, 1)).flatten()

            prediction_frame = valid_rows.copy()
            prediction_frame["predicted"] = valid_pred
            prediction_frame["abs_error"] = np.abs(prediction_frame["actual"] - prediction_frame["predicted"])

    metrics = compute_metrics(prediction_frame["actual"].values, prediction_frame["predicted"].values)
    return prediction_frame, metrics, metadata


def plot_forecast(prediction_frame: pd.DataFrame) -> str:
    output_path = Path(MODEL_PLOT_PATH)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    daily = (
        prediction_frame.groupby("date", as_index=False)[["actual", "predicted"]]
        .sum()
        .sort_values("date")
    )
    daily["gap"] = daily["predicted"] - daily["actual"]
    daily["week_start"] = daily["date"] - pd.to_timedelta(daily["date"].dt.dayofweek, unit="D")
    weekly = (
        daily.groupby("week_start", as_index=False)[["actual", "predicted"]]
        .sum()
        .sort_values("week_start")
    )

    fig, axes = plt.subplots(2, 1, figsize=(13, 8), gridspec_kw={"height_ratios": [2.3, 1.2]})

    axes[0].plot(daily["date"], daily["actual"], color="#0f62fe", linewidth=2.4, label="Actual Sales")
    axes[0].plot(daily["date"], daily["predicted"], color="#14b8a6", linewidth=2.2, label="Forecast Sales")
    axes[0].fill_between(
        daily["date"],
        daily["actual"],
        daily["predicted"],
        where=daily["predicted"] >= daily["actual"],
        color="#f59e0b",
        alpha=0.18,
        label="Over Forecast Zone",
    )
    axes[0].fill_between(
        daily["date"],
        daily["actual"],
        daily["predicted"],
        where=daily["predicted"] < daily["actual"],
        color="#ef4444",
        alpha=0.14,
        label="Under Forecast Zone",
    )
    axes[0].set_title("Actual vs Forecast Sales", fontsize=16)
    axes[0].set_ylabel("Daily Sales")
    axes[0].grid(alpha=0.18)
    axes[0].legend(loc="upper left", ncol=2)

    colors = ["#16a34a" if row.actual >= row.predicted else "#f97316" for row in weekly.itertuples()]
    axes[1].bar(weekly["week_start"], weekly["actual"], width=5, color="#dbeafe", label="Weekly Actual")
    axes[1].plot(weekly["week_start"], weekly["predicted"], color="#1d4ed8", linewidth=2.2, marker="o", label="Weekly Forecast")
    axes[1].bar(
        weekly["week_start"],
        weekly["actual"] - weekly["predicted"],
        width=3.5,
        color=colors,
        alpha=0.5,
        label="Forecast Gap",
    )
    axes[1].set_title("Weekly Sales Trend and Gap", fontsize=14)
    axes[1].set_ylabel("Weekly Sales")
    axes[1].grid(alpha=0.18)
    axes[1].legend(loc="upper left", ncol=3, fontsize=9)

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return str(output_path)


def process(dataset: pd.DataFrame, retrain: bool = False):
    prediction_frame, metrics, metadata = forecast_validation(dataset, retrain=retrain)
    plot_path = plot_forecast(prediction_frame)
    return plot_path, metrics, prediction_frame, metadata
