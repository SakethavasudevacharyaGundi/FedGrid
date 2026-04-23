from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
CSV_DIR = BASE_DIR / "intermediate_csv"
PT_DIR = BASE_DIR / "models_pt"
OTHERS_DIR = BASE_DIR / "others"
HOUSE_IDS = (1, 2, 5)

LOOKBACK = 24
HORIZON = 6
RAW_SPLIT_RATIO = 0.8


def load_house_cost_csv(house_id: int) -> pd.DataFrame:
    csv_path = CSV_DIR / f"house{house_id}_cost.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing input file: {csv_path}")

    frame = pd.read_csv(csv_path, parse_dates=["time"])
    required_columns = {"time", "mains_cost", "fridge_cost"}
    if not required_columns.issubset(frame.columns):
        raise ValueError(f"house{house_id}_cost.csv missing columns: {required_columns}")

    return frame


def split_raw_series(values: np.ndarray, split_ratio: float) -> tuple[np.ndarray, int]:
    split_idx = int(len(values) * split_ratio)
    if split_idx <= 0 or split_idx >= len(values):
        raise ValueError("Invalid raw split; adjust RAW_SPLIT_RATIO")

    return values[:split_idx], split_idx


def fit_train_min_max(train_values: np.ndarray) -> tuple[float, float]:
    return float(train_values.min()), float(train_values.max())


def scale_values(values: np.ndarray, min_value: float, max_value: float) -> np.ndarray:
    denominator = max_value - min_value
    if abs(denominator) < 1e-12:
        return np.zeros_like(values, dtype=np.float32)

    scaled = (values - min_value) / denominator
    return scaled.astype(np.float32)


def create_sequences(series: np.ndarray, lookback: int, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    total_length = lookback + horizon
    n_sequences = len(series) - total_length + 1
    if n_sequences <= 0:
        raise ValueError("Not enough rows to create forecast sequences")

    x = np.stack([series[i : i + lookback] for i in range(n_sequences)], axis=0)
    y = np.stack([series[i + lookback : i + total_length] for i in range(n_sequences)], axis=0)
    return x.astype(np.float32), y.astype(np.float32)


def create_test_sequences_practical(
    scaled_full: np.ndarray,
    split_idx: int,
    lookback: int,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray]:
    x_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []

    # Practical forecasting mode: test targets are post-split.
    # Inputs may include pre-split history for context.
    first_target_start = split_idx
    last_target_start = len(scaled_full) - horizon

    for target_start in range(first_target_start, last_target_start + 1):
        input_start = target_start - lookback
        if input_start < 0:
            continue

        input_end = target_start
        target_end = target_start + horizon

        x_list.append(scaled_full[input_start:input_end])
        y_list.append(scaled_full[target_start:target_end])

    if not x_list:
        raise ValueError("Not enough rows to create practical-mode test sequences")

    return np.stack(x_list, axis=0).astype(np.float32), np.stack(y_list, axis=0).astype(np.float32)


def save_forecast_dataset(house_id: int, x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, y_test: np.ndarray) -> Path:
    output_path = OTHERS_DIR / f"forecast_house{house_id}.npz"
    np.savez_compressed(
        output_path,
        X_train=x_train,
        y_train=y_train,
        X_test=x_test,
        y_test=y_test,
    )
    return output_path


def main() -> None:
    scalers: dict[str, dict[str, float]] = {}

    for house_id in HOUSE_IDS:
        frame = load_house_cost_csv(house_id)
        mains_cost = frame["mains_cost"].to_numpy(dtype=np.float32)

        if frame.isna().any().any():
            raise ValueError(f"house_{house_id} contains NaN values")
        if (mains_cost < 0).any():
            raise ValueError(f"house_{house_id} contains negative mains_cost values")

        train_raw, split_idx = split_raw_series(mains_cost, RAW_SPLIT_RATIO)
        min_value, max_value = fit_train_min_max(train_raw)

        scaled_train = scale_values(train_raw, min_value, max_value)
        scaled_full = scale_values(mains_cost, min_value, max_value)

        x_train, y_train = create_sequences(scaled_train, LOOKBACK, HORIZON)
        x_test, y_test = create_test_sequences_practical(scaled_full, split_idx, LOOKBACK, HORIZON)

        if (x_train < 0).any() or (x_train > 1).any():
            raise ValueError(f"house_{house_id} train X outside [0, 1]")
        if (y_train < 0).any() or (y_train > 1).any():
            raise ValueError(f"house_{house_id} train y outside [0, 1]")

        # In practical forecasting mode, post-split values can move outside
        # the train-fitted min-max range, so test values may be <0 or >1.
        if not np.isfinite(x_test).all() or not np.isfinite(y_test).all():
            raise ValueError(f"house_{house_id} test sequences contain non-finite values")

        output_path = save_forecast_dataset(house_id, x_train, y_train, x_test, y_test)

        scalers[f"house{house_id}"] = {
            "mains_cost_min": min_value,
            "mains_cost_max": max_value,
            "lookback": LOOKBACK,
            "horizon": HORIZON,
            "raw_split_index": split_idx,
            "scaler_fit_rows": int(len(train_raw)),
            "train_sequence_count": int(len(x_train)),
            "test_sequence_count": int(len(x_test)),
            "split_mode": "practical",
            "test_targets_start_at_or_after_raw_split": True,
            "test_input_may_include_presplit_context": True,
            "train_targets_end_before_raw_split": True,
        }

        print(
            f"Saved {output_path.name}: X_train={x_train.shape}, y_train={y_train.shape}, "
            f"X_test={x_test.shape}, y_test={y_test.shape}, "
            f"mains_cost min/max=({min_value:.6f}, {max_value:.6f}), raw_split={split_idx}"
        )

    scalers_path = OTHERS_DIR / "scalers.json"
    if scalers_path.exists():
        with scalers_path.open("r", encoding="utf-8") as handle:
            existing = json.load(handle)
    else:
        existing = {}

    existing["phase4_forecast"] = scalers

    with scalers_path.open("w", encoding="utf-8") as handle:
        json.dump(existing, handle, indent=2)

    print(f"Updated {scalers_path.name} with forecast scalers")


if __name__ == "__main__":
    main()


