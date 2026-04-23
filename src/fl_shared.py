from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


BASE_DIR = Path(__file__).resolve().parent.parent
CSV_DIR = BASE_DIR / "intermediate_csv"
PT_DIR = BASE_DIR / "models_pt"
OTHERS_DIR = BASE_DIR / "others"

LOOKBACK = 24
HORIZON = 6
INPUT_SIZE = 1
HIDDEN_SIZE = 32
NUM_LAYERS = 1

LOCAL_BATCH_SIZE = 4
LOCAL_LR = 1e-3


class GRUForecaster(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=INPUT_SIZE,
            hidden_size=HIDDEN_SIZE,
            num_layers=NUM_LAYERS,
            batch_first=True,
        )
        self.head = nn.Linear(HIDDEN_SIZE, HORIZON)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sequence_output, _ = self.gru(x)
        return self.head(sequence_output[:, -1, :])


def get_parameters(model: nn.Module) -> list[np.ndarray]:
    return [value.detach().cpu().numpy() for _, value in model.state_dict().items()]


def set_parameters(model: nn.Module, parameters: list[np.ndarray]) -> None:
    state_dict = model.state_dict()
    keys = list(state_dict.keys())
    if len(parameters) != len(keys):
        raise ValueError("Parameter count mismatch while setting model weights")

    mapped = {
        key: torch.tensor(array, dtype=state_dict[key].dtype)
        for key, array in zip(keys, parameters)
    }
    model.load_state_dict(mapped, strict=True)


def to_non_negative(values: np.ndarray) -> np.ndarray:
    return np.clip(values, a_min=0.0, a_max=None)


def inverse_minmax(values_scaled: np.ndarray, min_value: float, max_value: float) -> np.ndarray:
    return values_scaled * (max_value - min_value) + min_value


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def load_client_data(house_id: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    dataset_path = OTHERS_DIR / f"forecast_house{house_id}.npz"
    if not dataset_path.exists():
        raise FileNotFoundError(f"Missing dataset file: {dataset_path}")

    data = np.load(dataset_path)
    x_train = data["X_train"].astype(np.float32)
    y_train = data["y_train"].astype(np.float32)
    x_test = data["X_test"].astype(np.float32)
    y_test = data["y_test"].astype(np.float32)

    scalers_path = OTHERS_DIR / "scalers.json"
    if not scalers_path.exists():
        raise FileNotFoundError(f"Missing scaler file: {scalers_path}")

    with scalers_path.open("r", encoding="utf-8") as handle:
        scalers = json.load(handle)

    key = f"house{house_id}"
    if "phase4_forecast" not in scalers or key not in scalers["phase4_forecast"]:
        raise KeyError(f"Missing phase4_forecast scaler for {key}")

    scaler_info = scalers["phase4_forecast"][key]
    min_value = float(scaler_info["mains_cost_min"])
    max_value = float(scaler_info["mains_cost_max"])
    return x_train, y_train, x_test, y_test, min_value, max_value


def train_one_local_epoch(
    model: nn.Module,
    x_train: np.ndarray,
    y_train: np.ndarray,
    device: torch.device,
) -> float:
    model.train()
    criterion = nn.SmoothL1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LOCAL_LR)

    x_tensor = torch.from_numpy(x_train).unsqueeze(-1)
    y_tensor = torch.from_numpy(y_train)
    loader = DataLoader(
        TensorDataset(x_tensor, y_tensor),
        batch_size=LOCAL_BATCH_SIZE,
        shuffle=True,
    )

    running_loss = 0.0
    total = 0
    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)

        optimizer.zero_grad()
        prediction = model(xb)
        loss = criterion(prediction, yb)
        loss.backward()
        optimizer.step()

        batch_size = xb.size(0)
        running_loss += float(loss.item()) * batch_size
        total += batch_size

    return running_loss / max(total, 1)


def evaluate_local(
    model: nn.Module,
    x_test: np.ndarray,
    y_test: np.ndarray,
    min_value: float,
    max_value: float,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    criterion = nn.SmoothL1Loss()

    x_tensor = torch.from_numpy(x_test).unsqueeze(-1).to(device)
    y_tensor = torch.from_numpy(y_test).to(device)

    with torch.no_grad():
        prediction_scaled = model(x_tensor)
        loss = float(criterion(prediction_scaled, y_tensor).item())

    y_pred_scaled = prediction_scaled.detach().cpu().numpy()
    y_true_scaled = y_test

    y_pred_actual = to_non_negative(inverse_minmax(y_pred_scaled, min_value, max_value))
    y_true_actual = to_non_negative(inverse_minmax(y_true_scaled, min_value, max_value))
    mae_gbp = mae(y_true_actual, y_pred_actual)
    return loss, mae_gbp


