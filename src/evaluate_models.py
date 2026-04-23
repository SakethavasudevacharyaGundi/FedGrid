from __future__ import annotations

import copy
import csv
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from fl_shared import inverse_minmax, load_client_data, mae, to_non_negative


BASE_DIR = Path(__file__).resolve().parent.parent
CSV_DIR = BASE_DIR / "intermediate_csv"
PT_DIR = BASE_DIR / "models_pt"
OTHERS_DIR = BASE_DIR / "others"
HOUSE_IDS = (1, 2, 5)

LOOKBACK = 24
HORIZON = 6
INPUT_SIZE = 1
NUM_LAYERS = 1
HIDDEN_SIZE = 32
BATCH_SIZE = 4
VAL_RATIO = 0.2
MAX_EPOCHS = 50
EARLY_STOPPING_PATIENCE = 8
MIN_EPOCHS_BEFORE_STOP = 10
LEARNING_RATE = 1e-3
GRAD_CLIP_MAX_NORM = 1.0


class FlexibleGRUForecaster(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=INPUT_SIZE,
            hidden_size=hidden_size,
            num_layers=NUM_LAYERS,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_size, HORIZON)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sequence_output, _ = self.gru(x)
        return self.head(sequence_output[:, -1, :])


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def compute_metrics(y_true_actual: np.ndarray, y_pred_actual: np.ndarray) -> dict:
    return {
        "mae_gbp": mae(y_true_actual, y_pred_actual),
        "rmse_gbp": rmse(y_true_actual, y_pred_actual),
    }


def load_phase4_scalers() -> dict:
    scalers_path = OTHERS_DIR / "scalers.json"
    with scalers_path.open("r", encoding="utf-8") as handle:
        scalers = json.load(handle)
    if "phase4_forecast" not in scalers:
        raise KeyError("scalers.json missing phase4_forecast section")
    return scalers["phase4_forecast"]


def load_phase5_local_selection() -> dict:
    metrics_path = OTHERS_DIR / "phase5_local_baseline_metrics.json"
    with metrics_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_local_checkpoint(model_path: Path) -> FlexibleGRUForecaster:
    checkpoint = torch.load(model_path, map_location="cpu")
    hparams = checkpoint.get("hparams", {})
    hidden_size = int(hparams.get("hidden_size", HIDDEN_SIZE))

    model = FlexibleGRUForecaster(hidden_size=hidden_size)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def load_federated_checkpoint(model_path: Path) -> FlexibleGRUForecaster:
    checkpoint = torch.load(model_path, map_location="cpu")
    model = FlexibleGRUForecaster(hidden_size=HIDDEN_SIZE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def split_holdout_train_validation(
    x_train: np.ndarray,
    y_train: np.ndarray,
    val_ratio: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    split_idx = int(len(x_train) * (1.0 - val_ratio))
    if split_idx <= 0 or split_idx >= len(x_train):
        raise ValueError("Invalid train/validation split; adjust VAL_RATIO")

    return x_train[:split_idx], y_train[:split_idx], x_train[split_idx:], y_train[split_idx:]


def stack_pool(house_data: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    x_values = [entry[0] for entry in house_data]
    y_values = [entry[1] for entry in house_data]
    return np.concatenate(x_values, axis=0), np.concatenate(y_values, axis=0)


def train_centralized_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    seed: int,
    device: torch.device,
) -> FlexibleGRUForecaster:
    set_seed(seed)

    x_train_tensor = torch.from_numpy(x_train).unsqueeze(-1)
    y_train_tensor = torch.from_numpy(y_train)
    x_val_tensor = torch.from_numpy(x_val).unsqueeze(-1).to(device)
    y_val_tensor = torch.from_numpy(y_val).to(device)

    train_loader = DataLoader(
        TensorDataset(x_train_tensor, y_train_tensor),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    model = FlexibleGRUForecaster(hidden_size=HIDDEN_SIZE).to(device)

    criterion = nn.SmoothL1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3,
    )

    best_state: dict | None = None
    best_val_loss = float("inf")
    no_improve_epochs = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            prediction = model(xb)
            loss = criterion(prediction, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP_MAX_NORM)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_prediction_scaled = model(x_val_tensor)
            val_epoch_loss = float(criterion(val_prediction_scaled, y_val_tensor).item())

        scheduler.step(val_epoch_loss)

        if val_epoch_loss < best_val_loss:
            best_state = copy.deepcopy(model.state_dict())
            best_val_loss = val_epoch_loss
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1

        if epoch >= MIN_EPOCHS_BEFORE_STOP and no_improve_epochs >= EARLY_STOPPING_PATIENCE:
            break

    if best_state is None:
        raise RuntimeError("No best state captured during centralized training")

    model.load_state_dict(best_state)
    model.eval()
    return model


def evaluate_model_on_house(
    model: nn.Module,
    x_test: np.ndarray,
    y_test: np.ndarray,
    min_value: float,
    max_value: float,
    device: torch.device,
) -> tuple[dict, np.ndarray, np.ndarray]:
    model.eval()
    x_tensor = torch.from_numpy(x_test).unsqueeze(-1).to(device)

    with torch.no_grad():
        y_pred_scaled = model(x_tensor).cpu().numpy()

    y_pred_actual = to_non_negative(inverse_minmax(y_pred_scaled, min_value, max_value))
    y_true_actual = to_non_negative(inverse_minmax(y_test, min_value, max_value))

    return compute_metrics(y_true_actual, y_pred_actual), y_true_actual, y_pred_actual


def flatten_sequences(values: np.ndarray, limit: int = 20) -> np.ndarray:
    return values[:limit].reshape(-1)


def make_house_plot(
    house_id: int,
    actual: np.ndarray,
    local_pred: np.ndarray,
    federated_pred: np.ndarray,
    centralized_pred: np.ndarray,
    output_path: Path,
) -> None:
    plt.figure(figsize=(12, 6))
    plt.plot(actual, label="Actual", linewidth=2)
    plt.plot(local_pred, label="Local", alpha=0.85)
    plt.plot(federated_pred, label="Federated", alpha=0.85)
    plt.plot(centralized_pred, label="Centralized", alpha=0.85)
    plt.title(f"House {house_id} | First 20 Test Sequences")
    plt.xlabel("Forecast Points")
    plt.ylabel("Cost (GBP)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(42)

    phase4_scalers = load_phase4_scalers()
    phase5_selection = load_phase5_local_selection()

    federated_model = load_federated_checkpoint(PT_DIR / "forecast_global.pt").to(device)

    local_metrics_by_house: dict[int, dict] = {}
    federated_metrics_by_house: dict[int, dict] = {}
    centralized_metrics_by_house: dict[int, dict] = {}
    test_counts_by_house: dict[int, int] = {}
    local_predictions: dict[int, np.ndarray] = {}
    federated_predictions: dict[int, np.ndarray] = {}
    centralized_predictions: dict[int, np.ndarray] = {}
    actual_sequences: dict[int, np.ndarray] = {}

    pooled_train_inputs: list[tuple[np.ndarray, np.ndarray]] = []
    pooled_train_targets: list[tuple[np.ndarray, np.ndarray]] = []

    for house_id in HOUSE_IDS:
        scaler_key = f"house{house_id}"
        if scaler_key not in phase4_scalers:
            raise KeyError(f"Missing scaler info for {scaler_key}")

        x_train, y_train, x_test, y_test, _, _ = load_client_data(house_id)
        pooled_train_inputs.append((x_train, y_train))
        pooled_train_targets.append((x_train, y_train))

        min_value = float(phase4_scalers[scaler_key]["mains_cost_min"])
        max_value = float(phase4_scalers[scaler_key]["mains_cost_max"])

        house_entry = phase5_selection[f"house{house_id}"]
        local_model_path = PT_DIR / house_entry["selected_model_path"]
        local_model = load_local_checkpoint(local_model_path).to(device)
        local_metrics, y_true_actual, y_local_pred = evaluate_model_on_house(
            local_model,
            x_test,
            y_test,
            min_value,
            max_value,
            device,
        )
        federated_metrics, _, y_fed_pred = evaluate_model_on_house(
            federated_model,
            x_test,
            y_test,
            min_value,
            max_value,
            device,
        )

        local_metrics_by_house[house_id] = local_metrics
        federated_metrics_by_house[house_id] = federated_metrics
        test_counts_by_house[house_id] = int(len(x_test))
        actual_sequences[house_id] = y_true_actual
        local_predictions[house_id] = y_local_pred
        federated_predictions[house_id] = y_fed_pred

    x_pool = np.concatenate([entry[0] for entry in pooled_train_inputs], axis=0)
    y_pool = np.concatenate([entry[1] for entry in pooled_train_targets], axis=0)
    pool_perm = np.random.default_rng(42).permutation(len(x_pool))
    x_pool = x_pool[pool_perm]
    y_pool = y_pool[pool_perm]

    x_train_pool, y_train_pool, x_val_pool, y_val_pool = split_holdout_train_validation(
        x_pool,
        y_pool,
        VAL_RATIO,
    )

    centralized_model = train_centralized_model(
        x_train_pool,
        y_train_pool,
        x_val_pool,
        y_val_pool,
        seed=42,
        device=device,
    )

    for house_id in HOUSE_IDS:
        scaler_key = f"house{house_id}"
        min_value = float(phase4_scalers[scaler_key]["mains_cost_min"])
        max_value = float(phase4_scalers[scaler_key]["mains_cost_max"])
        x_train, y_train, x_test, y_test, _, _ = load_client_data(house_id)
        central_metrics, _, y_central_pred = evaluate_model_on_house(
            centralized_model,
            x_test,
            y_test,
            min_value,
            max_value,
            device,
        )
        centralized_metrics_by_house[house_id] = central_metrics
        centralized_predictions[house_id] = y_central_pred

    rows: list[dict[str, float | str | int]] = []
    for house_id in HOUSE_IDS:
        rows.append(
            {
                "House": f"House {house_id}",
                "Local MAE": local_metrics_by_house[house_id]["mae_gbp"],
                "Federated MAE": federated_metrics_by_house[house_id]["mae_gbp"],
                "Centralized MAE": centralized_metrics_by_house[house_id]["mae_gbp"],
                "Local RMSE": local_metrics_by_house[house_id]["rmse_gbp"],
                "Federated RMSE": federated_metrics_by_house[house_id]["rmse_gbp"],
                "Centralized RMSE": centralized_metrics_by_house[house_id]["rmse_gbp"],
            }
        )

    def mean_column(key: str) -> float:
        return float(np.mean([row[key] for row in rows]))

    rows.append(
        {
            "House": "Average",
            "Local MAE": mean_column("Local MAE"),
            "Federated MAE": mean_column("Federated MAE"),
            "Centralized MAE": mean_column("Centralized MAE"),
            "Local RMSE": mean_column("Local RMSE"),
            "Federated RMSE": mean_column("Federated RMSE"),
            "Centralized RMSE": mean_column("Centralized RMSE"),
        }
    )

    total_samples = float(sum(test_counts_by_house.values()))
    rows.append(
        {
            "House": "WeightedAverage",
            "Local MAE": float(sum(local_metrics_by_house[h]["mae_gbp"] * test_counts_by_house[h] for h in HOUSE_IDS) / total_samples),
            "Federated MAE": float(sum(federated_metrics_by_house[h]["mae_gbp"] * test_counts_by_house[h] for h in HOUSE_IDS) / total_samples),
            "Centralized MAE": float(sum(centralized_metrics_by_house[h]["mae_gbp"] * test_counts_by_house[h] for h in HOUSE_IDS) / total_samples),
            "Local RMSE": float(sum(local_metrics_by_house[h]["rmse_gbp"] * test_counts_by_house[h] for h in HOUSE_IDS) / total_samples),
            "Federated RMSE": float(sum(federated_metrics_by_house[h]["rmse_gbp"] * test_counts_by_house[h] for h in HOUSE_IDS) / total_samples),
            "Centralized RMSE": float(sum(centralized_metrics_by_house[h]["rmse_gbp"] * test_counts_by_house[h] for h in HOUSE_IDS) / total_samples),
        }
    )

    table_path = CSV_DIR / "evaluation_table.csv"
    with table_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "House",
                "Local MAE",
                "Federated MAE",
                "Centralized MAE",
                "Local RMSE",
                "Federated RMSE",
                "Centralized RMSE",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    for house_id in HOUSE_IDS:
        actual = flatten_sequences(actual_sequences[house_id], limit=20)
        local_pred = flatten_sequences(local_predictions[house_id], limit=20)
        federated_pred = flatten_sequences(federated_predictions[house_id], limit=20)
        centralized_pred = flatten_sequences(centralized_predictions[house_id], limit=20)
        plot_path = OTHERS_DIR / f"phase8_house{house_id}_comparison.png"
        make_house_plot(house_id, actual, local_pred, federated_pred, centralized_pred, plot_path)

    summary = {
        "local": {
            str(house_id): local_metrics_by_house[house_id]
            for house_id in HOUSE_IDS
        },
        "federated": {
            str(house_id): federated_metrics_by_house[house_id]
            for house_id in HOUSE_IDS
        },
        "centralized": {
            str(house_id): centralized_metrics_by_house[house_id]
            for house_id in HOUSE_IDS
        },
    }

    summary_path = OTHERS_DIR / "phase8_summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(f"Saved comparison table to {table_path.name}")
    print(f"Saved summary to {summary_path.name}")
    print("Generated per-house comparison plots for Phase 8")


if __name__ == "__main__":
    main()




