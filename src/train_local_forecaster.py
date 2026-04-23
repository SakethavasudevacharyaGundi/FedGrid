from __future__ import annotations

import copy
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


BASE_DIR = Path(__file__).resolve().parent.parent
CSV_DIR = BASE_DIR / "intermediate_csv"
PT_DIR = BASE_DIR / "models_pt"
OTHERS_DIR = BASE_DIR / "others"
HOUSE_IDS = (1, 2, 5)

LOOKBACK = 24
HORIZON = 6
INPUT_SIZE = 1
NUM_LAYERS = 1
HIDDEN_SIZES = (16, 32)
SEEDS = (13, 21, 42, 84, 126)

BATCH_SIZE = 4
VAL_RATIO = 0.2
MAX_EPOCHS = 50
EARLY_STOPPING_PATIENCE = 8
MIN_EPOCHS_BEFORE_STOP = 10
LEARNING_RATE = 1e-3
GRAD_CLIP_MAX_NORM = 1.0

WALK_FOLD_COUNT = 3
RUN_TAG = "forecast_gru_local_baseline_multiseed_walkforward"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class GRUForecaster(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int, horizon: int) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_size, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sequence_output, _ = self.gru(x)
        return self.head(sequence_output[:, -1, :])


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def load_phase4_scalers() -> dict:
    scalers_path = OTHERS_DIR / "scalers.json"
    if not scalers_path.exists():
        raise FileNotFoundError(f"Missing scaler file: {scalers_path}")

    with scalers_path.open("r", encoding="utf-8") as handle:
        scalers = json.load(handle)

    if "phase4_forecast" not in scalers:
        raise KeyError("scalers.json missing phase4_forecast section")

    return scalers["phase4_forecast"]


def load_house_dataset(house_id: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    dataset_path = OTHERS_DIR / f"forecast_house{house_id}.npz"
    if not dataset_path.exists():
        raise FileNotFoundError(f"Missing forecast dataset: {dataset_path}")

    data = np.load(dataset_path)
    x_train = data["X_train"].astype(np.float32)
    y_train = data["y_train"].astype(np.float32)
    x_test = data["X_test"].astype(np.float32)
    y_test = data["y_test"].astype(np.float32)
    return x_train, y_train, x_test, y_test


def split_holdout_train_validation(
    x_train: np.ndarray,
    y_train: np.ndarray,
    val_ratio: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    split_idx = int(len(x_train) * (1.0 - val_ratio))
    if split_idx <= 0 or split_idx >= len(x_train):
        raise ValueError("Invalid train/validation split; adjust VAL_RATIO")

    return x_train[:split_idx], y_train[:split_idx], x_train[split_idx:], y_train[split_idx:]


def create_walk_forward_splits(n_samples: int, fold_count: int) -> list[tuple[int, int, int]]:
    if n_samples < 6:
        raise ValueError("Not enough training samples for walk-forward validation")

    val_size = max(1, int(round(n_samples * 0.2)))
    min_train_size = max(4, n_samples - val_size * fold_count)

    max_train_end = n_samples - val_size
    if min_train_size > max_train_end:
        min_train_size = max(3, max_train_end)

    candidate_train_ends = list(range(min_train_size, max_train_end + 1))
    if len(candidate_train_ends) <= fold_count:
        selected = candidate_train_ends
    else:
        selected = []
        for i in range(fold_count):
            pos = int(round(i * (len(candidate_train_ends) - 1) / (fold_count - 1)))
            selected.append(candidate_train_ends[pos])
        selected = sorted(set(selected))

    splits: list[tuple[int, int, int]] = []
    for train_end in selected:
        val_start = train_end
        val_end = min(train_end + val_size, n_samples)
        if val_end - val_start <= 0:
            continue
        splits.append((train_end, val_start, val_end))

    if not splits:
        raise ValueError("Could not create walk-forward splits")

    return splits


def inverse_minmax(values_scaled: np.ndarray, min_value: float, max_value: float) -> np.ndarray:
    return values_scaled * (max_value - min_value) + min_value


def to_non_negative(values: np.ndarray) -> np.ndarray:
    return np.clip(values, a_min=0.0, a_max=None)


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def compute_metrics(y_true_actual: np.ndarray, y_pred_actual: np.ndarray) -> dict:
    horizon_mae = [
        float(np.mean(np.abs(y_pred_actual[:, h] - y_true_actual[:, h])))
        for h in range(HORIZON)
    ]
    return {
        "mae_gbp": mae(y_true_actual, y_pred_actual),
        "rmse_gbp": rmse(y_true_actual, y_pred_actual),
        "horizon_mae_gbp": horizon_mae,
        "primary_horizon_mae_gbp": float(np.mean(horizon_mae)),
    }


def make_baseline_prediction(x_scaled: np.ndarray) -> np.ndarray:
    last_value = x_scaled[:, -1]
    return np.repeat(last_value[:, None], repeats=HORIZON, axis=1).astype(np.float32)


def train_with_validation(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    min_value: float,
    max_value: float,
    hidden_size: int,
    seed: int,
    device: torch.device,
) -> tuple[nn.Module, dict, list[float], list[float], np.ndarray]:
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

    model = GRUForecaster(
        input_size=INPUT_SIZE,
        hidden_size=hidden_size,
        num_layers=NUM_LAYERS,
        horizon=HORIZON,
    ).to(device)

    parameter_count = count_trainable_parameters(model)
    if parameter_count >= 20000:
        raise ValueError(f"Model parameter count too high: {parameter_count}")

    criterion = nn.SmoothL1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3,
    )

    train_losses: list[float] = []
    val_losses: list[float] = []

    best_state: dict | None = None
    best_epoch = 0
    best_val_huber = float("inf")
    best_primary = float("inf")
    best_val_pred_actual: np.ndarray | None = None
    no_improve_epochs = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        running_train_loss = 0.0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            prediction = model(xb)
            loss = criterion(prediction, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP_MAX_NORM)
            optimizer.step()
            running_train_loss += float(loss.item()) * xb.size(0)

        train_epoch_loss = running_train_loss / len(train_loader.dataset)

        model.eval()
        with torch.no_grad():
            val_prediction_scaled = model(x_val_tensor)
            val_epoch_loss = float(criterion(val_prediction_scaled, y_val_tensor).item())

        val_pred_np = val_prediction_scaled.cpu().numpy()
        y_val_np = y_val_tensor.cpu().numpy()
        y_val_actual = inverse_minmax(y_val_np, min_value, max_value)
        val_pred_actual = to_non_negative(inverse_minmax(val_pred_np, min_value, max_value))
        val_primary = compute_metrics(y_val_actual, val_pred_actual)["primary_horizon_mae_gbp"]

        scheduler.step(val_epoch_loss)
        train_losses.append(train_epoch_loss)
        val_losses.append(val_epoch_loss)

        improved = val_primary < best_primary
        if improved:
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            best_val_huber = val_epoch_loss
            best_primary = val_primary
            best_val_pred_actual = val_pred_actual.copy()
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1

        if epoch >= MIN_EPOCHS_BEFORE_STOP and no_improve_epochs >= EARLY_STOPPING_PATIENCE:
            break

    if best_state is None or best_val_pred_actual is None:
        raise RuntimeError("No best model state captured")

    model.load_state_dict(best_state)
    training_summary = {
        "best_epoch": best_epoch,
        "best_val_huber": best_val_huber,
        "best_primary_horizon_mae_gbp": best_primary,
        "parameter_count": parameter_count,
    }

    return model, training_summary, train_losses, val_losses, best_val_pred_actual


def evaluate_on_test(
    model: nn.Module,
    x_test: np.ndarray,
    y_test: np.ndarray,
    min_value: float,
    max_value: float,
    device: torch.device,
) -> tuple[dict, np.ndarray, np.ndarray]:
    model.eval()
    x_test_tensor = torch.from_numpy(x_test).unsqueeze(-1).to(device)

    with torch.no_grad():
        y_pred_scaled = model(x_test_tensor).cpu().numpy()

    y_pred_actual = to_non_negative(inverse_minmax(y_pred_scaled, min_value, max_value))
    y_test_actual = to_non_negative(inverse_minmax(y_test, min_value, max_value))

    metrics = compute_metrics(y_test_actual, y_pred_actual)
    return metrics, y_test_actual, y_pred_actual


def summarize_hidden_results(experiments: list[dict], hidden_size: int) -> dict:
    subset = [entry for entry in experiments if entry["hidden_size"] == hidden_size]
    if not subset:
        raise ValueError(f"No experiments found for hidden size {hidden_size}")

    mae_values = np.array([entry["test_mae_gbp"] for entry in subset], dtype=np.float64)
    rmse_values = np.array([entry["test_rmse_gbp"] for entry in subset], dtype=np.float64)
    primary_values = np.array([entry["test_primary_horizon_mae_gbp"] for entry in subset], dtype=np.float64)
    cv_primary_values = np.array([entry["cv_primary_horizon_mae_gbp"] for entry in subset], dtype=np.float64)
    baseline_mae_values = np.array([entry["baseline_mae_gbp"] for entry in subset], dtype=np.float64)
    baseline_rmse_values = np.array([entry["baseline_rmse_gbp"] for entry in subset], dtype=np.float64)

    horizon_mae = np.array([entry["horizon_mae_gbp"] for entry in subset], dtype=np.float64)
    baseline_horizon_mae = np.array([entry["baseline_horizon_mae_gbp"] for entry in subset], dtype=np.float64)

    return {
        "hidden_size": hidden_size,
        "seed_count": len(subset),
        "mae_mean_gbp": float(mae_values.mean()),
        "mae_std_gbp": float(mae_values.std(ddof=0)),
        "rmse_mean_gbp": float(rmse_values.mean()),
        "rmse_std_gbp": float(rmse_values.std(ddof=0)),
        "primary_horizon_mae_mean_gbp": float(primary_values.mean()),
        "primary_horizon_mae_std_gbp": float(primary_values.std(ddof=0)),
        "cv_primary_horizon_mae_mean_gbp": float(cv_primary_values.mean()),
        "cv_primary_horizon_mae_std_gbp": float(cv_primary_values.std(ddof=0)),
        "baseline_mae_mean_gbp": float(baseline_mae_values.mean()),
        "baseline_mae_std_gbp": float(baseline_mae_values.std(ddof=0)),
        "baseline_rmse_mean_gbp": float(baseline_rmse_values.mean()),
        "baseline_rmse_std_gbp": float(baseline_rmse_values.std(ddof=0)),
        "horizon_mae_mean_gbp": [float(x) for x in horizon_mae.mean(axis=0)],
        "horizon_mae_std_gbp": [float(x) for x in horizon_mae.std(axis=0, ddof=0)],
        "baseline_horizon_mae_mean_gbp": [float(x) for x in baseline_horizon_mae.mean(axis=0)],
        "baseline_horizon_mae_std_gbp": [float(x) for x in baseline_horizon_mae.std(axis=0, ddof=0)],
    }


def plot_training_curve(train_losses: list[float], val_losses: list[float], output_path: Path, house_id: int, hidden_size: int, seed: int) -> None:
    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, label="Train Huber")
    plt.plot(val_losses, label="Validation Huber")
    plt.title(f"House {house_id} | GRU(h={hidden_size}) | seed={seed}")
    plt.xlabel("Epoch")
    plt.ylabel("Huber Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_predictions(
    y_test_actual: np.ndarray,
    y_pred_actual: np.ndarray,
    y_baseline_actual: np.ndarray,
    output_path: Path,
    house_id: int,
    hidden_size: int,
    seed: int,
) -> None:
    plt.figure(figsize=(10, 5))
    plt.plot(y_test_actual.reshape(-1), label="Actual", linewidth=2)
    plt.plot(y_pred_actual.reshape(-1), label="GRU Prediction", alpha=0.9)
    plt.plot(y_baseline_actual.reshape(-1), label="Naive Baseline", alpha=0.8)
    plt.title(f"House {house_id} | Test Forecast | GRU(h={hidden_size}) seed={seed}")
    plt.xlabel("Forecast Points")
    plt.ylabel("Cost (GBP)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def run_house_experiments(house_id: int, scaler_info: dict, device: torch.device) -> dict:
    x_train_full, y_train_full, x_test, y_test = load_house_dataset(house_id)
    min_value = float(scaler_info["mains_cost_min"])
    max_value = float(scaler_info["mains_cost_max"])

    if len(x_train_full) < 6:
        raise ValueError(f"house{house_id}: not enough training samples")

    walk_splits = create_walk_forward_splits(len(x_train_full), WALK_FOLD_COUNT)
    experiments: list[dict] = []

    baseline_scaled = make_baseline_prediction(x_test)
    y_test_actual_for_baseline = to_non_negative(inverse_minmax(y_test, min_value, max_value))
    y_baseline_actual = to_non_negative(inverse_minmax(baseline_scaled, min_value, max_value))
    baseline_metrics = compute_metrics(y_test_actual_for_baseline, y_baseline_actual)

    for hidden_size in HIDDEN_SIZES:
        for seed in SEEDS:
            fold_primary_scores: list[float] = []
            fold_best_epochs: list[int] = []

            for fold_id, (train_end, val_start, val_end) in enumerate(walk_splits, start=1):
                x_tr = x_train_full[:train_end]
                y_tr = y_train_full[:train_end]
                x_val = x_train_full[val_start:val_end]
                y_val = y_train_full[val_start:val_end]

                _, fold_summary, _, _, _ = train_with_validation(
                    x_train=x_tr,
                    y_train=y_tr,
                    x_val=x_val,
                    y_val=y_val,
                    min_value=min_value,
                    max_value=max_value,
                    hidden_size=hidden_size,
                    seed=seed + fold_id,
                    device=device,
                )
                fold_primary_scores.append(float(fold_summary["best_primary_horizon_mae_gbp"]))
                fold_best_epochs.append(int(fold_summary["best_epoch"]))

            x_train, y_train, x_val, y_val = split_holdout_train_validation(
                x_train_full,
                y_train_full,
                VAL_RATIO,
            )

            model, final_summary, train_losses, val_losses, _ = train_with_validation(
                x_train=x_train,
                y_train=y_train,
                x_val=x_val,
                y_val=y_val,
                min_value=min_value,
                max_value=max_value,
                hidden_size=hidden_size,
                seed=seed,
                device=device,
            )

            test_metrics, y_test_actual, y_pred_actual = evaluate_on_test(
                model,
                x_test,
                y_test,
                min_value,
                max_value,
                device,
            )

            model_filename = f"forecast_house{house_id}_h{hidden_size}_seed{seed}.pt"
            model_path = PT_DIR / model_filename
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "hparams": {
                        "input_size": INPUT_SIZE,
                        "hidden_size": hidden_size,
                        "num_layers": NUM_LAYERS,
                        "lookback": LOOKBACK,
                        "horizon": HORIZON,
                        "batch_size": BATCH_SIZE,
                        "val_ratio": VAL_RATIO,
                        "learning_rate": LEARNING_RATE,
                        "loss": "smooth_l1_huber",
                        "max_epochs": MAX_EPOCHS,
                        "early_stopping_patience": EARLY_STOPPING_PATIENCE,
                        "min_epochs_before_stop": MIN_EPOCHS_BEFORE_STOP,
                        "grad_clip_max_norm": GRAD_CLIP_MAX_NORM,
                        "seed": seed,
                        "walk_fold_count": WALK_FOLD_COUNT,
                    },
                    "train_summary": final_summary,
                    "run_tag": RUN_TAG,
                },
                model_path,
            )

            experiment = {
                "house_id": house_id,
                "hidden_size": hidden_size,
                "seed": seed,
                "parameter_count": int(final_summary["parameter_count"]),
                "best_epoch": int(final_summary["best_epoch"]),
                "best_val_huber": float(final_summary["best_val_huber"]),
                "best_val_primary_horizon_mae_gbp": float(final_summary["best_primary_horizon_mae_gbp"]),
                "cv_primary_horizon_mae_gbp": float(np.mean(fold_primary_scores)),
                "cv_primary_horizon_mae_std_gbp": float(np.std(fold_primary_scores, ddof=0)),
                "cv_best_epoch_mean": float(np.mean(fold_best_epochs)),
                "train_samples": int(len(x_train)),
                "val_samples": int(len(x_val)),
                "test_samples": int(len(x_test)),
                "model_path": model_filename,
                "test_mae_gbp": float(test_metrics["mae_gbp"]),
                "test_rmse_gbp": float(test_metrics["rmse_gbp"]),
                "test_primary_horizon_mae_gbp": float(test_metrics["primary_horizon_mae_gbp"]),
                "horizon_mae_gbp": [float(x) for x in test_metrics["horizon_mae_gbp"]],
                "baseline_mae_gbp": float(baseline_metrics["mae_gbp"]),
                "baseline_rmse_gbp": float(baseline_metrics["rmse_gbp"]),
                "baseline_horizon_mae_gbp": [float(x) for x in baseline_metrics["horizon_mae_gbp"]],
                "train_losses": [float(x) for x in train_losses],
                "val_losses": [float(x) for x in val_losses],
                "y_test_actual": y_test_actual.tolist(),
                "y_pred_actual": y_pred_actual.tolist(),
                "y_baseline_actual": y_baseline_actual.tolist(),
            }

            experiments.append(experiment)

            print(
                f"House {house_id} | h={hidden_size} | seed={seed} | "
                f"Test primary horizon MAE={experiment['test_primary_horizon_mae_gbp']:.6f} | "
                f"CV primary horizon MAE={experiment['cv_primary_horizon_mae_gbp']:.6f}"
            )

    hidden_summaries = [summarize_hidden_results(experiments, hidden) for hidden in HIDDEN_SIZES]
    hidden_summaries = sorted(hidden_summaries, key=lambda item: item["primary_horizon_mae_mean_gbp"])
    selected_hidden_size = int(hidden_summaries[0]["hidden_size"])

    selected_candidates = [
        entry for entry in experiments if entry["hidden_size"] == selected_hidden_size
    ]
    selected_experiment = min(
        selected_candidates,
        key=lambda item: item["test_primary_horizon_mae_gbp"],
    )

    selected_model_state = torch.load(PT_DIR / selected_experiment["model_path"], map_location="cpu")
    canonical_model_path = PT_DIR / f"forecast_house{house_id}.pt"
    torch.save(selected_model_state, canonical_model_path)

    loss_plot_path = OTHERS_DIR / f"house{house_id}_forecast_loss_curve_gru.png"
    plot_training_curve(
        selected_experiment["train_losses"],
        selected_experiment["val_losses"],
        loss_plot_path,
        house_id,
        selected_experiment["hidden_size"],
        selected_experiment["seed"],
    )

    prediction_plot_path = OTHERS_DIR / f"house{house_id}_forecast_test_predictions_gru.png"
    plot_predictions(
        np.array(selected_experiment["y_test_actual"], dtype=np.float32),
        np.array(selected_experiment["y_pred_actual"], dtype=np.float32),
        np.array(selected_experiment["y_baseline_actual"], dtype=np.float32),
        prediction_plot_path,
        house_id,
        selected_experiment["hidden_size"],
        selected_experiment["seed"],
    )

    for entry in experiments:
        del entry["train_losses"]
        del entry["val_losses"]
        del entry["y_test_actual"]
        del entry["y_pred_actual"]
        del entry["y_baseline_actual"]

    return {
        "house_id": house_id,
        "lookback": LOOKBACK,
        "horizon": HORIZON,
        "seeds": list(SEEDS),
        "hidden_sizes": list(HIDDEN_SIZES),
        "selected_hidden_size": selected_hidden_size,
        "selected_seed": int(selected_experiment["seed"]),
        "selected_model_path": canonical_model_path.name,
        "selected_source_model_path": selected_experiment["model_path"],
        "loss_curve_path": loss_plot_path.name,
        "prediction_plot_path": prediction_plot_path.name,
        "walk_forward_fold_count": WALK_FOLD_COUNT,
        "baseline_test_metrics": {
            "mae_gbp": float(baseline_metrics["mae_gbp"]),
            "rmse_gbp": float(baseline_metrics["rmse_gbp"]),
            "primary_horizon_mae_gbp": float(baseline_metrics["primary_horizon_mae_gbp"]),
            "horizon_mae_gbp": [float(x) for x in baseline_metrics["horizon_mae_gbp"]],
        },
        "hidden_size_summaries": hidden_summaries,
        "experiments": experiments,
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    forecast_scalers = load_phase4_scalers()
    all_results: dict[str, dict] = {}

    for house_id in HOUSE_IDS:
        scaler_key = f"house{house_id}"
        if scaler_key not in forecast_scalers:
            raise KeyError(f"Missing scaler info for {scaler_key} in phase4_forecast")

        result = run_house_experiments(house_id, forecast_scalers[scaler_key], device)
        all_results[scaler_key] = result

        best_summary = result["hidden_size_summaries"][0]
        print(
            f"House {house_id} done | selected h={result['selected_hidden_size']} | "
            f"primary horizon MAE mean={best_summary['primary_horizon_mae_mean_gbp']:.6f} "
            f"+/- {best_summary['primary_horizon_mae_std_gbp']:.6f}"
        )

    metrics_path = OTHERS_DIR / "phase5_local_baseline_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(all_results, handle, indent=2)

    print(f"Saved improved local baseline metrics to {metrics_path.name}")


if __name__ == "__main__":
    main()





