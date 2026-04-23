from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

from fl_shared import GRUForecaster, inverse_minmax, load_client_data, mae, to_non_negative


BASE_DIR = Path(__file__).resolve().parent.parent
CSV_DIR = BASE_DIR / "intermediate_csv"
PT_DIR = BASE_DIR / "models_pt"
OTHERS_DIR = BASE_DIR / "others"
SEEDS = (42, 123, 7)
HOUSE_IDS = (1, 2, 5)
LOOKBACK = 24


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_round_model(checkpoint_path: Path) -> GRUForecaster:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing checkpoint file: {checkpoint_path}")

    arrays = np.load(checkpoint_path)
    ordered_keys = sorted(arrays.files, key=lambda key: int(key.split("_")[1]))
    ordered_arrays = [arrays[key] for key in ordered_keys]

    model = GRUForecaster()
    state_dict = model.state_dict()
    state_keys = list(state_dict.keys())

    if len(ordered_arrays) != len(state_keys):
        raise ValueError(f"Parameter count mismatch for {checkpoint_path.name}")

    mapped = {
        key: torch.tensor(array, dtype=state_dict[key].dtype)
        for key, array in zip(state_keys, ordered_arrays)
    }
    model.load_state_dict(mapped, strict=True)
    model.eval()
    return model


def evaluate_model_on_house(model: nn.Module, house_id: int) -> dict[str, float]:
    x_train, y_train, x_test, y_test, min_value, max_value = load_client_data(house_id)
    _ = x_train, y_train
    device = torch.device("cpu")
    model = model.to(device)
    x_tensor = torch.from_numpy(x_test).unsqueeze(-1).to(device)
    with torch.no_grad():
        y_pred_scaled = model(x_tensor).cpu().numpy()

    y_pred_actual = to_non_negative(inverse_minmax(y_pred_scaled, min_value, max_value))
    y_true_actual = to_non_negative(inverse_minmax(y_test, min_value, max_value))
    return {
        "mae_gbp": mae(y_true_actual, y_pred_actual),
        "rmse_gbp": rmse(y_true_actual, y_pred_actual),
    }


def format_mean_std(values: list[float]) -> str:
    mean_v = float(np.mean(values))
    std_v = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    return f"{mean_v:.6f} +/- {std_v:.6f}"


def export_seed_best_models_and_metrics() -> tuple[dict[int, dict[int, dict[str, float]]], int, Path]:
    per_seed_eval: dict[int, dict[int, dict[str, float]]] = {}
    seed_rows: list[dict[str, object]] = []

    for seed in SEEDS:
        results_path = OTHERS_DIR / f"fl_results_seed{seed}.json"
        if not results_path.exists():
            raise FileNotFoundError(f"Missing multi-seed FL result: {results_path}")

        payload = load_json(results_path)
        best_round = int(payload["best_round"]["round"])
        checkpoint_name = str(payload["best_round"].get("checkpoint", f"global_round_{best_round:03d}.npz"))
        checkpoint_dir_name = str(payload.get("config", {}).get("checkpoint_dir", f"phase7_global_checkpoints_seed{seed}"))
        checkpoint_path = OTHERS_DIR / checkpoint_dir_name / checkpoint_name

        model = load_round_model(checkpoint_path)
        out_model_path = PT_DIR / f"forecast_global_seed{seed}_best.pt"
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "metadata": {
                    "seed": int(seed),
                    "best_round": int(best_round),
                    "source_checkpoint": str(checkpoint_path.name),
                },
            },
            out_model_path,
        )

        per_house_metrics = {house_id: evaluate_model_on_house(model, house_id) for house_id in HOUSE_IDS}
        per_seed_eval[seed] = per_house_metrics

        avg_mae = float(np.mean([per_house_metrics[h]["mae_gbp"] for h in HOUSE_IDS]))
        seed_rows.append(
            {
                "Seed": seed,
                "Best Round": best_round,
                "Best Checkpoint": checkpoint_name,
                "Best Model Path": out_model_path.name,
                "House1 MAE": per_house_metrics[1]["mae_gbp"],
                "House2 MAE": per_house_metrics[2]["mae_gbp"],
                "House5 MAE": per_house_metrics[5]["mae_gbp"],
                "Average MAE": avg_mae,
            }
        )

    with (CSV_DIR / "fl_seed_best_round_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "Seed",
                "Best Round",
                "Best Checkpoint",
                "Best Model Path",
                "House1 MAE",
                "House2 MAE",
                "House5 MAE",
                "Average MAE",
            ],
        )
        writer.writeheader()
        writer.writerows(seed_rows)

    best_seed = min(SEEDS, key=lambda seed: float(np.mean([per_seed_eval[seed][h]["mae_gbp"] for h in HOUSE_IDS])))
    best_seed_model_path = PT_DIR / f"forecast_global_seed{best_seed}_best.pt"
    return per_seed_eval, best_seed, best_seed_model_path


def export_fl_multiseed_summary(per_seed_eval: dict[int, dict[int, dict[str, float]]]) -> None:
    rows: list[dict[str, object]] = []
    for house_id in HOUSE_IDS:
        maes = [per_seed_eval[seed][house_id]["mae_gbp"] for seed in SEEDS]
        rmses = [per_seed_eval[seed][house_id]["rmse_gbp"] for seed in SEEDS]
        rows.append(
            {
                "House": f"House {house_id}",
                "Federated MAE Mean": float(np.mean(maes)),
                "Federated MAE Std": float(np.std(maes, ddof=1)),
                "Federated RMSE Mean": float(np.mean(rmses)),
                "Federated RMSE Std": float(np.std(rmses, ddof=1)),
            }
        )

    avg_maes = [float(np.mean([per_seed_eval[seed][h]["mae_gbp"] for h in HOUSE_IDS])) for seed in SEEDS]
    avg_rmses = [float(np.mean([per_seed_eval[seed][h]["rmse_gbp"] for h in HOUSE_IDS])) for seed in SEEDS]
    rows.append(
        {
            "House": "Average",
            "Federated MAE Mean": float(np.mean(avg_maes)),
            "Federated MAE Std": float(np.std(avg_maes, ddof=1)),
            "Federated RMSE Mean": float(np.mean(avg_rmses)),
            "Federated RMSE Std": float(np.std(avg_rmses, ddof=1)),
        }
    )

    pd.DataFrame(rows).to_csv(CSV_DIR / "fl_multiseed_summary.csv", index=False)


def export_final_evaluation_table(per_seed_eval: dict[int, dict[int, dict[str, float]]]) -> None:
    summary = load_json(OTHERS_DIR / "phase8_summary.json")
    local = {int(k): v for k, v in summary["local"].items()}
    centralized = {int(k): v for k, v in summary["centralized"].items()}

    rows: list[dict[str, object]] = []
    for house_id in HOUSE_IDS:
        fed_maes = [per_seed_eval[seed][house_id]["mae_gbp"] for seed in SEEDS]
        fed_rmses = [per_seed_eval[seed][house_id]["rmse_gbp"] for seed in SEEDS]
        rows.append(
            {
                "House": f"House {house_id}",
                "Local MAE": float(local[house_id]["mae_gbp"]),
                "Federated MAE": format_mean_std(fed_maes),
                "Centralized MAE": float(centralized[house_id]["mae_gbp"]),
                "Local RMSE": float(local[house_id]["rmse_gbp"]),
                "Federated RMSE": format_mean_std(fed_rmses),
                "Centralized RMSE": float(centralized[house_id]["rmse_gbp"]),
            }
        )

    avg_local_mae = float(np.mean([local[h]["mae_gbp"] for h in HOUSE_IDS]))
    avg_fed_maes = [float(np.mean([per_seed_eval[seed][h]["mae_gbp"] for h in HOUSE_IDS])) for seed in SEEDS]
    avg_cent_mae = float(np.mean([centralized[h]["mae_gbp"] for h in HOUSE_IDS]))

    avg_local_rmse = float(np.mean([local[h]["rmse_gbp"] for h in HOUSE_IDS]))
    avg_fed_rmses = [float(np.mean([per_seed_eval[seed][h]["rmse_gbp"] for h in HOUSE_IDS])) for seed in SEEDS]
    avg_cent_rmse = float(np.mean([centralized[h]["rmse_gbp"] for h in HOUSE_IDS]))

    rows.append(
        {
            "House": "Average",
            "Local MAE": avg_local_mae,
            "Federated MAE": format_mean_std(avg_fed_maes),
            "Centralized MAE": avg_cent_mae,
            "Local RMSE": avg_local_rmse,
            "Federated RMSE": format_mean_std(avg_fed_rmses),
            "Centralized RMSE": avg_cent_rmse,
        }
    )

    with (CSV_DIR / "evaluation_table.csv").open("w", newline="", encoding="utf-8") as handle:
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


def load_best_seed_model(best_seed_model_path: Path) -> GRUForecaster:
    ckpt = torch.load(best_seed_model_path, map_location="cpu")
    model = GRUForecaster()
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def export_cost_forecasts(model: GRUForecaster) -> None:
    scalers = load_json(OTHERS_DIR / "scalers.json")

    for house_id in HOUSE_IDS:
        cost_path = CSV_DIR / f"house{house_id}_cost.csv"
        frame = pd.read_csv(cost_path)
        frame["time"] = pd.to_datetime(frame["time"])
        frame = frame.sort_values("time").reset_index(drop=True)

        if len(frame) < LOOKBACK:
            raise ValueError(f"house{house_id}_cost.csv has fewer than {LOOKBACK} rows")

        last_window = frame["mains_cost"].to_numpy(dtype=np.float32)[-LOOKBACK:]
        scaler_key = f"house{house_id}"
        min_v = float(scalers["phase4_forecast"][scaler_key]["mains_cost_min"])
        max_v = float(scalers["phase4_forecast"][scaler_key]["mains_cost_max"])

        scaled_window = (last_window - min_v) / max(max_v - min_v, 1e-8)
        x_input = torch.from_numpy(scaled_window).view(1, LOOKBACK, 1)
        with torch.no_grad():
            pred_scaled = model(x_input).cpu().numpy().reshape(-1)

        pred_actual = to_non_negative(inverse_minmax(pred_scaled, min_v, max_v))

        last_time = frame["time"].iloc[-1]
        future_times = [last_time + pd.Timedelta(hours=i) for i in range(1, 7)]

        out_df = pd.DataFrame(
            {
                "Hour": [t.strftime("%Y-%m-%d %H:%M:%S") for t in future_times],
                "Predicted Cost GBP": pred_actual,
            }
        )
        out_df.to_csv(CSV_DIR / f"cost_forecast_house{house_id}.csv", index=False)

        plt.figure(figsize=(11, 4.8))
        plt.plot(frame["time"].iloc[-LOOKBACK:], last_window, label="Actual last 24h", linewidth=1.6)
        plt.plot(future_times, pred_actual, label="Predicted next 6h", linewidth=1.6, marker="o")
        plt.xlabel("Time")
        plt.ylabel("Cost (GBP)")
        plt.title(f"House {house_id} mains cost forecast")
        plt.legend()
        plt.tight_layout()
        plt.savefig(OTHERS_DIR / f"cost_forecast_house{house_id}.png", dpi=150)
        plt.close()


def main() -> None:
    per_seed_eval, best_seed, best_seed_model_path = export_seed_best_models_and_metrics()
    export_fl_multiseed_summary(per_seed_eval)
    export_final_evaluation_table(per_seed_eval)
    best_model = load_best_seed_model(best_seed_model_path)
    export_cost_forecasts(best_model)
    print(f"Saved multi-seed FL artifacts. Best seed for forecasting: {best_seed}")


if __name__ == "__main__":
    main()




