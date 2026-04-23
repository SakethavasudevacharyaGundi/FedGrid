from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fl_shared import GRUForecaster


BASE_DIR = Path(__file__).resolve().parent.parent
CSV_DIR = BASE_DIR / "intermediate_csv"
PT_DIR = BASE_DIR / "models_pt"
OTHERS_DIR = BASE_DIR / "others"
OUTPUT_DIR = BASE_DIR / "output" / "7day_run"
SEEDS = (42, 123, 7)
HOUSES = (1, 2, 5)


def _ensure_dirs() -> None:
    (OUTPUT_DIR / "plots" / "federated").mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "metrics" / "privacy").mkdir(parents=True, exist_ok=True)


def _load_fl_history(seed: int) -> list[tuple[int, float]]:
    path = OTHERS_DIR / f"fl_results_seed{seed}.json"
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    metrics_dist = payload.get("history", {}).get("metrics_distributed", {})
    mae_series = metrics_dist.get("mae_gbp", [])
    return [(int(r), float(v)) for r, v in mae_series]


def build_fl_convergence_plot() -> Path:
    seed_series: dict[int, dict[int, float]] = {}
    for seed in SEEDS:
        series = _load_fl_history(seed)
        seed_series[seed] = {r: v for r, v in series}

    common_rounds = sorted(set.intersection(*[set(seed_series[s].keys()) for s in SEEDS]))
    mean_curve = [float(np.mean([seed_series[s][r] for s in SEEDS])) for r in common_rounds]

    plt.figure(figsize=(10, 5))
    for seed in SEEDS:
        y = [seed_series[seed][r] for r in common_rounds]
        plt.plot(common_rounds, y, marker="o", linewidth=1.2, label=f"Seed {seed}")
    plt.plot(common_rounds, mean_curve, color="black", linewidth=2.0, label="Mean")

    best_idx = int(np.argmin(mean_curve))
    plt.scatter([common_rounds[best_idx]], [mean_curve[best_idx]], color="red", zorder=5)
    plt.annotate(
        f"Best mean MAE: {mean_curve[best_idx]:.4f} at round {common_rounds[best_idx]}",
        (common_rounds[best_idx], mean_curve[best_idx]),
        textcoords="offset points",
        xytext=(10, -15),
    )

    plt.xlabel("Round")
    plt.ylabel("Federated MAE (GBP)")
    plt.title("Federated Learning Convergence Across Seeds")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()

    out = OUTPUT_DIR / "plots" / "federated" / "fl_convergence_mae.png"
    plt.savefig(out, dpi=160)
    plt.close()
    return out


def build_privacy_report() -> Path:
    raw_points_per_house: dict[int, int] = {}
    total_raw_points = 0

    for house in HOUSES:
        frame = pd.read_csv(CSV_DIR / f"house{house}.csv")
        # mains + fridge per timestamp
        points = int(len(frame) * 2)
        raw_points_per_house[house] = points
        total_raw_points += points

    centralized_mb = (total_raw_points * 4) / (1024 * 1024)

    model = GRUForecaster()
    param_count = sum(p.numel() for p in model.parameters())

    with (OTHERS_DIR / "fl_results_seed42.json").open("r", encoding="utf-8") as handle:
        rounds = int(json.load(handle).get("config", {}).get("rounds", 25))

    clients = len(HOUSES)
    bytes_per_model = param_count * 4
    uplink_per_round = bytes_per_model * clients
    downlink_per_round = bytes_per_model * clients
    total_per_round = uplink_per_round + downlink_per_round
    total_training_bytes = total_per_round * rounds

    rows = [
        {
            "Metric": "Centralized raw points (all houses, mains+fridge)",
            "Value": total_raw_points,
            "Unit": "points",
        },
        {
            "Metric": "Centralized raw transfer size",
            "Value": round(centralized_mb, 3),
            "Unit": "MB",
        },
        {
            "Metric": "Federated model parameters",
            "Value": param_count,
            "Unit": "params",
        },
        {
            "Metric": "Federated one-way payload per client per round",
            "Value": round(bytes_per_model / 1024, 3),
            "Unit": "KB",
        },
        {
            "Metric": "Federated total transfer per round (up+down, all clients)",
            "Value": round(total_per_round / 1024, 3),
            "Unit": "KB",
        },
        {
            "Metric": "Federated total transfer for full training",
            "Value": round(total_training_bytes / (1024 * 1024), 3),
            "Unit": "MB",
        },
    ]

    out_csv = OUTPUT_DIR / "metrics" / "privacy" / "privacy_report.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["Metric", "Value", "Unit"])
        writer.writeheader()
        writer.writerows(rows)

    narrative = OUTPUT_DIR / "metrics" / "privacy" / "privacy_narrative.md"
    with narrative.open("w", encoding="utf-8") as handle:
        handle.write("# Privacy Narrative\n\n")
        handle.write(
            f"Centralized training would require sharing {total_raw_points:,} raw power readings "
            f"(~{centralized_mb:.3f} MB as float32).\n\n"
        )
        handle.write(
            f"Federated learning shares model weights only: {param_count:,} parameters "
            f"(~{bytes_per_model/1024:.3f} KB one-way per client per round).\n\n"
        )
        handle.write(
            f"With {clients} clients and {rounds} rounds, total FL communication is "
            f"~{total_training_bytes/(1024*1024):.3f} MB (up+down).\n"
        )

    return out_csv


def build_anomaly_outputs() -> Path:
    summary_rows: list[dict[str, object]] = []

    for house in HOUSES:
        hourly = pd.read_csv(CSV_DIR / f"house{house}_cost.csv", parse_dates=["time"]) 
        mu = float(hourly["mains_cost"].mean())
        sigma = float(hourly["mains_cost"].std(ddof=0))
        threshold = mu + 2.0 * sigma

        hourly = hourly.copy()
        hourly["is_anomaly"] = hourly["mains_cost"] > threshold
        hourly["anomaly_threshold"] = threshold
        hourly_out = OUTPUT_DIR / "metrics" / "cost" / f"house{house}_hourly_with_anomalies.csv"
        hourly.to_csv(hourly_out, index=False)

        daily = (
            hourly.assign(Date=hourly["time"].dt.date)
            .groupby("Date", as_index=False)
            .agg(
                {
                    "mains_cost": "sum",
                    "fridge_cost": "sum",
                    "is_anomaly": "sum",
                }
            )
            .rename(
                columns={
                    "mains_cost": "Daily Mains Cost GBP",
                    "fridge_cost": "Daily Fridge Cost GBP",
                    "is_anomaly": "Anomaly Hours",
                }
            )
        )
        daily["Has Anomaly"] = daily["Anomaly Hours"] > 0

        daily_out = OUTPUT_DIR / "metrics" / "cost" / f"daily_cost_house{house}.csv"
        daily.to_csv(daily_out, index=False)

        for _, row in daily.iterrows():
            summary_rows.append(
                {
                    "House": house,
                    "Date": str(row["Date"]),
                    "Anomaly Hours": int(row["Anomaly Hours"]),
                }
            )

    summary = pd.DataFrame(summary_rows)
    out_summary = OUTPUT_DIR / "metrics" / "cost" / "anomaly_summary.csv"
    summary.to_csv(out_summary, index=False)
    return out_summary


def main() -> None:
    _ensure_dirs()
    convergence_plot = build_fl_convergence_plot()
    privacy_csv = build_privacy_report()
    anomaly_csv = build_anomaly_outputs()
    print(f"Saved FL convergence plot: {convergence_plot}")
    print(f"Saved privacy report: {privacy_csv}")
    print(f"Saved anomaly summary: {anomaly_csv}")


if __name__ == "__main__":
    main()



