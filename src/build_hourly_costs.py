from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
CSV_DIR = BASE_DIR / "intermediate_csv"
PT_DIR = BASE_DIR / "models_pt"
OTHERS_DIR = BASE_DIR / "others"
HOUSE_IDS = (1, 2, 5)
TARIFF_PER_KWH = 0.20
SAMPLE_SECONDS = 6
SAMPLE_ENERGY_FACTOR = (SAMPLE_SECONDS / 3600.0) / 1000.0


def load_house_csv(house_id: int) -> pd.DataFrame:
    csv_path = CSV_DIR / f"house{house_id}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing input file: {csv_path}")

    frame = pd.read_csv(csv_path, parse_dates=["timestamp"])
    required_columns = {"timestamp", "mains", "fridge"}
    if not required_columns.issubset(frame.columns):
        raise ValueError(f"house{house_id}.csv missing columns: {required_columns}")

    return frame


def validate_input(frame: pd.DataFrame, house_id: int) -> None:
    if frame.isna().any().any():
        raise ValueError(f"house_{house_id} contains NaN values")

    if (frame[["mains", "fridge"]] < 0).any().any():
        raise ValueError(f"house_{house_id} contains negative power values")


def compute_hourly_costs(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["mains"] = frame["mains"].clip(lower=0.0)
    frame["fridge"] = frame["fridge"].clip(lower=0.0)

    frame["hour"] = frame["timestamp"].dt.floor("h")
    frame["mains_cost"] = frame["mains"] * SAMPLE_ENERGY_FACTOR * TARIFF_PER_KWH
    frame["fridge_cost"] = frame["fridge"] * SAMPLE_ENERGY_FACTOR * TARIFF_PER_KWH

    hourly = (
        frame.groupby("hour", as_index=False)[["mains_cost", "fridge_cost"]]
        .sum()
        .rename(columns={"hour": "time"})
    )

    hourly = hourly[["time", "mains_cost", "fridge_cost"]]
    return hourly


def save_house_costs(house_id: int, hourly: pd.DataFrame) -> Path:
    output_path = CSV_DIR / f"house{house_id}_cost.csv"
    hourly.to_csv(output_path, index=False)
    return output_path


def collect_scalers(hourly_map: dict[int, pd.DataFrame]) -> dict[str, dict[str, float]]:
    scalers: dict[str, dict[str, float]] = {}
    for house_id, hourly in hourly_map.items():
        scalers[f"house{house_id}"] = {
            "mains_cost_min": float(hourly["mains_cost"].min()),
            "mains_cost_max": float(hourly["mains_cost"].max()),
            "fridge_cost_min": float(hourly["fridge_cost"].min()),
            "fridge_cost_max": float(hourly["fridge_cost"].max()),
        }
    return scalers


def main() -> None:
    hourly_by_house: dict[int, pd.DataFrame] = {}

    for house_id in HOUSE_IDS:
        frame = load_house_csv(house_id)
        validate_input(frame, house_id)
        hourly = compute_hourly_costs(frame)

        if hourly.isna().any().any():
            raise ValueError(f"house_{house_id} produced NaN hourly costs")

        if (hourly[["mains_cost", "fridge_cost"]] < 0).any().any():
            raise ValueError(f"house_{house_id} produced negative hourly costs")

        if (hourly["fridge_cost"] > hourly["mains_cost"]).any():
            raise ValueError(f"house_{house_id} has fridge cost above mains cost")

        output_path = save_house_costs(house_id, hourly)
        hourly_by_house[house_id] = hourly
        print(
            f"Saved {output_path.name}: {len(hourly)} hourly rows, "
            f"mains_cost range=({hourly['mains_cost'].min():.6f}, {hourly['mains_cost'].max():.6f}), "
            f"fridge_cost range=({hourly['fridge_cost'].min():.6f}, {hourly['fridge_cost'].max():.6f})"
        )

    scalers_path = OTHERS_DIR / "scalers.json"
    scalers = collect_scalers(hourly_by_house)
    scalers["tariff_per_kwh"] = TARIFF_PER_KWH
    scalers["sample_seconds"] = SAMPLE_SECONDS

    with scalers_path.open("w", encoding="utf-8") as handle:
        json.dump(scalers, handle, indent=2)

    print(f"Saved {scalers_path.name}")


if __name__ == "__main__":
    main()


