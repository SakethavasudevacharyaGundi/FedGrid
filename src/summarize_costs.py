from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
CSV_DIR = BASE_DIR / "intermediate_csv"
PT_DIR = BASE_DIR / "models_pt"
OTHERS_DIR = BASE_DIR / "others"
HOUSES = (1, 2, 5)


def load_cost_frame(house_id: int) -> pd.DataFrame:
    path = CSV_DIR / f"house{house_id}_cost.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing cost file: {path}")

    frame = pd.read_csv(path)
    expected = {"time", "mains_cost", "fridge_cost"}
    if not expected.issubset(frame.columns):
        raise ValueError(f"{path.name} missing columns {expected}")

    frame["time"] = pd.to_datetime(frame["time"])
    frame = frame.sort_values("time").reset_index(drop=True)
    return frame


def build_cost_summary(frames: dict[int, pd.DataFrame]) -> None:
    rows: list[dict[str, object]] = []
    for house_id, frame in frames.items():
        total_mains = float(frame["mains_cost"].sum())
        total_fridge = float(frame["fridge_cost"].sum())
        fridge_pct = 0.0 if total_mains <= 0 else (total_fridge / total_mains) * 100.0
        rows.append(
            {
                "House": house_id,
                "Total Mains Cost GBP": total_mains,
                "Total Fridge Cost GBP": total_fridge,
                "Fridge Percentage": fridge_pct,
            }
        )

    out = pd.DataFrame(rows)
    out.to_csv(CSV_DIR / "cost_summary.csv", index=False)


def build_daily_breakdowns(frames: dict[int, pd.DataFrame]) -> None:
    for house_id, frame in frames.items():
        daily = (
            frame.assign(Date=frame["time"].dt.date)
            .groupby("Date", as_index=False)[["mains_cost", "fridge_cost"]]
            .sum()
            .rename(
                columns={
                    "mains_cost": "Daily Mains Cost GBP",
                    "fridge_cost": "Daily Fridge Cost GBP",
                }
            )
        )
        daily.to_csv(CSV_DIR / f"daily_cost_house{house_id}.csv", index=False)


def build_load_monitor_plots(frames: dict[int, pd.DataFrame]) -> None:
    for house_id, frame in frames.items():
        plt.figure(figsize=(11, 4.5))
        plt.plot(frame["time"], frame["mains_cost"], label="Mains cost", linewidth=1.1)
        plt.plot(frame["time"], frame["fridge_cost"], label="Fridge cost", linewidth=1.0)
        plt.xlabel("Time (hourly)")
        plt.ylabel("Cost (GBP)")
        plt.title(f"House {house_id} load monitoring")
        plt.legend()
        plt.tight_layout()
        plt.savefig(OTHERS_DIR / f"load_monitor_house{house_id}.png", dpi=150)
        plt.close()


def main() -> None:
    frames = {house_id: load_cost_frame(house_id) for house_id in HOUSES}
    build_cost_summary(frames)
    build_daily_breakdowns(frames)
    build_load_monitor_plots(frames)
    print("Saved cost_summary.csv, daily_cost_house*.csv, and load_monitor_house*.png")


if __name__ == "__main__":
    main()



