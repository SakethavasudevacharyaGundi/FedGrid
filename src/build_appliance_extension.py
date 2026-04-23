from __future__ import annotations

from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
CSV_DIR = BASE_DIR / "intermediate_csv"
PT_DIR = BASE_DIR / "models_pt"
OTHERS_DIR = BASE_DIR / "others"
DATA_DIR = BASE_DIR / "data" / "ukdale"
HOUSE_IDS = (1, 2, 5)

TARIFF_PER_KWH = 0.20
SAMPLE_SECONDS = 6
SAMPLE_ENERGY_FACTOR = (SAMPLE_SECONDS / 3600.0) / 1000.0

APPLIANCE_CHANNELS: dict[int, dict[str, int]] = {
    1: {"kettle": 10, "microwave": 13, "dishwasher": 6},
    2: {"kettle": 8, "microwave": 15, "dishwasher": 13},
    5: {"kettle": 18, "microwave": 23, "dishwasher": 22},
}


def load_base_house_frame(house_id: int) -> pd.DataFrame:
    path = CSV_DIR / f"house{house_id}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}")

    frame = pd.read_csv(path, parse_dates=["timestamp"])
    required = {"timestamp", "mains", "fridge"}
    if not required.issubset(frame.columns):
        raise ValueError(f"house{house_id}.csv missing columns {required}")

    return frame[["timestamp", "mains", "fridge"]].copy()


def load_channel_series(house_id: int, channel_id: int, base_timestamps: pd.Series) -> pd.Series:
    channel_path = DATA_DIR / f"house_{house_id}" / f"channel_{channel_id}.dat"
    if not channel_path.exists():
        raise FileNotFoundError(f"Missing channel file: {channel_path}")

    raw = pd.read_csv(
        channel_path,
        sep=r"\s+",
        header=None,
        names=["timestamp", "value"],
        usecols=[0, 1],
        engine="python",
    )
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], unit="s")

    aligned = pd.DataFrame({"timestamp": base_timestamps}).merge(raw, how="left", on="timestamp")
    return aligned["value"].fillna(0.0).clip(lower=0.0)


def compute_hourly_extension_costs(frame: pd.DataFrame) -> pd.DataFrame:
    working = frame.copy()
    value_cols = [col for col in working.columns if col != "timestamp"]
    for col in value_cols:
        working[col] = working[col].clip(lower=0.0)

    working["hour"] = working["timestamp"].dt.floor("h")

    cost_cols: list[str] = []
    for col in value_cols:
        cost_col = f"{col}_cost"
        working[cost_col] = working[col] * SAMPLE_ENERGY_FACTOR * TARIFF_PER_KWH
        cost_cols.append(cost_col)

    hourly = working.groupby("hour", as_index=False)[cost_cols].sum().rename(columns={"hour": "time"})
    ordered_cols = ["time", "mains_cost", "fridge_cost", "kettle_cost", "microwave_cost", "dishwasher_cost"]
    return hourly[ordered_cols]


def build_house_extension(house_id: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    base = load_base_house_frame(house_id)
    channels = APPLIANCE_CHANNELS[house_id]

    extended = base.copy()
    for appliance, channel_id in channels.items():
        extended[appliance] = load_channel_series(house_id, channel_id, base["timestamp"])

    hourly = compute_hourly_extension_costs(extended)
    out_path = CSV_DIR / f"house{house_id}_appliance_costs.csv"
    hourly.to_csv(out_path, index=False)

    totals = {
        "House": house_id,
        "Total Mains Cost GBP": float(hourly["mains_cost"].sum()),
        "Total Fridge Cost GBP": float(hourly["fridge_cost"].sum()),
        "Total Kettle Cost GBP": float(hourly["kettle_cost"].sum()),
        "Total Microwave Cost GBP": float(hourly["microwave_cost"].sum()),
        "Total Dishwasher Cost GBP": float(hourly["dishwasher_cost"].sum()),
    }

    mains_total = totals["Total Mains Cost GBP"]
    if mains_total > 0:
        totals["Fridge % of Mains"] = 100.0 * totals["Total Fridge Cost GBP"] / mains_total
        totals["Kettle % of Mains"] = 100.0 * totals["Total Kettle Cost GBP"] / mains_total
        totals["Microwave % of Mains"] = 100.0 * totals["Total Microwave Cost GBP"] / mains_total
        totals["Dishwasher % of Mains"] = 100.0 * totals["Total Dishwasher Cost GBP"] / mains_total
    else:
        totals["Fridge % of Mains"] = 0.0
        totals["Kettle % of Mains"] = 0.0
        totals["Microwave % of Mains"] = 0.0
        totals["Dishwasher % of Mains"] = 0.0

    return hourly, pd.DataFrame([totals])


def main() -> None:
    summary_frames: list[pd.DataFrame] = []
    for house_id in HOUSE_IDS:
        hourly, summary = build_house_extension(house_id)
        summary_frames.append(summary)
        print(f"Saved house{house_id}_appliance_costs.csv with {len(hourly)} hourly rows")

    summary_all = pd.concat(summary_frames, axis=0, ignore_index=True)
    summary_path = CSV_DIR / "appliance_extension_summary.csv"
    summary_all.to_csv(summary_path, index=False)
    print(f"Saved {summary_path.name}")


if __name__ == "__main__":
    main()



