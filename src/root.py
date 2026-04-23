from __future__ import annotations

from pathlib import Path
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
CSV_DIR = BASE_DIR / "intermediate_csv"
PT_DIR = BASE_DIR / "models_pt"
OTHERS_DIR = BASE_DIR / "others"
DATA_DIR = BASE_DIR / "data" / "ukdale"

DATASET_CONFIGS = [
    {
        "house_id": 1,
        "fridge_channel": 12,
        "kettle_channel": 10,
        "mains_anchor_line": 4,
        "fridge_anchor_line": 958803,
        "output": CSV_DIR / "house1.csv",
    },
    {
        "house_id": 2,
        "fridge_channel": 14,
        "kettle_channel": 8,
        "mains_anchor_line": 2921442,
        "fridge_anchor_line": 1,
        "output": CSV_DIR / "house2.csv",
    },
    {
        "house_id": 5,
        "fridge_channel": 19,
        "kettle_channel": 18,
        "mains_anchor_line": 8,
        "fridge_anchor_line": 1,
        "output": CSV_DIR / "house5.csv",
    },
]

SECONDS_PER_SAMPLE_MAINS = 1
SECONDS_PER_SAMPLE_FRIDGE = 6

SAMPLES_PER_DAY = 24 * 60 * 60 // SECONDS_PER_SAMPLE_FRIDGE
WINDOW_DAYS = 7
SAMPLES_FOR_WINDOW = WINDOW_DAYS * SAMPLES_PER_DAY


def load_aligned_dataset(
    house_id: int,
    fridge_channel: int,
    kettle_channel: int,
    mains_anchor_line: int,
    fridge_anchor_line: int,
) -> pd.DataFrame:
    house_dir = DATA_DIR / f"house_{house_id}"
    mains_path = house_dir / "mains.dat"
    fridge_path = house_dir / f"channel_{fridge_channel}.dat"
    kettle_path = house_dir / f"channel_{kettle_channel}.dat"

    if not mains_path.exists():
        raise FileNotFoundError(f"Missing file: {mains_path}")
    if not fridge_path.exists():
        raise FileNotFoundError(f"Missing file: {fridge_path}")
    if not kettle_path.exists():
        raise FileNotFoundError(f"Missing file: {kettle_path}")

    mains_rows_needed = SAMPLES_FOR_WINDOW * SECONDS_PER_SAMPLE_FRIDGE

    # Read only the configured window from the anchor line in mains.dat.
    mains_window = pd.read_csv(
        mains_path,
        sep=r"\s+",
        header=None,
        names=["timestamp", "mains_1", "mains_2", "voltage"],
        usecols=[0, 1],
        skiprows=mains_anchor_line - 1,
        nrows=mains_rows_needed,
        engine="python",
    )

    # Keep one sample every 6 seconds so it aligns one-to-one with channel_12.dat.
    mains_6s = mains_window.iloc[::SECONDS_PER_SAMPLE_FRIDGE].reset_index(drop=True)
    mains_6s = mains_6s.rename(columns={"mains_1": "mains"})

    fridge_6s = pd.read_csv(
        fridge_path,
        sep=r"\s+",
        header=None,
        names=["timestamp", "fridge"],
        usecols=[0, 1],
        skiprows=fridge_anchor_line - 1,
        nrows=SAMPLES_FOR_WINDOW,
        engine="python",
    )

    kettle_6s = pd.read_csv(
        kettle_path,
        sep=r"\s+",
        header=None,
        names=["timestamp", "kettle"],
        usecols=[0, 1],
        skiprows=fridge_anchor_line - 1,
        nrows=SAMPLES_FOR_WINDOW,
        engine="python",
    )

    if len(mains_6s) != SAMPLES_FOR_WINDOW:
        raise ValueError(
            f"mains window has {len(mains_6s)} rows; expected {SAMPLES_FOR_WINDOW}"
        )

    if len(fridge_6s) != SAMPLES_FOR_WINDOW:
        raise ValueError(
            f"fridge window has {len(fridge_6s)} rows; expected {SAMPLES_FOR_WINDOW}"
        )

    if len(kettle_6s) != SAMPLES_FOR_WINDOW:
        raise ValueError(
            f"kettle window has {len(kettle_6s)} rows; expected {SAMPLES_FOR_WINDOW}"
        )

    merged = pd.DataFrame(
        {
            "mains": mains_6s["mains"].to_numpy(),
            "fridge": fridge_6s["fridge"].to_numpy(),
            "kettle": kettle_6s["kettle"].to_numpy(),
        },
        index=pd.to_datetime(fridge_6s["timestamp"], unit="s"),
    )
    merged.index.name = "timestamp"

    return merged


def validate_dataset(frame: pd.DataFrame, house_id: int) -> None:
    if frame.isna().any().any():
        raise ValueError(f"house_{house_id} contains NaN values")

    if frame.columns.tolist() != ["mains", "fridge", "kettle"]:
        raise ValueError(f"house_{house_id} has unexpected columns: {frame.columns.tolist()}")

    if frame.min().min() < 0:
        raise ValueError(f"house_{house_id} contains negative power values")

    if len(frame) != SAMPLES_FOR_WINDOW:
        raise ValueError(
            f"house_{house_id} has {len(frame)} rows; expected {SAMPLES_FOR_WINDOW}"
        )


def build_requested_datasets() -> None:
    for cfg in DATASET_CONFIGS:
        house_id = int(cfg["house_id"])
        fridge_channel = int(cfg["fridge_channel"])
        kettle_channel = int(cfg["kettle_channel"])
        mains_anchor_line = int(cfg["mains_anchor_line"])
        fridge_anchor_line = int(cfg["fridge_anchor_line"])
        output_path = Path(cfg["output"])

        try:
            dataset = load_aligned_dataset(
                house_id=house_id,
                fridge_channel=fridge_channel,
                kettle_channel=kettle_channel,
                mains_anchor_line=mains_anchor_line,
                fridge_anchor_line=fridge_anchor_line,
            )
            validate_dataset(dataset, house_id)
            dataset.to_csv(output_path)
            print(
                f"Saved {output_path.name}: {len(dataset)} rows, columns={dataset.columns.tolist()}"
            )
        except Exception as exc:
            print(f"Failed house_{house_id}: {exc}")


if __name__ == "__main__":
    build_requested_datasets()


