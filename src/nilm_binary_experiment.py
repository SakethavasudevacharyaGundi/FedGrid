from __future__ import annotations

import csv
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


BASE_DIR = Path(__file__).resolve().parent.parent
CSV_DIR = BASE_DIR / "intermediate_csv"
PT_DIR = BASE_DIR / "models_pt"
OTHERS_DIR = BASE_DIR / "others"
HOUSES = (1, 2, 5)

WINDOW_SIZE = 150
TRAIN_RATIO = 0.8
VAL_RATIO_WITHIN_TRAIN = 0.2
ON_THRESHOLD_WATTS = 50.0

MAX_EPOCHS = 6
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
EARLY_STOPPING_PATIENCE = 4
SEED = 42
MAX_TRAIN_SAMPLES = 10000
MAX_VAL_SAMPLES = 2000
MAX_TEST_SAMPLES = 4000


class SmallNILMClassifier(nn.Module):
    def __init__(self, window_size: int) -> None:
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(window_size, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(x).squeeze(1)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_house_csv(house_id: int) -> pd.DataFrame:
    path = CSV_DIR / f"house{house_id}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing dataset file: {path}")
    frame = pd.read_csv(path)
    if not {"mains", "fridge"}.issubset(frame.columns):
        raise ValueError(f"house{house_id}.csv missing mains/fridge")
    return frame


def create_windows(mains: np.ndarray, fridge: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_samples = len(mains) - WINDOW_SIZE
    if n_samples <= 0:
        raise ValueError("Not enough rows to create windows")

    x = np.stack([mains[i : i + WINDOW_SIZE] for i in range(n_samples)], axis=0)
    y_on = (fridge[WINDOW_SIZE:] >= ON_THRESHOLD_WATTS).astype(np.float32)
    baseline_prev_on = (fridge[WINDOW_SIZE - 1 : -1] >= ON_THRESHOLD_WATTS).astype(np.float32)
    return x.astype(np.float32), y_on.astype(np.float32), baseline_prev_on.astype(np.float32)


def split_time_series(
    x: np.ndarray,
    y: np.ndarray,
    baseline: np.ndarray,
    train_ratio: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    split_idx = int(len(x) * train_ratio)
    if split_idx <= 0 or split_idx >= len(x):
        raise ValueError("Invalid split index")

    return x[:split_idx], y[:split_idx], x[split_idx:], y[split_idx:], baseline[split_idx:]


def split_train_validation(
    x_train_all: np.ndarray,
    y_train_all: np.ndarray,
    val_ratio_within_train: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    val_size = int(len(x_train_all) * val_ratio_within_train)
    if val_size <= 0 or val_size >= len(x_train_all):
        raise ValueError("Invalid validation size")
    train_size = len(x_train_all) - val_size
    return (
        x_train_all[:train_size],
        y_train_all[:train_size],
        x_train_all[train_size:],
        y_train_all[train_size:],
    )


def normalize_inputs(x_train: np.ndarray, x_other: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, float]:
    mean = float(x_train.mean())
    std = float(x_train.std())
    if std < 1e-8:
        std = 1.0
    return (x_train - mean) / std, (x_other - mean) / std, mean, std


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true_i = y_true.astype(np.int32)
    y_pred_i = y_pred.astype(np.int32)

    tp = int(np.sum((y_true_i == 1) & (y_pred_i == 1)))
    tn = int(np.sum((y_true_i == 0) & (y_pred_i == 0)))
    fp = int(np.sum((y_true_i == 0) & (y_pred_i == 1)))
    fn = int(np.sum((y_true_i == 1) & (y_pred_i == 0)))

    total = max(len(y_true_i), 1)
    accuracy = (tp + tn) / total
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 0.0 if (precision + recall) == 0 else (2.0 * precision * recall) / (precision + recall)

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "tp": float(tp),
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
    }


def _subsample(x: np.ndarray, y: np.ndarray, max_samples: int) -> Tuple[np.ndarray, np.ndarray]:
    if len(x) <= max_samples:
        return x, y
    idx = np.linspace(0, len(x) - 1, num=max_samples, dtype=np.int64)
    return x[idx], y[idx]


def _subsample_vector(x: np.ndarray, max_samples: int) -> np.ndarray:
    if len(x) <= max_samples:
        return x
    idx = np.linspace(0, len(x) - 1, num=max_samples, dtype=np.int64)
    return x[idx]


def train_and_evaluate_house(house_id: int, device: torch.device) -> dict[str, float | int]:
    frame = load_house_csv(house_id)
    mains = frame["mains"].to_numpy(dtype=np.float32)
    fridge = frame["fridge"].to_numpy(dtype=np.float32)

    x, y, baseline_prev = create_windows(mains, fridge)
    x_train_all, y_train_all, x_test, y_test, baseline_test = split_time_series(x, y, baseline_prev, TRAIN_RATIO)
    x_train, y_train, x_val, y_val = split_train_validation(x_train_all, y_train_all, VAL_RATIO_WITHIN_TRAIN)

    x_train, y_train = _subsample(x_train, y_train, MAX_TRAIN_SAMPLES)
    x_val, y_val = _subsample(x_val, y_val, MAX_VAL_SAMPLES)
    x_test, y_test = _subsample(x_test, y_test, MAX_TEST_SAMPLES)
    baseline_test = _subsample_vector(baseline_test, MAX_TEST_SAMPLES)

    x_train_norm, x_val_norm, mean, std = normalize_inputs(x_train, x_val)
    _, x_test_norm, _, _ = normalize_inputs(x_train, x_test)

    x_train_t = torch.from_numpy(x_train_norm).unsqueeze(1).to(device)
    y_train_t = torch.from_numpy(y_train).to(device)
    x_val_t = torch.from_numpy(x_val_norm).unsqueeze(1).to(device)
    y_val_t = torch.from_numpy(y_val).to(device)
    x_test_t = torch.from_numpy(x_test_norm).unsqueeze(1).to(device)

    loader = DataLoader(TensorDataset(x_train_t, y_train_t), batch_size=BATCH_SIZE, shuffle=True)

    model = SmallNILMClassifier(window_size=WINDOW_SIZE).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_state: dict[str, torch.Tensor] | None = None
    best_val_f1 = -1.0
    no_improve = 0

    for _ in range(MAX_EPOCHS):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(x_val_t)
            val_pred = (torch.sigmoid(val_logits) >= 0.5).cpu().numpy().astype(np.float32)

        val_stats = classification_metrics(y_val, val_pred)
        if val_stats["f1"] > best_val_f1:
            best_val_f1 = float(val_stats["f1"])
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= EARLY_STOPPING_PATIENCE:
            break

    if best_state is None:
        raise RuntimeError(f"No checkpoint captured for house {house_id}")

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_logits = model(x_test_t)
        test_pred = (torch.sigmoid(test_logits) >= 0.5).cpu().numpy().astype(np.float32)

    model_stats = classification_metrics(y_test, test_pred)
    baseline_stats = classification_metrics(y_test, baseline_test)

    torch.save(
        {
            "house_id": house_id,
            "window_size": WINDOW_SIZE,
            "on_threshold_watts": ON_THRESHOLD_WATTS,
            "mains_mean": mean,
            "mains_std": std,
            "model_state_dict": model.state_dict(),
            "task": "binary_fridge_on_off",
        },
        PT_DIR / f"nilm_binary_house{house_id}.pt",
    )

    return {
        "House": house_id,
        "Accuracy": model_stats["accuracy"],
        "F1": model_stats["f1"],
        "Precision": model_stats["precision"],
        "Recall": model_stats["recall"],
        "Baseline Accuracy": baseline_stats["accuracy"],
        "Baseline F1": baseline_stats["f1"],
        "Delta F1": model_stats["f1"] - baseline_stats["f1"],
        "Positive Rate": float(np.mean(y_test)),
    }


def main() -> None:
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rows = [train_and_evaluate_house(house_id, device) for house_id in HOUSES]

    out_path = CSV_DIR / "nilm_binary_metrics.csv"
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "House",
                "Accuracy",
                "F1",
                "Precision",
                "Recall",
                "Baseline Accuracy",
                "Baseline F1",
                "Delta F1",
                "Positive Rate",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved binary NILM metrics: {out_path.name}")


if __name__ == "__main__":
    main()



