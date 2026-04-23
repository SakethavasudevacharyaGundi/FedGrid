from __future__ import annotations

import copy
import csv
from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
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

# Phase 2 is intentionally fridge-only for this submission.
TARGET_APPLIANCE = "fridge"
WINDOW_SIZE = 150
TRAIN_RATIO = 0.8
VAL_RATIO_WITHIN_TRAIN = 0.2

MAX_EPOCHS = 50
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
EARLY_STOPPING_PATIENCE = 8
EARLY_STOPPING_MIN_DELTA = 1e-3

PLOT_POINTS = 500
MAX_PARAMS = 100_000
SEED = 42
RUN_TAG = "residual_huber_scheduler"


class SmallNILMCNN(nn.Module):
	def __init__(self, window_size: int) -> None:
		super().__init__()
		self.features = nn.Sequential(
			nn.Conv1d(in_channels=1, out_channels=16, kernel_size=3),
			nn.ReLU(),
			nn.Conv1d(in_channels=16, out_channels=32, kernel_size=3),
			nn.ReLU(),
			nn.Flatten(),
		)

		flattened_size = 32 * (window_size - 4)
		self.regressor = nn.Linear(flattened_size, 1)
		self.output_activation = nn.Identity()

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		x = self.features(x)
		x = self.regressor(x)
		return self.output_activation(x)


def set_seed(seed: int) -> None:
	np.random.seed(seed)
	torch.manual_seed(seed)


def load_house_csv(house_id: int) -> pd.DataFrame:
	csv_path = CSV_DIR / f"house{house_id}.csv"
	if not csv_path.exists():
		raise FileNotFoundError(f"Missing dataset file: {csv_path}")

	frame = pd.read_csv(csv_path)
	required = {"mains", TARGET_APPLIANCE}
	if not required.issubset(frame.columns):
		raise ValueError(f"house{house_id}.csv missing columns: {required}")

	return frame


def create_sliding_windows(
	mains: np.ndarray,
	appliance: np.ndarray,
	window_size: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
	n_samples = len(mains) - window_size
	if n_samples <= 0:
		raise ValueError("Not enough rows to create windows")

	x = np.stack([mains[i : i + window_size] for i in range(n_samples)], axis=0)
	y_abs = appliance[window_size:].reshape(-1, 1)

	# Baseline: predict previous appliance value at t-1 for each target y[t].
	baseline_prev = appliance[window_size - 1 : -1].reshape(-1, 1)
	y_delta = y_abs - baseline_prev

	return x.astype(np.float32), y_delta.astype(np.float32), baseline_prev.astype(np.float32)


def split_time_series(
	x: np.ndarray,
	y: np.ndarray,
	baseline_prev: np.ndarray,
	train_ratio: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
	split_idx = int(len(x) * train_ratio)
	if split_idx <= 0 or split_idx >= len(x):
		raise ValueError("Invalid split index; check train_ratio")

	x_train = x[:split_idx]
	y_train = y[:split_idx]
	x_test = x[split_idx:]
	y_test = y[split_idx:]
	baseline_test = baseline_prev[split_idx:]

	return x_train, y_train, x_test, y_test, baseline_test


def split_train_validation(
	x_train_all: np.ndarray,
	y_train_all: np.ndarray,
	val_ratio_within_train: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
	val_size = int(len(x_train_all) * val_ratio_within_train)
	if val_size <= 0 or val_size >= len(x_train_all):
		raise ValueError("Invalid validation size; adjust VAL_RATIO_WITHIN_TRAIN")

	train_size = len(x_train_all) - val_size
	x_train = x_train_all[:train_size]
	y_train = y_train_all[:train_size]
	x_val = x_train_all[train_size:]
	y_val = y_train_all[train_size:]

	return x_train, y_train, x_val, y_val


def normalize_inputs(
	x_train: np.ndarray,
	x_test: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
	mains_mean = float(x_train.mean())
	mains_std = float(x_train.std())
	if mains_std < 1e-8:
		mains_std = 1.0

	x_train_norm = (x_train - mains_mean) / mains_std
	x_test_norm = (x_test - mains_mean) / mains_std

	return x_train_norm, x_test_norm, mains_mean, mains_std


def model_parameter_count(model: nn.Module) -> int:
	return sum(p.numel() for p in model.parameters())


def train_one_house(house_id: int, device: torch.device) -> dict[str, float | int]:
	frame = load_house_csv(house_id)
	mains = frame["mains"].to_numpy(dtype=np.float32)
	appliance = frame[TARGET_APPLIANCE].to_numpy(dtype=np.float32)

	x, y, baseline_prev = create_sliding_windows(mains, appliance, WINDOW_SIZE)
	x_train_all, y_train_all, x_test, y_test, baseline_test = split_time_series(
		x,
		y,
		baseline_prev,
		TRAIN_RATIO,
	)
	x_train, y_train, x_val, y_val = split_train_validation(
		x_train_all,
		y_train_all,
		VAL_RATIO_WITHIN_TRAIN,
	)

	x_train_norm, x_val_norm, mains_mean, mains_std = normalize_inputs(x_train, x_val)
	_, x_test_norm, _, _ = normalize_inputs(x_train, x_test)

	x_train_t = torch.from_numpy(x_train_norm).unsqueeze(1).to(device)
	y_train_t = torch.from_numpy(y_train).to(device)
	x_val_t = torch.from_numpy(x_val_norm).unsqueeze(1).to(device)
	y_val_t = torch.from_numpy(y_val).to(device)
	x_test_t = torch.from_numpy(x_test_norm).unsqueeze(1).to(device)
	y_test_t = torch.from_numpy(y_test).to(device)

	train_loader = DataLoader(
		TensorDataset(x_train_t, y_train_t),
		batch_size=BATCH_SIZE,
		shuffle=True,
	)

	model = SmallNILMCNN(window_size=WINDOW_SIZE).to(device)
	n_params = model_parameter_count(model)
	if n_params >= MAX_PARAMS:
		raise ValueError(f"Model has {n_params} parameters; expected < {MAX_PARAMS}")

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

	best_val_loss = float("inf")
	best_epoch = 0
	best_state_dict: dict[str, torch.Tensor] | None = None
	epochs_without_improvement = 0

	print(
		f"House {house_id} | windows={len(x)} | "
		f"train={len(x_train)} | val={len(x_val)} | test={len(x_test)}"
	)
	print(f"House {house_id} | model params={n_params}")

	for epoch in range(1, MAX_EPOCHS + 1):
		model.train()
		running_loss = 0.0

		for xb, yb in train_loader:
			optimizer.zero_grad()
			pred = model(xb)
			loss = criterion(pred, yb)
			loss.backward()
			optimizer.step()

			running_loss += loss.item() * xb.size(0)

		train_epoch_loss = running_loss / len(x_train)
		train_losses.append(train_epoch_loss)

		model.eval()
		with torch.no_grad():
			val_pred = model(x_val_t)
			val_epoch_loss = criterion(val_pred, y_val_t).item()
		val_losses.append(val_epoch_loss)
		scheduler.step(val_epoch_loss)

		if val_epoch_loss < (best_val_loss - EARLY_STOPPING_MIN_DELTA):
			best_val_loss = val_epoch_loss
			best_epoch = epoch
			best_state_dict = copy.deepcopy(model.state_dict())
			epochs_without_improvement = 0
		else:
			epochs_without_improvement += 1

		print(
			f"House {house_id} | Epoch {epoch:02d}/{MAX_EPOCHS} | "
			f"train_huber_delta={train_epoch_loss:.4f} | "
			f"val_huber_delta={val_epoch_loss:.4f} | "
			f"lr={optimizer.param_groups[0]['lr']:.6f}"
		)

		if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
			print(
				f"House {house_id} | Early stopping at epoch {epoch} "
				f"(best epoch={best_epoch}, best val_huber={best_val_loss:.4f})"
			)
			break

	if best_state_dict is None:
		raise RuntimeError(f"house_{house_id}: best checkpoint was not captured")

	model.load_state_dict(best_state_dict)

	model.eval()
	with torch.no_grad():
		y_pred_test_delta = model(x_test_t).cpu().numpy()

	y_test_delta = y_test_t.cpu().numpy()
	y_pred_test = np.maximum(baseline_test + y_pred_test_delta, 0.0)
	y_test_np = baseline_test + y_test_delta

	mse_test = float(np.mean((y_pred_test - y_test_np) ** 2))
	mae_test = float(np.mean(np.abs(y_pred_test - y_test_np)))
	rmse_test = float(np.sqrt(mse_test))

	baseline_mse = float(np.mean((baseline_test - y_test_np) ** 2))
	baseline_mae = float(np.mean(np.abs(baseline_test - y_test_np)))
	baseline_rmse = float(np.sqrt(baseline_mse))

	pred_min = float(y_pred_test.min())

	print(
		f"House {house_id} | Final test metrics (Watts): "
		f"MAE={mae_test:.4f}, RMSE={rmse_test:.4f}"
	)
	print(f"House {house_id} | Best epoch restored={best_epoch} | best val_huber={best_val_loss:.4f}")
	print(
		f"House {house_id} | Baseline prev-step (Watts): "
		f"MAE={baseline_mae:.4f}, RMSE={baseline_rmse:.4f}"
	)
	print(f"House {house_id} | Min prediction={pred_min:.4f} W")

	model_path = PT_DIR / f"nilm_house{house_id}_{RUN_TAG}.pt"
	torch.save(
		{
			"house_id": house_id,
			"window_size": WINDOW_SIZE,
			"sampling_seconds": 6,
			"mains_mean": mains_mean,
			"mains_std": mains_std,
			"output_activation": "identity",
			"target_mode": "residual_over_prev_fridge",
			"prediction_clamp": "non_negative",
			"loss": "smooth_l1_huber",
			"best_epoch": best_epoch,
			"best_val_huber": best_val_loss,
			"test_mae": mae_test,
			"test_rmse": rmse_test,
			"baseline_mae": baseline_mae,
			"baseline_rmse": baseline_rmse,
			"model_state_dict": model.state_dict(),
			"model_params": n_params,
		},
		model_path,
	)

	save_loss_plot(train_losses, val_losses, house_id)
	save_prediction_plot(y_test_np, y_pred_test, baseline_test, house_id)

	print(f"House {house_id} | Saved model: {model_path.name}")

	return {
		"House": house_id,
		"MAE": mae_test,
		"RMSE": rmse_test,
		"Baseline MAE": baseline_mae,
		"Delta": baseline_mae - mae_test,
	}


def save_loss_plot(train_losses: list[float], val_losses: list[float], house_id: int) -> None:
	plt.figure(figsize=(8, 4))
	plt.plot(train_losses, label="Train Huber")
	plt.plot(val_losses, label="Validation Huber")
	plt.xlabel("Epoch")
	plt.ylabel("Loss")
	plt.title(f"House {house_id} training curve")
	plt.legend()
	plt.tight_layout()

	out_path = OTHERS_DIR / f"house{house_id}_loss_curve_{RUN_TAG}.png"
	plt.savefig(out_path, dpi=150)
	plt.close()


def save_prediction_plot(
	y_test: np.ndarray,
	y_pred: np.ndarray,
	y_baseline: np.ndarray,
	house_id: int,
) -> None:
	n = min(PLOT_POINTS, len(y_test))
	plt.figure(figsize=(10, 4))
	plt.plot(y_test[:n], label="Actual fridge", linewidth=1.5)
	plt.plot(y_pred[:n], label="CNN prediction", linewidth=1.2)
	plt.plot(y_baseline[:n], label="Prev-step baseline", linewidth=1.0, alpha=0.8)
	plt.xlabel("Test sample")
	plt.ylabel("Watts")
	plt.title(f"House {house_id} test prediction (first {n} points)")
	plt.legend()
	plt.tight_layout()

	out_path = OTHERS_DIR / f"house{house_id}_test_predictions_{RUN_TAG}.png"
	plt.savefig(out_path, dpi=150)
	plt.close()


def main() -> None:
	set_seed(SEED)
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	print(f"Using device: {device}")
	if TARGET_APPLIANCE != "fridge":
		raise ValueError("This submission supports fridge-only NILM in Phase 2.")

	rows: list[dict[str, float | int]] = []
	for house_id in HOUSES:
		rows.append(train_one_house(house_id, device))

	out_path = CSV_DIR / "nilm_metrics.csv"
	with out_path.open("w", newline="", encoding="utf-8") as handle:
		writer = csv.DictWriter(handle, fieldnames=["House", "MAE", "RMSE", "Baseline MAE", "Delta"])
		writer.writeheader()
		writer.writerows(rows)

	print(f"Saved NILM metrics artifact: {out_path.name}")


if __name__ == "__main__":
	main()



