from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import flwr as fl
import numpy as np
import torch
from flwr.common import Context, EvaluateRes, FitRes, Parameters, ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server.client_proxy import ClientProxy
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from fl_shared import (
    GRUForecaster,
    evaluate_local,
    get_parameters,
    load_client_data,
    set_parameters,
)
from fl_server import weighted_average, weighted_fit_average


BASE_DIR = Path(__file__).resolve().parent.parent
CSV_DIR = BASE_DIR / "intermediate_csv"
PT_DIR = BASE_DIR / "models_pt"
OTHERS_DIR = BASE_DIR / "others"
LOCAL_BATCH_SIZE = 4
LOCAL_LR = 1e-3

CID_TO_HOUSE: dict[str, int] = {
    "0": 1,
    "1": 2,
    "2": 5,
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class LazyHouseForecastClient(fl.client.NumPyClient):
    def __init__(self, house_id: int, device: torch.device, local_epochs: int) -> None:
        self.house_id = house_id
        self.device = device
        self.local_epochs = local_epochs
        self.model = GRUForecaster().to(device)

        self._loaded = False
        self.x_train: np.ndarray | None = None
        self.y_train: np.ndarray | None = None
        self.x_test: np.ndarray | None = None
        self.y_test: np.ndarray | None = None
        self.min_value: float | None = None
        self.max_value: float | None = None

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return

        (
            self.x_train,
            self.y_train,
            self.x_test,
            self.y_test,
            self.min_value,
            self.max_value,
        ) = load_client_data(self.house_id)
        self._loaded = True

    def get_parameters(self, config: dict[str, str] | None = None) -> list[np.ndarray]:
        return get_parameters(self.model)

    def fit(self, parameters: list[np.ndarray], config: dict[str, str] | None = None):
        self._ensure_loaded()
        set_parameters(self.model, parameters)

        train_loss = self._train_local_epochs()

        updated_parameters = get_parameters(self.model)
        num_examples = int(len(self.x_train))
        metrics = {
            "house_id": int(self.house_id),
            "train_loss": float(train_loss),
        }
        return updated_parameters, num_examples, metrics

    def _train_local_epochs(self) -> float:
        self.model.train()
        criterion = nn.SmoothL1Loss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=LOCAL_LR)

        x_tensor = torch.from_numpy(self.x_train).unsqueeze(-1)
        y_tensor = torch.from_numpy(self.y_train)
        loader = DataLoader(
            TensorDataset(x_tensor, y_tensor),
            batch_size=LOCAL_BATCH_SIZE,
            shuffle=True,
        )

        final_epoch_loss = 0.0
        for _ in range(self.local_epochs):
            running_loss = 0.0
            total = 0
            for xb, yb in loader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)

                optimizer.zero_grad()
                prediction = self.model(xb)
                loss = criterion(prediction, yb)
                loss.backward()
                optimizer.step()

                batch_size = xb.size(0)
                running_loss += float(loss.item()) * batch_size
                total += batch_size

            final_epoch_loss = running_loss / max(total, 1)

        return final_epoch_loss

    def evaluate(self, parameters: list[np.ndarray], config: dict[str, str] | None = None):
        self._ensure_loaded()
        set_parameters(self.model, parameters)

        loss, mae_gbp = evaluate_local(
            self.model,
            self.x_test,
            self.y_test,
            self.min_value,
            self.max_value,
            self.device,
        )

        num_examples = int(len(self.x_test))
        metrics = {
            "house_id": int(self.house_id),
            "mae_gbp": float(mae_gbp),
        }
        return float(loss), num_examples, metrics


def _clone_parameters_to_arrays(parameters: list[np.ndarray]) -> list[np.ndarray]:
    return [np.array(array, copy=True) for array in parameters]


def _weighted_average_arrays(results: list[tuple[int, list[np.ndarray]]]) -> list[np.ndarray]:
    if not results:
        raise ValueError("No client results to aggregate")

    total_examples = sum(num_examples for num_examples, _ in results)
    if total_examples <= 0:
        raise ValueError("Total example count must be positive")

    weighted_sum = [np.zeros_like(array, dtype=np.float64) for array in results[0][1]]
    for num_examples, arrays in results:
        weight = float(num_examples)
        for index, array in enumerate(arrays):
            weighted_sum[index] += array.astype(np.float64) * weight

    return [(array / float(total_examples)).astype(results[0][1][index].dtype) for index, array in enumerate(weighted_sum)]


def _aggregate_fit_metrics(metrics: list[tuple[int, dict]]) -> dict[str, float]:
    return weighted_fit_average(metrics)


def _aggregate_eval_metrics(metrics: list[tuple[int, dict]]) -> dict[str, float]:
    return weighted_average(metrics)


def _simulate_locally(
    strategy: "TrackingFedAvg",
    client_fn,
    num_clients: int,
    num_rounds: int,
) -> None:
    clients = [client_fn(str(cid)) for cid in range(num_clients)]
    if len(clients) != num_clients:
        raise RuntimeError("client_fn did not return the expected number of clients")

    global_parameters = parameters_to_ndarrays(strategy.initial_parameters)

    for server_round in range(1, num_rounds + 1):
        fit_results: list[tuple[int, list[np.ndarray]]] = []
        fit_metrics: list[tuple[int, dict]] = []
        for client in clients:
            updated_parameters, num_examples, metrics = client.fit(_clone_parameters_to_arrays(global_parameters))
            fit_results.append((int(num_examples), [np.array(value, copy=True) for value in updated_parameters]))
            fit_metrics.append((int(num_examples), dict(metrics)))

        global_parameters = _weighted_average_arrays(fit_results)
        strategy.latest_parameters = ndarrays_to_parameters(global_parameters)
        strategy._save_round_checkpoint(server_round, strategy.latest_parameters)
        strategy.fit_round_logs.append(
            {
                "round": server_round,
                "fit_metrics": {
                    key: float(value)
                    for key, value in _aggregate_fit_metrics(fit_metrics).items()
                },
            }
        )

        eval_results: list[tuple[int, dict]] = []
        eval_losses: list[tuple[int, float]] = []
        for client in clients:
            loss, num_examples, metrics = client.evaluate(_clone_parameters_to_arrays(global_parameters))
            eval_results.append((int(num_examples), dict(metrics) | {"loss": float(loss)}))
            eval_losses.append((int(num_examples), float(loss)))

        total_examples = sum(num_examples for num_examples, _ in eval_losses)
        if total_examples > 0:
            distributed_loss = sum(num_examples * loss for num_examples, loss in eval_losses) / float(total_examples)
        else:
            distributed_loss = None

        per_client: dict[str, dict[str, float]] = {}
        for num_examples, metrics in eval_results:
            house_id = int(metrics.get("house_id", -1))
            if house_id < 0:
                continue
            per_client[f"house_{house_id}"] = {
                "mae_gbp": float(metrics.get("mae_gbp", 0.0)),
                "loss": float(metrics.get("loss", 0.0)),
                "num_examples": int(num_examples),
            }

        strategy.round_logs.append(
            {
                "round": server_round,
                "global_loss": None if distributed_loss is None else float(distributed_loss),
                "aggregated_metrics": _aggregate_eval_metrics(
                    [(num_examples, {k: v for k, v in metrics.items() if k != "loss"}) for num_examples, metrics in eval_results]
                ),
                "per_client": per_client,
            }
        )


def _save_final_model(final_model_path: Path, model: GRUForecaster, seed: int, num_rounds: int, num_clients: int) -> None:
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "metadata": {
                "phase": 7,
                "run_type": "flwr_local_simulation",
                "seed": int(seed),
                "rounds": int(num_rounds),
                "num_clients": int(num_clients),
                "cid_to_house": CID_TO_HOUSE,
                "strategy": "FedAvg",
                "model": {
                    "name": "GRUForecaster",
                    "input_size": 1,
                    "hidden_size": 32,
                    "num_layers": 1,
                    "horizon": 6,
                },
            },
        },
        final_model_path,
    )


class TrackingFedAvg(fl.server.strategy.FedAvg):
    def __init__(self, checkpoint_dir: Path, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.latest_parameters: Parameters | None = None
        self.round_logs: list[dict] = []
        self.fit_round_logs: list[dict] = []

    def _save_round_checkpoint(self, server_round: int, parameters: Parameters) -> None:
        arrays = parameters_to_ndarrays(parameters)
        payload = {f"param_{index}": array for index, array in enumerate(arrays)}
        output_path = self.checkpoint_dir / f"global_round_{server_round:03d}.npz"
        np.savez_compressed(output_path, **payload)

    def aggregate_fit(
        self,
        server_round: int,
        results: list[tuple[ClientProxy, FitRes]],
        failures: list[BaseException] | list[tuple[ClientProxy, FitRes]] | None,
    ) -> tuple[Parameters | None, dict[str, float]]:
        aggregated_parameters, aggregated_metrics = super().aggregate_fit(server_round, results, failures)
        if aggregated_parameters is not None:
            self.latest_parameters = aggregated_parameters
            self._save_round_checkpoint(server_round, aggregated_parameters)

        self.fit_round_logs.append(
            {
                "round": server_round,
                "fit_metrics": {
                    key: float(value)
                    for key, value in aggregated_metrics.items()
                },
            }
        )
        return aggregated_parameters, aggregated_metrics

    def aggregate_evaluate(
        self,
        server_round: int,
        results: list[tuple[ClientProxy, EvaluateRes]],
        failures: list[BaseException] | list[tuple[ClientProxy, EvaluateRes]] | None,
    ) -> tuple[float | None, dict[str, float]]:
        aggregated_loss, aggregated_metrics = super().aggregate_evaluate(server_round, results, failures)

        per_client: dict[str, dict[str, float]] = {}
        for _, evaluate_res in results:
            metrics = evaluate_res.metrics
            house_id = int(metrics.get("house_id", -1))
            if house_id < 0:
                continue
            key = f"house_{house_id}"
            per_client[key] = {
                "mae_gbp": float(metrics.get("mae_gbp", 0.0)),
                "loss": float(evaluate_res.loss),
                "num_examples": int(evaluate_res.num_examples),
            }

        self.round_logs.append(
            {
                "round": server_round,
                "global_loss": None if aggregated_loss is None else float(aggregated_loss),
                "aggregated_metrics": {
                    key: float(value)
                    for key, value in aggregated_metrics.items()
                },
                "per_client": per_client,
            }
        )
        return aggregated_loss, aggregated_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 7 Flower local simulation")
    parser.add_argument("--rounds", type=int, default=25)
    parser.add_argument("--num-clients", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--local-epochs", type=int, default=3)
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--results", type=str, default="fl_results.json")
    parser.add_argument("--final-model", type=str, default="forecast_global.pt")
    parser.add_argument("--checkpoint-dir", type=str, default="phase7_global_checkpoints")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")

    if args.num_clients != len(CID_TO_HOUSE):
        raise ValueError(
            f"num_clients must be {len(CID_TO_HOUSE)} for deterministic CID mapping, got {args.num_clients}"
        )

    set_seed(args.seed)
    device = torch.device(args.device)

    initial_model = GRUForecaster()
    initial_parameters = ndarrays_to_parameters(get_parameters(initial_model))
    checkpoint_dir = OTHERS_DIR / args.checkpoint_dir

    strategy = TrackingFedAvg(
        checkpoint_dir=checkpoint_dir,
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=3,
        min_evaluate_clients=3,
        min_available_clients=3,
        initial_parameters=initial_parameters,
        fit_metrics_aggregation_fn=weighted_fit_average,
        evaluate_metrics_aggregation_fn=weighted_average,
    )
    strategy.initial_parameters = initial_parameters

    def build_client(cid: str) -> LazyHouseForecastClient:
        if cid not in CID_TO_HOUSE:
            raise KeyError(f"Unexpected client id: {cid}")
        house_id = CID_TO_HOUSE[cid]
        return LazyHouseForecastClient(house_id=house_id, device=device, local_epochs=args.local_epochs)

    def client_fn(context: Context) -> fl.client.Client:
        partition_id = str(context.node_config.get("partition-id", context.node_id))
        if partition_id not in CID_TO_HOUSE:
            raise KeyError(f"Unexpected partition id: {partition_id}")
        return build_client(partition_id).to_client()

    print(f"Starting simulation | rounds={args.rounds} | clients={args.num_clients} | seed={args.seed}")

    try:
        history = fl.simulation.start_simulation(
            client_fn=client_fn,
            num_clients=args.num_clients,
            config=fl.server.ServerConfig(num_rounds=args.rounds),
            strategy=strategy,
            client_resources={"num_cpus": 1},
        )
    except ImportError as exc:
        if "ray" not in str(exc).lower():
            raise
        print("Ray unavailable; running local FedAvg fallback inside the same process.")
        _simulate_locally(
            strategy=strategy,
            client_fn=build_client,
            num_clients=args.num_clients,
            num_rounds=args.rounds,
        )

        class _FallbackHistory:
            losses_distributed: list[tuple[int, float]] = []
            metrics_distributed: dict[str, list[tuple[int, float]]] = {}
            metrics_distributed_fit: dict[str, list[tuple[int, float]]] = {}

        history = _FallbackHistory()

    if strategy.latest_parameters is None:
        raise RuntimeError("No aggregated global parameters available after simulation")

    final_model = GRUForecaster()
    set_parameters(final_model, parameters_to_ndarrays(strategy.latest_parameters))

    final_model_path = PT_DIR / args.final_model
    _save_final_model(final_model_path, final_model, args.seed, args.rounds, args.num_clients)

    results_payload = {
        "config": {
            "rounds": int(args.rounds),
            "num_clients": int(args.num_clients),
            "local_epochs": int(args.local_epochs),
            "min_fit_clients": 3,
            "min_evaluate_clients": 3,
            "strategy": "FedAvg",
            "seed": int(args.seed),
            "cid_to_house": CID_TO_HOUSE,
            "checkpoint_dir": args.checkpoint_dir,
        },
        "history": {
            "losses_distributed": [
                [int(round_id), float(loss)]
                for round_id, loss in getattr(history, "losses_distributed", [])
            ],
            "metrics_distributed": {
                key: [[int(round_id), float(value)] for round_id, value in values]
                for key, values in getattr(history, "metrics_distributed", {}).items()
            },
            "metrics_distributed_fit": {
                key: [[int(round_id), float(value)] for round_id, value in values]
                for key, values in getattr(history, "metrics_distributed_fit", {}).items()
            },
        },
        "fit_rounds": strategy.fit_round_logs,
        "rounds": strategy.round_logs,
        "final_model_path": final_model_path.name,
    }

    if strategy.round_logs:
        best_entry = min(strategy.round_logs, key=lambda entry: float(entry["aggregated_metrics"].get("mae_gbp", float("inf"))))
        results_payload["best_round"] = {
            "round": int(best_entry["round"]),
            "mae_gbp": float(best_entry["aggregated_metrics"].get("mae_gbp", float("inf"))),
            "checkpoint": f"global_round_{int(best_entry['round']):03d}.npz",
        }

    results_path = OTHERS_DIR / args.results
    with results_path.open("w", encoding="utf-8") as handle:
        json.dump(results_payload, handle, indent=2)

    print(f"Saved simulation results: {results_path.name}")
    print(f"Saved final global model: {final_model_path.name}")
    print(f"Saved round checkpoints: {checkpoint_dir}")


if __name__ == "__main__":
    main()






