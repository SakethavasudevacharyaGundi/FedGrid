from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import flwr as fl
from flwr.common import EvaluateRes, FitRes, Parameters, ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server.client_proxy import ClientProxy

from fl_shared import GRUForecaster, get_parameters


BASE_DIR = Path(__file__).resolve().parent.parent
CSV_DIR = BASE_DIR / "intermediate_csv"
PT_DIR = BASE_DIR / "models_pt"
OTHERS_DIR = BASE_DIR / "others"


def _house_key(house_id_value: float | int) -> str:
    house_id = int(house_id_value)
    return f"house_{house_id}"


def weighted_average(metrics: list[tuple[int, dict]]) -> dict:
    total_examples = 0
    weighted_mae = 0.0
    house_metrics: dict[str, float] = {}

    for num_examples, metric_dict in metrics:
        total_examples += num_examples
        mae_gbp = float(metric_dict.get("mae_gbp", 0.0))
        weighted_mae += num_examples * mae_gbp

        if "house_id" in metric_dict:
            house_metrics[_house_key(metric_dict["house_id"])] = mae_gbp

    if total_examples == 0:
        return {"mae_gbp": 0.0, **house_metrics}

    return {"mae_gbp": weighted_mae / total_examples, **house_metrics}


def weighted_fit_average(metrics: list[tuple[int, dict]]) -> dict:
    total_examples = 0
    weighted_train_loss = 0.0
    house_metrics: dict[str, float] = {}

    for num_examples, metric_dict in metrics:
        total_examples += num_examples
        train_loss = float(metric_dict.get("train_loss", 0.0))
        weighted_train_loss += num_examples * train_loss

        if "house_id" in metric_dict:
            house_metrics[f"{_house_key(metric_dict['house_id'])}_train_loss"] = train_loss

    if total_examples == 0:
        return {"train_loss": 0.0, **house_metrics}

    return {"train_loss": weighted_train_loss / total_examples, **house_metrics}


class CheckpointFedAvg(fl.server.strategy.FedAvg):
    def __init__(self, checkpoint_dir: Path, round_metrics_path: Path, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.checkpoint_dir = checkpoint_dir
        self.round_metrics_path = round_metrics_path
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.round_metrics_path.parent.mkdir(parents=True, exist_ok=True)

    def _save_checkpoint(self, server_round: int, parameters: Parameters) -> None:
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
            self._save_checkpoint(server_round, aggregated_parameters)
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

        log_entry = {
            "round": server_round,
            "distributed_loss": None if aggregated_loss is None else float(aggregated_loss),
            "aggregated_metrics": {
                metric_key: float(metric_value)
                for metric_key, metric_value in aggregated_metrics.items()
            },
            "per_client": per_client,
        }
        with self.round_metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(log_entry) + "\n")

        return aggregated_loss, aggregated_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 6 Flower server")
    parser.add_argument("--address", type=str, default="0.0.0.0:8080")
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--checkpoint-dir", type=str, default="phase6_global_checkpoints")
    parser.add_argument("--round-metrics", type=str, default="phase6_round_metrics.jsonl")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    initial_model = GRUForecaster()
    initial_parameters = ndarrays_to_parameters(get_parameters(initial_model))

    checkpoint_dir = OTHERS_DIR / args.checkpoint_dir
    round_metrics_path = OTHERS_DIR / args.round_metrics
    if round_metrics_path.exists():
        round_metrics_path.unlink()

    strategy = CheckpointFedAvg(
        checkpoint_dir=checkpoint_dir,
        round_metrics_path=round_metrics_path,
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=3,
        min_evaluate_clients=3,
        min_available_clients=3,
        initial_parameters=initial_parameters,
        fit_metrics_aggregation_fn=weighted_fit_average,
        evaluate_metrics_aggregation_fn=weighted_average,
    )

    print(f"Starting Flower server on {args.address} for {args.rounds} rounds")
    fl.server.start_server(
        server_address=args.address,
        config=fl.server.ServerConfig(num_rounds=args.rounds),
        strategy=strategy,
    )
    print(f"Saved global checkpoints under: {checkpoint_dir}")
    print(f"Saved per-round metrics log: {round_metrics_path}")


if __name__ == "__main__":
    main()




