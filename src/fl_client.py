from __future__ import annotations

import argparse

import flwr as fl
import torch

from fl_shared import (
    GRUForecaster,
    evaluate_local,
    get_parameters,
    load_client_data,
    set_parameters,
    train_one_local_epoch,
)


class HouseForecastClient(fl.client.NumPyClient):
    def __init__(self, house_id: int, device: torch.device) -> None:
        self.house_id = house_id
        self.device = device
        self.model = GRUForecaster().to(device)

        (
            self.x_train,
            self.y_train,
            self.x_test,
            self.y_test,
            self.min_value,
            self.max_value,
        ) = load_client_data(house_id)

    def get_parameters(self, config: dict[str, str] | None = None) -> list:
        return get_parameters(self.model)

    def fit(self, parameters: list, config: dict[str, str] | None = None):
        set_parameters(self.model, parameters)
        train_loss = train_one_local_epoch(
            self.model,
            self.x_train,
            self.y_train,
            self.device,
        )

        updated_parameters = get_parameters(self.model)
        num_examples = int(len(self.x_train))
        metrics = {
            "house_id": int(self.house_id),
            "train_loss": float(train_loss),
        }
        return updated_parameters, num_examples, metrics

    def evaluate(self, parameters: list, config: dict[str, str] | None = None):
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 6 Flower client")
    parser.add_argument("--house-id", type=int, required=True, choices=[1, 2, 5])
    parser.add_argument("--server-address", type=str, default="127.0.0.1:8080")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")

    device = torch.device(args.device)
    client = HouseForecastClient(house_id=args.house_id, device=device)
    print(f"Starting client for house {args.house_id} on {args.server_address}")
    fl.client.start_numpy_client(server_address=args.server_address, client=client)


if __name__ == "__main__":
    main()


