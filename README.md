# FedGrid: Privacy-Preserving Federated Energy Forecasting

FedGrid is an end-to-end research pipeline for household energy analytics on UK-DALE. It compares local, federated, and centralized GRU forecasting, includes NILM fridge disaggregation, and reports privacy-related communication cost.

## Overview

The workflow starts from aligned household power channels, converts usage to hourly cost, builds supervised forecasting datasets, trains multiple model settings, and summarizes performance and privacy trade-offs.

Main takeaway from this run:
- Federated learning achieved the best average error across houses: MAE 0.0405 and RMSE 0.0592.
- Multi-seed variance was low, showing stable training behavior.

## Pipeline

1. Data ingestion and alignment on a 6-second grid
2. NILM fridge regression (residual model over a naive baseline)
3. Cost conversion at GBP 0.20 per kWh with hourly aggregation
4. Forecast dataset construction (lookback = 24, horizon = 6)
5. GRU training in three settings: local, federated (FedAvg), centralized
6. Privacy accounting and anomaly summary
7. Multi-appliance cost attribution

## Selected Results

Forecasting :
- Local: MAE 0.0436, RMSE 0.0624
- Federated: MAE 0.0405, RMSE 0.0592
- Centralized: MAE 0.0449, RMSE 0.0620

Privacy note:
- FL avoids sharing raw household time series.
- Communication is via model parameters per round, with total transfer on the same order as centralized raw transfer.

## Repository Layout

- `src/`: implementation scripts
- `intermediate_csv/`: intermediate CSV inputs/outputs used in analysis
- `models_pt/`: saved `.pt` model artifacts
- `others/`: generated `.json`, `.jsonl`, `.npz`, `.png`, and related artifacts
- `output/`: packaged report outputs

## Quick Reproduction

Run from repository root:

```powershell
python src/root.py
python src/build_hourly_costs.py
python src/build_forecast_datasets.py
python src/train_local_forecaster.py
python src/run_fl_simulation.py --seed 42
python src/evaluate_models_improved.py
python src/export_final_results.py
```


## Tech Stack

Python, PyTorch, NumPy, Pandas, scikit-learn, Matplotlib
