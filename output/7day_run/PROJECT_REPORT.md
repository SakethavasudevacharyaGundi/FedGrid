# Project Report: UK-DALE Energy Analytics Pipeline (7-Day Run)

## 1. Objective
This project implements an end-to-end household energy analytics workflow on UK-DALE data for House 1, House 2, and House 5. The pipeline covers:
- data ingestion and alignment,
- fridge NILM regression,
- cost conversion,
- short-horizon forecasting,
- federated learning (FL) vs local vs centralized evaluation,
- privacy quantification,
- anomaly tagging,
- multi-appliance cost extension.

The goal is to present a technically honest prototype with reproducible outputs and explicit limitations.

## 2. Data and Preprocessing
Raw UK-DALE channels are aligned to a common 6-second grid and exported as:
- house1.csv
- house2.csv
- house5.csv

For forecasting, hourly mains cost series are transformed into supervised datasets with:
- lookback = 24 hours,
- horizon = 6 hours,
- train/test split on time order,
- train-only min-max scaling.

Forecast datasets are saved as:
- forecast_house1.npz
- forecast_house2.npz
- forecast_house5.npz

## 3. Phase 2 NILM (Fridge Regression, Honest Outcome)
Fridge NILM is implemented as residual regression over a naive previous-step baseline and reported in:
- output/7day_run/metrics/nilm/nilm_metrics.csv

### Verified NILM Metrics
| House | MAE (W) | RMSE (W) | Baseline MAE (W) | Delta |
|---|---:|---:|---:|---:|
| 1 | 1.4660 | 30.0916 | 1.4607 | -0.0053 |
| 2 | 2.4244 | 40.2604 | 2.3976 | -0.0268 |
| 5 | 1.1047 | 13.6867 | 1.1034 | -0.0012 |

Interpretation:
- Fridge NILM does not beat the naive baseline in this run.
- This is explicitly retained as a negative result rather than reframed as a success.

### Binary NILM Status (Attempted, Not Claimed)
Binary ON/OFF NILM was attempted and abandoned due to severe class imbalance behavior.
Evidence in nilm_binary_metrics.csv shows model F1 far below baseline F1 for all houses, so binary NILM is excluded from final claims.

## 4. Cost Conversion and Household Cost Profile
Cost conversion uses:
- tariff = 0.20 GBP/kWh,
- sampling interval = 6 seconds,
- hourly aggregation.

Primary summary source:
- cost_summary.csv

### Verified Cost Summary
| House | Total Mains Cost (GBP) | Total Fridge Cost (GBP) | Fridge Share (%) |
|---|---:|---:|---:|
| 1 | 12.4118 | 1.1633 | 9.3723 |
| 2 | 10.8564 | 1.3216 | 12.1730 |
| 5 | 20.9464 | 1.3774 | 6.5758 |

## 5. Forecasting and Federated Learning
Local, federated, and centralized GRU forecasting pipelines are evaluated and summarized in:
- evaluation_table.csv
- fl_multiseed_summary.csv

### Verified Final Average Comparison
| Metric | Local | Federated | Centralized |
|---|---:|---:|---:|
| MAE | 0.043616 | 0.040538 +/- 0.000038 | 0.044888 |
| RMSE | 0.062368 | 0.059153 +/- 0.001189 | 0.062034 |

Interpretation:
- Federated learning is best on average MAE and RMSE in this run.
- Multi-seed spread is small, indicating stable FL behavior.

## 6. Privacy Quantification
Privacy metrics are documented in:
- output/7day_run/metrics/privacy/privacy_report.csv

### Verified Privacy Metrics
- Centralized raw points (all houses, mains + fridge): 604,800
- Centralized raw transfer size: 2.307 MB
- Federated model parameters: 3,558
- FL one-way payload per client per round: 13.898 KB
- FL total transfer per round (up + down, all clients): 83.391 KB
- FL total transfer for full training: 2.036 MB

Interpretation:
- FL avoids sharing raw household time-series, trading this for iterative model-parameter communication.

## 7. Anomaly Detection
Hourly mains-cost anomalies are generated using a simple threshold rule:
- anomaly if hourly mains_cost > mean + 2 * std (per house)

Artifact:
- output/7day_run/metrics/cost/anomaly_summary.csv

Observed result:
- each house has non-zero anomaly-hour days, producing interpretable first-pass usage flags.

## 8. Multi-Appliance Cost Extension
Extension outputs:
- appliance_extension_summary.csv
- house1_appliance_costs.csv
- house2_appliance_costs.csv
- house5_appliance_costs.csv

### Verified Extension Highlights
- House 1: Fridge 9.37%, Kettle 3.71%, Microwave ~0.00%, Dishwasher ~0.00%
- House 2: Fridge 12.17%, Kettle 6.26%, Microwave 1.72%, Dishwasher 14.55%
- House 5: Fridge 6.58%, Kettle 0.22%, Microwave 0.00%, Dishwasher 0.50%

## 9. Visual Story (Submission-Focused)
The five primary visuals that carry the report are:
- FL convergence plot,
- load monitoring plots,
- cost forecast plots,
- appliance cost breakdown plots,
- anomaly-highlighted cost/load plots.

This set is sufficient to communicate the full narrative without over-relying on UI polish.

## 10. Reproducibility and Integrity Notes
- Phase 2 rerun has been completed and nilm metrics were regenerated from the fridge-only script.
- Forecasting/FL/evaluation metrics are preserved from their corresponding trained artifacts.
- Claims in this report are restricted to values present in generated CSV outputs.

## 11. Limitations
- Fridge NILM did not outperform the persistence baseline.
- Dataset scope is limited to three houses and short windows.
- Anomaly detection is simple thresholding and not a causal detector.

## 12. Final Verdict
The strongest, evidence-backed contribution is the forecasting stack with federated learning outperforming local and centralized baselines on average, supported by stable multi-seed behavior and clear privacy accounting.

NILM is reported honestly: fridge regression is a documented hard case in this setup, and binary NILM was attempted but excluded from final claims due to poor imbalance behavior.

Overall, the project is technically coherent, reproducible, and ready for academic review as a transparent research prototype.
