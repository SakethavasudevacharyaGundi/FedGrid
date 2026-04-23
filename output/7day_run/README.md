# 7-Day Run Output Package

This folder contains finalized artifacts from the 7-day end-to-end pipeline.

## Structure

- metrics/
  - evaluation_table.csv
  - federated/
    - fl_multiseed_summary.csv
    - fl_seed_best_round_metrics.csv
  - privacy/
    - privacy_report.csv
    - privacy_narrative.md
  - nilm/
    - nilm_metrics.csv
  - cost/
    - cost_summary.csv
    - daily_cost_house1.csv
    - daily_cost_house2.csv
    - daily_cost_house5.csv
    - anomaly_summary.csv
    - house1_hourly_with_anomalies.csv
    - house2_hourly_with_anomalies.csv
    - house5_hourly_with_anomalies.csv
  - appliance_extension/
    - appliance_extension_summary.csv
    - house1_appliance_costs.csv
    - house2_appliance_costs.csv
    - house5_appliance_costs.csv

- forecasts/
  - cost_forecast_house1.csv
  - cost_forecast_house2.csv
  - cost_forecast_house5.csv

- plots/
  - forecasts/
    - cost_forecast_house1.png
    - cost_forecast_house2.png
    - cost_forecast_house5.png
  - monitoring/
    - load_monitor_house1.png
    - load_monitor_house2.png
    - load_monitor_house5.png
  - federated/
    - fl_convergence_mae.png

- artifacts/
  - fl_runs/
    - fl_results.json
    - fl_results_seed42.json
    - fl_results_seed123.json
    - fl_results_seed7.json
  - summaries/
    - phase5_local_baseline_metrics.json
    - phase8_summary.json

  - dashboard_streamlit.py
  - SYSTEM_DIAGRAM.md

## Recommended Starting Files

1. metrics/evaluation_table.csv
2. metrics/federated/fl_multiseed_summary.csv
3. metrics/nilm/nilm_metrics.csv
4. metrics/cost/cost_summary.csv
5. metrics/privacy/privacy_report.csv
6. metrics/cost/anomaly_summary.csv

## Dashboard

Run from project root:

`streamlit run output/7day_run/dashboard_streamlit.py`
