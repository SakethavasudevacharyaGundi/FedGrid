# System Diagram

```mermaid
flowchart LR
    A[UK-DALE Raw Data<br/>data/ukdale] --> B[Phase 1 Ingestion & Alignment<br/>root.py]
    B --> C[Cleaned 7-Day Datasets<br/>house1.csv house2.csv house5.csv]

    C --> D[Phase 2 NILM Regression<br/>nilm_metrics.csv]

    C --> F[Phase 3 Cost Conversion<br/>house*_cost.csv]
    F --> G[Phase 3 Reports<br/>cost_summary daily_cost]
    F --> H[Phase 10 Anomaly Detection<br/>anomaly_summary]

    F --> I[Phase 4 Forecast Dataset<br/>forecast_house*.npz]
    I --> J[Phase 5 Local GRU]
    I --> K[Phase 7 FL Simulation]
    K --> L[Phase 8 Final Evaluation<br/>evaluation_table fl_multiseed_summary]
    K --> M[Phase 10 Convergence Plot<br/>fl_convergence_mae.png]
    K --> N[Phase 10 Privacy Report<br/>privacy_report.csv]

    G --> O[Output Package<br/>output/7day_run]
    D --> O
    H --> O
    L --> O
    M --> O
    N --> O

    O --> P[Dashboard<br/>dashboard_streamlit.py]
```
