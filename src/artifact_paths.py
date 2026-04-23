from __future__ import annotations

from pathlib import Path


SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent

CSV_DIR = PROJECT_ROOT / "intermediate_csv"
PT_DIR = PROJECT_ROOT / "models_pt"
OTHERS_DIR = PROJECT_ROOT / "others"
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "output" / "7day_run"

METRICS_DIR = OUTPUT_DIR / "metrics"
MODELS_DIR = OUTPUT_DIR / "models"

NILM_MODELS_DIR = MODELS_DIR / "nilm"
FORECAST_MODELS_DIR = MODELS_DIR / "forecast"
FL_MODELS_DIR = MODELS_DIR / "federated"

CSV_ARTIFACT_DIR = METRICS_DIR


