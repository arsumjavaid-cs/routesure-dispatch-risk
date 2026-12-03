"""Project-wide settings: the split date and the business assumptions from management."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROCESSED_TABLE = ROOT / "data" / "processed" / "model_table.csv"
MODEL_FILE = ROOT / "models" / "model.joblib"
METRICS_FILE = ROOT / "reports" / "metrics.json"

# Train on everything before this date, test on everything from this date onwards
SPLIT_DATE = "2026-01-01"

# Business assumptions (planning numbers, not measured effects)
CAPACITY_PER_DAY = 15      # interventions the team can make per day
COST_INTERVENTION = 120    # rupees per intervention
COST_MISS = 350            # rupees per missed promise
