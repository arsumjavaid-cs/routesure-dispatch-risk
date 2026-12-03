"""
Step 1 of the pipeline: read the raw CSV tables.

Every table is read with its date columns parsed, so later code can compare
timestamps (e.g. "was this forecast issued before the van left?").
The only cleaning done here is removing exact duplicate scan rows,
which come from scanner retries and are not real events.
"""
from pathlib import Path

import pandas as pd

# data/raw/ inside the repository (this file lives in src/routesure/)
DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"

# Which columns in each table are dates
DATE_COLUMNS = {
    "consignments": ["booking_at", "promise_deadline_at", "contact_verified_at"],
    "dispatch_runs": ["plan_created_at", "loading_started_at", "planned_departure_at", "actual_departure_at"],
    "dispatch_stops": ["planned_arrival_at"],
    "parcels": [],
    "scan_events": ["scan_at"],
    "forecast_updates": ["forecast_issued_at"],
    "maintenance_events": ["service_completed_at"],
    "delivery_attempts": ["attempt_at"],
    "delivery_outcomes": ["delivered_at", "case_closed_at"],
    "route_incidents": ["occurred_at"],
    "depots": ["opened_on"],
    "drivers": ["joined_on"],
    "vehicles": ["commissioned_on"],
    "zones": [],
}


def load_table(name, data_dir=DATA_DIR):
    """Read one raw table, e.g. load_table('consignments')."""
    path = Path(data_dir) / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Put the raw CSVs in data/raw/ (see data/README.md).")

    df = pd.read_csv(path, parse_dates=DATE_COLUMNS[name])

    if name == "scan_events":
        # scanner retries create exact duplicate rows -> keep one copy
        df = df.drop_duplicates().reset_index(drop=True)

    return df


def load_all(data_dir=DATA_DIR):
    """Read all 14 tables into a dictionary: {table_name: DataFrame}."""
    return {name: load_table(name, data_dir) for name in DATE_COLUMNS}
