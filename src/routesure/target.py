"""
Step 2 of the pipeline: build the label we want to predict.

One row per consignment (one customer delivery promise).
missed = 1 if the promise was broken, which means either:
  - it was delivered AFTER promise_deadline_at, or
  - it was never delivered (returned to hub / undeliverable).

delivery_outcomes is information from the future (it is only known after
the van has left), so it is used here for the label ONLY, never as a feature.
"""
import pandas as pd


def build_target(consignments, outcomes):
    """Return a DataFrame with columns: consignment_id, missed (0/1)."""
    df = consignments[["consignment_id", "promise_deadline_at"]].merge(
        outcomes[["consignment_id", "delivered_at"]], on="consignment_id", how="left"
    )

    never_delivered = df["delivered_at"].isna()
    delivered_late = df["delivered_at"] > df["promise_deadline_at"]
    df["missed"] = (never_delivered | delivered_late).astype(int)

    # sanity check: exactly one label per promise
    assert df["consignment_id"].is_unique, "duplicate consignment_id in target"

    return df[["consignment_id", "missed"]]
