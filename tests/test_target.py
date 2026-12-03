"""Tests for the target definition and for the full feature table."""
import pandas as pd
import pytest

from routesure.target import build_target
from routesure.load import DATA_DIR

DEADLINE = pd.Timestamp("2026-01-10 14:00")


def test_target_on_hand_made_examples():
    consignments = pd.DataFrame({"consignment_id": ["on_time", "late", "never", "exactly"],
                                 "promise_deadline_at": [DEADLINE] * 4})
    outcomes = pd.DataFrame({"consignment_id": ["on_time", "late", "never", "exactly"],
                             "delivered_at": [DEADLINE - pd.Timedelta(minutes=30),
                                              DEADLINE + pd.Timedelta(minutes=1),
                                              pd.NaT,                    # returned / undeliverable
                                              DEADLINE]})                # delivered exactly on the deadline

    y = build_target(consignments, outcomes).set_index("consignment_id")["missed"]

    assert y["on_time"] == 0
    assert y["late"] == 1
    assert y["never"] == 1
    assert y["exactly"] == 0


# ---- the tests below need the real CSVs in data/raw/ and are skipped otherwise
needs_data = pytest.mark.skipif(not (DATA_DIR / "consignments.csv").exists(), reason="raw data not in data/raw/")


@pytest.fixture(scope="module")
def model_table():
    from routesure.load import load_all
    from routesure.features import build_model_table
    return build_model_table(load_all())


@needs_data
def test_one_row_per_consignment(model_table):
    assert len(model_table) == 46628
    assert model_table["consignment_id"].is_unique


@needs_data
def test_miss_rate_matches_investigation(model_table):
    assert model_table["missed"].mean() == pytest.approx(0.261, abs=0.001)
