"""
Leakage tests: prove that no information from AFTER the van's departure
can reach a feature.

Each test builds a tiny hand-made example with one record BEFORE departure
and one record AFTER departure, and checks that only the "before" one is used.
These tests need no real data, so they also run on GitHub.
"""
import pandas as pd
import pytest

from routesure import features as F

DEP = pd.Timestamp("2026-01-10 10:00")          # the van leaves at 10:00
BEFORE = DEP - pd.Timedelta(hours=1)
AFTER = DEP + pd.Timedelta(hours=1)


@pytest.fixture
def runs():
    return pd.DataFrame({"route_id": ["R1"], "vehicle_id": ["V1"], "actual_departure_at": [DEP]})


def test_forecast_issued_after_departure_is_ignored(runs):
    forecasts = pd.DataFrame({
        "route_id": ["R1", "R1"],
        "forecast_issued_at": [BEFORE, AFTER],
        "forecast_rain_mm": [2.0, 50.0],            # the later revision says heavy rain
        "forecast_traffic_index": [0.3, 0.9],
        "forecast_wind_kph": [10.0, 40.0],
        "forecast_visibility_km": [8.0, 1.0],
    })
    df = pd.DataFrame({"consignment_id": ["C1"], "route_id": ["R1"]})

    out = F.add_forecast_features(df, forecasts, runs)

    assert out.loc[0, "forecast_rain_mm"] == 2.0   # only the forecast known at departure


def test_maintenance_completed_after_departure_is_ignored(runs):
    maintenance = pd.DataFrame({"vehicle_id": ["V1", "V1"],
                                "service_completed_at": [DEP - pd.Timedelta(days=5), AFTER]})
    df = pd.DataFrame({"consignment_id": ["C1"], "route_id": ["R1"], "actual_departure_at": [DEP]})

    out = F.add_maintenance_features(df, maintenance, runs)

    assert out.loc[0, "days_since_service"] == pytest.approx(5.0)


def test_scans_after_departure_are_ignored():
    parcels = pd.DataFrame({"parcel_id": ["P1"], "consignment_id": ["C1"]})
    scans = pd.DataFrame({
        "parcel_id": ["P1", "P1", "P1"],
        "scan_type": ["SORTED", "LOADED", "SORTED"],
        "scan_at": [DEP - pd.Timedelta(minutes=90), DEP - pd.Timedelta(minutes=10), AFTER],
    })
    df = pd.DataFrame({"consignment_id": ["C1"], "actual_departure_at": [DEP]})

    out = F.add_scan_features(df, scans, parcels)

    assert out.loc[0, "sorted_to_departure_min"] == pytest.approx(90)   # the post-departure SORTED scan is not used
    assert out.loc[0, "loaded_to_departure_min"] == pytest.approx(10)


def test_contact_verified_after_departure_does_not_count():
    df = pd.DataFrame({
        "actual_departure_at": [DEP, DEP],
        "planned_departure_at": [DEP, DEP],
        "promise_deadline_at": [DEP + pd.Timedelta(hours=3)] * 2,
        "booking_at": [DEP - pd.Timedelta(days=1)] * 2,
        "plan_created_at": [DEP - pd.Timedelta(hours=12)] * 2,
        "loading_started_at": [DEP - pd.Timedelta(hours=1)] * 2,
        "planned_arrival_at": [DEP + pd.Timedelta(hours=1)] * 2,
        "contact_verified_at": [BEFORE, AFTER],
    })

    out = F.add_time_features(df)

    assert list(out["contact_verified"]) == [1, 0]


def test_history_uses_only_cases_closed_before_departure():
    # Driver D1 has two earlier deliveries. Only the first one was closed before C3's van left.
    df = pd.DataFrame({
        "consignment_id": ["C1", "C2", "C3"],
        "driver_id": ["D1", "D1", "D1"],
        "actual_departure_at": [DEP - pd.Timedelta(days=2), DEP - pd.Timedelta(days=1), DEP],
        "missed": [1, 0, 0],
    })
    outcomes = pd.DataFrame({
        "consignment_id": ["C1", "C2", "C3"],
        "case_closed_at": [DEP - pd.Timedelta(days=2) + pd.Timedelta(hours=5),   # closed before C3 left
                           AFTER,                                                # closed after C3 left
                           AFTER + pd.Timedelta(hours=2)],
    })

    rate = F.past_miss_rate(df, outcomes, "driver_id", min_cases=1)

    assert rate["C3"] == 1.0          # only C1 (missed) is known; C2 must not count yet
    assert pd.isna(rate["C1"])        # no history at all for the very first delivery


def test_no_future_tables_in_feature_lists():
    all_features = F.NUMERIC_FEATURES + F.FLAG_FEATURES + F.CATEGORICAL_FEATURES
    forbidden_words = ["attempt", "incident", "final_status", "delivered_at", "case_closed", "proof_quality", "resolution"]
    for feature in all_features:
        for word in forbidden_words:
            assert word not in feature, f"{feature} looks like post-departure information"
