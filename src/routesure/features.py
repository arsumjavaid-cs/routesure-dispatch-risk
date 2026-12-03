"""
Step 3 of the pipeline: turn the raw tables into one feature row per consignment.

THE GOLDEN RULE: the prediction is made at the route's actual departure
(`actual_departure_at`). Every feature must use only information that existed
at that moment. Tables with timestamps are always filtered to "<= departure"
before they are summarised.

Every child table (parcels, scans, forecasts, ...) is first aggregated to
one row per consignment (or per route), and only then joined, so the final
table keeps exactly one row per consignment.

Run this file directly to save the modelling table:
    python -m routesure.features
"""
import numpy as np
import pandas as pd

from routesure.load import load_all, DATA_DIR
from routesure.target import build_target

NUMERIC_FEATURES = [
    "departure_delay_min", "hours_to_deadline", "eta_buffer_min", "booking_lead_hours", "plan_lead_min",
    "loading_min", "departure_hour", "planned_stops", "planned_distance_km", "stop_position_ratio",
    "km_per_stop", "minutes_per_stop", "planned_service_minutes", "geo_quality_score",
    "n_parcels", "total_weight_kg", "total_volume_l", "declared_value", "load_ratio",
    "vehicle_age_years", "driver_tenure_years", "typical_access_score", "avg_road_distance_km",
    "forecast_rain_mm", "forecast_traffic_index", "forecast_wind_kph", "forecast_visibility_km",
    "days_since_service", "sorted_to_departure_min", "loaded_to_departure_min",
    "driver_past_miss_rate", "zone_past_miss_rate",
]
FLAG_FEATURES = ["contact_verified", "has_instructions", "any_fragile", "weight_missing"]
CATEGORICAL_FEATURES = [
    "service_tier", "recipient_type", "building_access_type", "routing_strategy",
    "vehicle_type", "fuel_type", "training_band", "contract_type", "zone_type", "depot_id",
]
ID_COLUMNS = ["consignment_id", "route_id", "actual_departure_at"]


def minutes_between(later, earlier):
    """Difference between two datetime columns, in minutes."""
    return (later - earlier).dt.total_seconds() / 60


# ---------------------------------------------------------------- base table
def build_base(t):
    """Consignment + its planned stop + its route. All are one-to-one with consignment."""
    df = t["consignments"].merge(t["dispatch_stops"], on=["consignment_id", "route_id"], how="left")
    df = df.merge(t["dispatch_runs"], on="route_id", how="left")
    assert df["consignment_id"].is_unique
    return df


# ---------------------------------------------------------------- feature groups
def add_time_features(df):
    """How much time pressure is this promise under at departure?"""
    dep = df["actual_departure_at"]
    df["departure_delay_min"] = minutes_between(dep, df["planned_departure_at"])
    df["hours_to_deadline"] = minutes_between(df["promise_deadline_at"], dep) / 60
    df["booking_lead_hours"] = minutes_between(dep, df["booking_at"]) / 60
    df["plan_lead_min"] = minutes_between(dep, df["plan_created_at"])
    df["loading_min"] = minutes_between(dep, df["loading_started_at"])
    df["departure_hour"] = dep.dt.hour

    # planned arrival pushed back by the departure delay, compared with the deadline
    # (negative = the stop is already expected to be late)
    expected_arrival = df["planned_arrival_at"] + pd.to_timedelta(df["departure_delay_min"], unit="m")
    df["eta_buffer_min"] = minutes_between(df["promise_deadline_at"], expected_arrival)

    # a contact verified AFTER departure does not count
    df["contact_verified"] = (df["contact_verified_at"].notna() & (df["contact_verified_at"] <= dep)).astype(int)
    return df


def add_route_features(df):
    """How heavy is the route this stop sits on?"""
    df["stop_position_ratio"] = df["planned_stop_number"] / df["planned_stops"]   # 1.0 = last stop
    df["km_per_stop"] = df["planned_distance_km"] / df["planned_stops"]
    df["minutes_per_stop"] = df["planned_duration_minutes"] / df["planned_stops"]
    df["has_instructions"] = df["delivery_instructions"].notna().astype(int)
    df["building_access_type"] = df["building_access_type"].fillna("Unknown")      # blank = never recorded
    return df


def add_parcel_features(df, parcels):
    """Physical size of the consignment, and how full the van is."""
    agg = parcels.groupby("consignment_id").agg(
        n_parcels=("parcel_id", "count"),
        total_weight_kg=("weight_kg", "sum"),
        weight_missing=("weight_kg", lambda s: int(s.isna().any())),
        total_volume_l=("volume_litres", "sum"),
        any_fragile=("fragile_flag", "max"),
        declared_value=("declared_value_inr", "sum"),
    ).reset_index()
    df = df.merge(agg, on="consignment_id", how="left")

    route_weight = df.groupby("route_id")["total_weight_kg"].sum().rename("route_weight_kg").reset_index()
    return df.merge(route_weight, on="route_id", how="left")


def add_static_features(df, vehicles, drivers, zones):
    """Vehicle, driver and delivery-zone attributes (these do not change over time)."""
    df = df.merge(vehicles[["vehicle_id", "vehicle_type", "commissioned_on", "rated_capacity_kg", "fuel_type"]],
                  on="vehicle_id", how="left")
    df = df.merge(drivers[["driver_id", "joined_on", "training_band", "contract_type"]], on="driver_id", how="left")
    df = df.merge(zones[["zone_id", "zone_type", "typical_access_score", "avg_road_distance_km"]],
                  left_on="recipient_zone_id", right_on="zone_id", how="left")

    dep = df["actual_departure_at"]
    df["load_ratio"] = df["route_weight_kg"] / df["rated_capacity_kg"]       # > 1 means overloaded
    df["vehicle_age_years"] = (dep - df["commissioned_on"]).dt.days / 365
    df["driver_tenure_years"] = (dep - df["joined_on"]).dt.days / 365
    return df


def add_forecast_features(df, forecasts, runs):
    """Latest weather/traffic forecast issued BEFORE the van left."""
    f = forecasts.merge(runs[["route_id", "actual_departure_at"]], on="route_id")
    f = f[f["forecast_issued_at"] <= f["actual_departure_at"]]                # drop later revisions
    f = f.sort_values("forecast_issued_at").drop_duplicates("route_id", keep="last")
    cols = ["forecast_rain_mm", "forecast_traffic_index", "forecast_wind_kph", "forecast_visibility_km"]
    return df.merge(f[["route_id"] + cols], on="route_id", how="left")


def add_maintenance_features(df, maintenance, runs):
    """Days since the vehicle's last service that was COMPLETED before departure."""
    m = maintenance.merge(runs[["route_id", "vehicle_id", "actual_departure_at"]], on="vehicle_id")
    m = m[m["service_completed_at"] <= m["actual_departure_at"]]
    last = m.groupby("route_id")["service_completed_at"].max().rename("last_service_at").reset_index()
    df = df.merge(last, on="route_id", how="left")
    df["days_since_service"] = minutes_between(df["actual_departure_at"], df["last_service_at"]) / (60 * 24)
    return df


def add_scan_features(df, scans, parcels):
    """How long the parcels waited in the depot. Only scans BEFORE departure are used."""
    s = scans.merge(parcels[["parcel_id", "consignment_id"]], on="parcel_id")
    s = s.merge(df[["consignment_id", "actual_departure_at"]], on="consignment_id")
    s = s[s["scan_at"] <= s["actual_departure_at"]]

    last = s.pivot_table(index="consignment_id", columns="scan_type", values="scan_at", aggfunc="max")
    last = pd.DataFrame({"consignment_id": last.index,
                         "last_sorted_at": last["SORTED"].values,
                         "last_loaded_at": last["LOADED"].values})
    df = df.merge(last, on="consignment_id", how="left")
    df["sorted_to_departure_min"] = minutes_between(df["actual_departure_at"], df["last_sorted_at"])
    df["loaded_to_departure_min"] = minutes_between(df["actual_departure_at"], df["last_loaded_at"])
    return df


def past_miss_rate(df, outcomes, key, min_cases=20):
    """
    Miss rate of a driver (or zone) using ONLY cases closed before this departure.

    merge_asof looks backwards in time: for every departure it picks the running
    totals as they stood just before that moment (allow_exact_matches=False).
    """
    hist = df[["consignment_id", key, "missed"]].merge(outcomes[["consignment_id", "case_closed_at"]], on="consignment_id")
    hist = hist.sort_values("case_closed_at")
    hist["cum_cases"] = hist.groupby(key).cumcount() + 1
    hist["cum_missed"] = hist.groupby(key)["missed"].cumsum()

    left = df[["consignment_id", key, "actual_departure_at"]].sort_values("actual_departure_at")
    joined = pd.merge_asof(left, hist[[key, "case_closed_at", "cum_cases", "cum_missed"]],
                           left_on="actual_departure_at", right_on="case_closed_at",
                           by=key, allow_exact_matches=False, direction="backward")
    rate = joined["cum_missed"] / joined["cum_cases"]
    rate[joined["cum_cases"] < min_cases] = np.nan      # too little history -> unknown
    return pd.Series(rate.values, index=joined["consignment_id"].values)


def add_history_features(df, outcomes):
    df["driver_past_miss_rate"] = df["consignment_id"].map(past_miss_rate(df, outcomes, "driver_id"))
    df["zone_past_miss_rate"] = df["consignment_id"].map(past_miss_rate(df, outcomes, "recipient_zone_id"))
    return df


# ---------------------------------------------------------------- everything together
def build_model_table(t):
    """One row per consignment: ids + all features + the target `missed`."""
    df = build_base(t)
    df = df.merge(build_target(t["consignments"], t["delivery_outcomes"]), on="consignment_id", how="left")

    df = add_time_features(df)
    df = add_route_features(df)
    df = add_parcel_features(df, t["parcels"])
    df = add_static_features(df, t["vehicles"], t["drivers"], t["zones"])
    df = add_forecast_features(df, t["forecast_updates"], t["dispatch_runs"])
    df = add_maintenance_features(df, t["maintenance_events"], t["dispatch_runs"])
    df = add_scan_features(df, t["scan_events"], t["parcels"])
    df = add_history_features(df, t["delivery_outcomes"])

    table = df[ID_COLUMNS + NUMERIC_FEATURES + FLAG_FEATURES + CATEGORICAL_FEATURES + ["missed"]]
    assert table["consignment_id"].is_unique, "duplicate consignments after joins"
    assert table["missed"].notna().all(), "missing target values"
    return table.sort_values("actual_departure_at").reset_index(drop=True)


if __name__ == "__main__":
    table = build_model_table(load_all())
    out = DATA_DIR.parent / "processed" / "model_table.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    n_features = len(NUMERIC_FEATURES) + len(FLAG_FEATURES) + len(CATEGORICAL_FEATURES)
    print(f"Saved {out}  |  {len(table):,} rows  |  {n_features} features  |  miss rate {table['missed'].mean():.1%}")
