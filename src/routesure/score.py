"""
Step 6 of the pipeline: produce the dispatch team's daily ranked list.

    python -m routesure.score --date 2026-03-10
    python -m routesure.score --date 2026-03-10 --depot DP03 --top 10

For every consignment that left on that day, the model gives a risk score.
The list is sorted from riskiest to safest, and each row shows the 3 reasons
that pushed its risk up the most.

How the reasons work (logistic regression is a weighted sum):
    contribution of a feature = model weight x (prepared) feature value
The biggest positive contributions are the main reasons this stop looks risky.

Note: this replays history from the saved feature table. In a live system the
same features would be computed at the moment each van leaves.
"""
import argparse

import joblib
import pandas as pd

from routesure import config
from routesure.train import load_table

# Plain-English names for the features most likely to appear as reasons
READABLE = {
    "eta_buffer_min": "little time slack before the deadline",
    "departure_delay_min": "van left late",
    "hours_to_deadline": "deadline soon after departure",
    "planned_stops": "many stops on the route",
    "stop_position_ratio": "late in the route",
    "forecast_traffic_index": "heavy traffic forecast",
    "forecast_rain_mm": "rain forecast",
    "load_ratio": "van heavily loaded",
    "geo_quality_score": "poor address/map pin",
    "km_per_stop": "long distance between stops",
    "sorted_to_departure_min": "parcels waited long in the depot",
    "driver_past_miss_rate": "driver's past late rate",
    "zone_past_miss_rate": "area's past late rate",
    "weight_missing": "parcel weight not recorded",
}


def readable(feature):
    if feature in READABLE:
        return READABLE[feature]
    # dummy columns look like "building_access_type_Restricted access"
    for prefix in ["building_access_type", "service_tier", "training_band", "zone_type", "recipient_type",
                   "vehicle_type", "routing_strategy", "contract_type", "fuel_type", "depot_id"]:
        if feature.startswith(prefix + "_"):
            return prefix.replace("_", " ") + ": " + feature[len(prefix) + 1:]
    return feature.replace("_", " ")


def top_reasons(contributions, n=3):
    """For each row, the n features with the largest positive contribution to risk."""
    reasons = []
    for _, row in contributions.iterrows():
        top = row[row > 0].sort_values(ascending=False).head(n)
        reasons.append("; ".join(readable(f) for f in top.index))
    return reasons


def rank_day(bundle, table, date, depot=None, top=config.CAPACITY_PER_DAY):
    """Ranked list for one day (optionally one depot), riskiest first."""
    day = table[table["actual_departure_at"].dt.date == pd.Timestamp(date).date()]
    if depot:
        day = day[day["depot_id"] == depot]
    if day.empty:
        raise ValueError(f"No dispatches found for date={date} depot={depot}")

    X = bundle["preprocessor"].transform(day)
    model = bundle["model"]
    risk = model.predict_proba(X)[:, 1]
    contributions = X * model.coef_[0]          # weight x value, one column per feature

    out = pd.DataFrame({
        "consignment_id": day["consignment_id"].values,
        "route_id": day["route_id"].values,
        "depot": day["depot_id"].values,
        "departed": day["actual_departure_at"].dt.strftime("%H:%M").values,
        "tier": day["service_tier"].values,
        "risk": risk.round(3),
        "top_reasons": top_reasons(contributions),
        "missed_in_reality": day["missed"].values,   # known only later; shown to check the replay
    })
    out = out.sort_values("risk", ascending=False).reset_index(drop=True)
    out.index = out.index + 1                         # rank starts at 1
    return out.head(top)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Daily ranked list of delivery promises at risk")
    parser.add_argument("--date", required=True, help="e.g. 2026-03-10")
    parser.add_argument("--depot", default=None, help="e.g. DP03 (default: all depots)")
    parser.add_argument("--top", type=int, default=config.CAPACITY_PER_DAY, help="how many to show")
    args = parser.parse_args()

    bundle = joblib.load(config.MODEL_FILE)
    ranked = rank_day(bundle, load_table(), args.date, args.depot, args.top)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 80)
    print(ranked.to_string())
    print(f"\n{ranked['missed_in_reality'].sum()} of these {len(ranked)} really missed their promise.")
