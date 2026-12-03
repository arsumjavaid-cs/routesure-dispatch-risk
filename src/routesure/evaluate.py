"""
Step 5 of the pipeline: judge the model on the future (the test period),
against the supervisors' current rule, in the metric that matters (the daily top 15)
and in rupees.

    python -m routesure.evaluate
"""
import json

import joblib
from sklearn.metrics import roc_auc_score

from routesure import config
from routesure.train import load_table, split_by_time, risk_scores


def rule_score(df):
    """Today's rule as a ranking: Priority > Same-day > Standard, then the most crowded route first."""
    tier_rank = df["service_tier"].map({"Priority": 2, "Same-day": 1, "Standard": 0})
    return tier_rank * 100 + df["planned_stops"]


def top_k_per_day(df, score_col, k=config.CAPACITY_PER_DAY):
    """The k highest-scored consignments of every day."""
    day = df["actual_departure_at"].dt.date
    rank = df.groupby(day)[score_col].rank(method="first", ascending=False)
    return df[rank <= k]


def net_value_per_day(picks, n_days, success_rate, k=config.CAPACITY_PER_DAY):
    """Rupees saved by rescued misses minus rupees spent on interventions, per day."""
    saved = picks["missed"].sum() / n_days * success_rate * config.COST_MISS
    spent = k * config.COST_INTERVENTION
    return saved - spent


def evaluate(bundle, test):
    # The rule gives many consignments the same score. Sorting by ID first makes
    # the tie-break fixed and repeatable (ties are then broken in booking order).
    test = test.sort_values("consignment_id").reset_index(drop=True)
    test["risk"] = risk_scores(bundle, test)
    test["rule"] = rule_score(test)
    n_days = test["actual_departure_at"].dt.date.nunique()

    model_picks = top_k_per_day(test, "risk")
    rule_picks = top_k_per_day(test, "rule")

    results = {
        "test_rows": len(test),
        "test_days": n_days,
        "miss_rate": round(test["missed"].mean(), 4),
        "auc_model": round(roc_auc_score(test["missed"], test["risk"]), 4),
        "auc_rule": round(roc_auc_score(test["missed"], test["rule"]), 4),
        "top15_misses_per_day_model": round(model_picks["missed"].sum() / n_days, 2),
        "top15_misses_per_day_rule": round(rule_picks["missed"].sum() / n_days, 2),
        "top15_precision_model": round(model_picks["missed"].mean(), 4),
        "top15_precision_rule": round(rule_picks["missed"].mean(), 4),
        "value_by_success_rate": {},
        "auc_by_tier": {t: round(roc_auc_score(g["missed"], g["risk"]), 4) for t, g in test.groupby("service_tier")},
        "auc_by_depot": {d: round(roc_auc_score(g["missed"], g["risk"]), 4) for d, g in test.groupby("depot_id")},
    }
    for success in [0.5, 0.7, 1.0]:
        m = net_value_per_day(model_picks, n_days, success)
        r = net_value_per_day(rule_picks, n_days, success)
        results["value_by_success_rate"][str(success)] = {
            "model_per_day": round(m), "rule_per_day": round(r),
            "model_minus_rule_per_year": round((m - r) * 365),
        }
    return results


if __name__ == "__main__":
    bundle = joblib.load(config.MODEL_FILE)
    _, test = split_by_time(load_table())
    r = evaluate(bundle, test)

    config.METRICS_FILE.parent.mkdir(parents=True, exist_ok=True)
    config.METRICS_FILE.write_text(json.dumps(r, indent=2))

    v = r["value_by_success_rate"]["0.7"]
    print(f"Test: {r['test_rows']:,} rows over {r['test_days']} days")
    print(f"ROC-AUC         model {r['auc_model']:.3f}  vs  rule {r['auc_rule']:.3f}")
    print(f"Misses in top15 model {r['top15_misses_per_day_model']:.1f}  vs  rule {r['top15_misses_per_day_rule']:.1f} per day")
    print(f"At 70% success: model Rs {v['model_per_day']}/day, rule Rs {v['rule_per_day']}/day "
          f"-> model better by Rs {v['model_minus_rule_per_year']:,}/year")
    print(f"Saved {config.METRICS_FILE}")
