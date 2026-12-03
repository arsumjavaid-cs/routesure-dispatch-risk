"""
Make the result charts used in the README.

    python -m routesure.figures
"""
import joblib
import matplotlib
matplotlib.use("Agg")                     # draw to files, no window needed
import matplotlib.pyplot as plt

from routesure import config
from routesure.evaluate import rule_score, top_k_per_day, net_value_per_day
from routesure.train import load_table, split_by_time, risk_scores

TEAL, GREY, INK = "#2A9D8F", "#8D99AE", "#14213D"
FIG_DIR = config.ROOT / "reports" / "figures"


def style(ax):
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=INK)


def main():
    bundle = joblib.load(config.MODEL_FILE)
    _, test = split_by_time(load_table())
    test = test.sort_values("consignment_id").reset_index(drop=True)
    test["risk"] = risk_scores(bundle, test)
    test["rule"] = rule_score(test)
    n_days = test["actual_departure_at"].dt.date.nunique()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # 1) Same 15 calls: real misses caught vs wasted calls
    model, rule = top_k_per_day(test, "risk"), top_k_per_day(test, "rule")
    caught = [rule["missed"].sum() / n_days, model["missed"].sum() / n_days]
    wasted = [15 - caught[0], 15 - caught[1]]
    fig, ax = plt.subplots(figsize=(7, 4))
    x = [0, 1]
    ax.bar([i - 0.2 for i in x], [caught[0], wasted[0]], 0.4, color=GREY, label="Today's rule")
    ax.bar([i + 0.2 for i in x], [caught[1], wasted[1]], 0.4, color=TEAL, label="Model")
    for i, (r, m) in enumerate(zip([caught[0], wasted[0]], [caught[1], wasted[1]])):
        ax.text(i - 0.2, r + 0.15, f"{r:.1f}", ha="center", color=INK)
        ax.text(i + 0.2, m + 0.15, f"{m:.1f}", ha="center", color=INK, fontweight="bold")
    ax.set_xticks(x, ["Real misses caught / day", "Wasted calls / day"])
    ax.set_yticks([])
    ax.set_title("Out of the daily top 15 (test: Jan–Jun 2026)", color=INK)
    ax.legend(frameon=False, loc="upper left")
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "model_vs_rule.png", dpi=150)

    # 2) What-if: net rupees per day for different numbers of calls
    ks = [5, 10, 15, 20, 25, 30, 35, 40]
    fig, ax = plt.subplots(figsize=(7, 4))
    for col, colour, label in [("risk", TEAL, "Model"), ("rule", GREY, "Today's rule")]:
        values = [net_value_per_day(top_k_per_day(test, col, k), n_days, 0.7, k) for k in ks]
        ax.plot(ks, values, marker="o", color=colour, label=label, linewidth=2)
    ax.axhline(0, color=INK, linewidth=0.8)
    ax.set_xlabel("Interventions per day")
    ax.set_ylabel("Net ₹ per day")
    ax.set_title("What if we change the number of calls? (70% call success)", color=INK)
    ax.legend(frameon=False)
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "what_if_capacity.png", dpi=150)
    print(f"Saved charts to {FIG_DIR}")


if __name__ == "__main__":
    main()
