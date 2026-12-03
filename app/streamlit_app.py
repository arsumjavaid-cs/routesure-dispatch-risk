"""
RouteSure dispatcher screen.

    streamlit run app/streamlit_app.py

Left panel : pick a day and depot, and set the two business assumptions
             (how many calls per day, how often a call saves the delivery).
Main panel : 1) money: model vs today's rule over the whole test period
             2) the day's ranked list with reasons
             3) what-if chart: net value for different numbers of calls
"""
import joblib
import pandas as pd
import streamlit as st

from routesure import config
from routesure.train import load_table, split_by_time, risk_scores
from routesure.evaluate import rule_score, top_k_per_day, net_value_per_day
from routesure.score import rank_day

st.set_page_config(page_title="RouteSure dispatch risk", page_icon="🚚", layout="wide")


# ---------------------------------------------------------------- load once, reuse on every click
@st.cache_resource
def load_model():
    if not config.MODEL_FILE.exists():
        st.error("No trained model found. Run `python -m routesure.train` first.")
        st.stop()
    return joblib.load(config.MODEL_FILE)


@st.cache_data
def load_test_scores():
    """Test period (Jan-Jun 2026) with model risk and rule score for every consignment."""
    _, test = split_by_time(load_table())
    test = test.sort_values("consignment_id").reset_index(drop=True)   # same fixed tie-break as evaluate.py
    test["risk"] = risk_scores(load_model(), test)
    test["rule"] = rule_score(test)
    return test


def rupees(value):
    """Format money as ₹1,234 or −₹412."""
    return f"−₹{abs(value):,.0f}" if value < 0 else f"₹{value:,.0f}"


bundle = load_model()
test = load_test_scores()
n_days = test["actual_departure_at"].dt.date.nunique()

# ---------------------------------------------------------------- sidebar controls
st.sidebar.header("Controls")
days = sorted(test["actual_departure_at"].dt.date.unique())
day = st.sidebar.selectbox("Dispatch day", days, index=days.index(pd.Timestamp("2026-03-10").date()))
depot = st.sidebar.selectbox("Depot", ["All depots"] + sorted(test["depot_id"].unique()))
calls = st.sidebar.slider("Interventions per day", 5, 40, config.CAPACITY_PER_DAY, step=5)
success = st.sidebar.slider("How often an intervention saves the delivery", 0.3, 1.0, 0.7, step=0.05, format="%.2f")
st.sidebar.caption(f"Cost per intervention ₹{config.COST_INTERVENTION} · cost per missed promise ₹{config.COST_MISS}")

# ---------------------------------------------------------------- header + money
st.title("🚚 RouteSure: which delivery promises will break today?")
st.caption("Synthetic case-study data. Scores are made at the moment each van leaves the depot.")

model_picks = top_k_per_day(test, "risk", calls)
rule_picks = top_k_per_day(test, "rule", calls)
model_value = net_value_per_day(model_picks, n_days, success, calls)
rule_value = net_value_per_day(rule_picks, n_days, success, calls)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Real misses caught / day", f"{model_picks['missed'].sum() / n_days:.1f}",
          f"{(model_picks['missed'].sum() - rule_picks['missed'].sum()) / n_days:+.1f} vs today's rule")
c2.metric("Model: net ₹ per day", rupees(model_value))
c3.metric("Today's rule: net ₹ per day", rupees(rule_value))
c4.metric("Model advantage per year", rupees((model_value - rule_value) * 365))
st.caption(f"Averages over the test period: {n_days} days, Jan–Jun 2026, {calls} interventions a day, "
           f"{success:.0%} intervention success.")

st.divider()

# ---------------------------------------------------------------- the day's ranked list
st.subheader(f"Ranked list for {day}" + ("" if depot == "All depots" else f" · {depot}"))
ranked = rank_day(bundle, test, day, None if depot == "All depots" else depot, top=calls)
ranked = ranked.rename(columns={"missed_in_reality": "actually missed (known later)"})
st.dataframe(ranked, width="stretch",
             column_config={"risk": st.column_config.ProgressColumn("risk", min_value=0.0, max_value=1.0, format="%.2f")})
st.write(f"**{ranked['actually missed (known later)'].sum()} of these {len(ranked)}** really missed their promise.")

st.divider()

# ---------------------------------------------------------------- what-if: number of calls
st.subheader("What if we change the number of daily interventions?")
rows = []
for k in [5, 10, 15, 20, 25, 30, 35, 40]:
    rows.append({"interventions per day": k,
                 "Model": net_value_per_day(top_k_per_day(test, "risk", k), n_days, success, k),
                 "Today's rule": net_value_per_day(top_k_per_day(test, "rule", k), n_days, success, k)})
what_if = pd.DataFrame(rows).set_index("interventions per day")
st.line_chart(what_if, y_label="net ₹ per day", color=["#2A9D8F", "#8D99AE"])
best = what_if["Model"].idxmax()
st.write(f"At {success:.0%} success, the model earns the most with about **{best} interventions a day** "
         f"({rupees(what_if['Model'].max())} per day).")
