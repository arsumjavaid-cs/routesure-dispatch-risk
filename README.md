# RouteSure: Dispatch Risk Model

[![tests](https://github.com/arsumjavaid-cs/routesure-dispatch-risk/actions/workflows/tests.yml/badge.svg)](https://github.com/arsumjavaid-cs/routesure-dispatch-risk/actions/workflows/tests.yml)

**Which delivery promises will break today, and which 15 should the dispatch team try to save?**

A leakage-safe model that scores every delivery promise the moment its van leaves the depot, and turns those scores into a ranked daily list with plain-English reasons.

> **Result:** with the same 15 interventions a day, the model's list catches **38% more broken promises** than the current supervisor rule and wastes **23% fewer calls**. That's worth **≈ ₹1.9 lakh a year** at a 70% intervention success rate (₹1.4–2.7 lakh for 50–100%).

---

## The business problem

RouteSure is a fictional last-mile delivery company with 8 depots across India (synthetic case-study data).

- About **26%** of delivery promises miss their deadline, roughly **22 a day** out of ~89.
- The dispatch team can make only **15 proactive interventions a day**: call the customer, verify the address, escalate the stop.
- Each intervention costs about **₹120**; each missed promise costs about **₹350**.
- Today, supervisors pick using a rule of thumb: *"Priority first, then crowded routes."*

## Results (test period: Jan–Jun 2026, 167 days)

| | Today's rule | Model |
|---|---|---|
| Real misses in the daily top 15 | 5.7 | **7.8** |
| Wasted calls in the daily top 15 | 9.3 | **7.2** |
| ROC-AUC | 0.64 | **0.75** |
| Net value per day (70% call success) | −₹412 | **+₹112** |

<p>
  <img src="reports/figures/model_vs_rule.png" width="49%" alt="Model vs rule in the daily top 15">
  <img src="reports/figures/what_if_capacity.png" width="49%" alt="Net value by number of daily interventions">
</p>

**What if?** The rupee value depends on how often an intervention really saves a delivery, which has never been measured. The model beats the rule at every success rate tested. At 70% success, **10 well-chosen calls earn more than 15**, so the model also helps decide how many calls to make.

## How it works

| Step | Module | What it does |
|---|---|---|
| 1 | `load.py` | Reads the 14 tables, parses dates, removes 1,325 duplicate scans |
| 2 | `target.py` | `missed = 1` if delivered after the deadline **or** never delivered |
| 3 | `features.py` | 46 features from 11 tables, each filtered to **before departure** |
| 4 | `train.py` | Chronological split (train 2025, test H1 2026), logistic regression |
| 5 | `evaluate.py` | AUC, top-15 precision and ₹ value vs the supervisor rule |
| 6 | `score.py` | Daily ranked list with the top 3 reasons per delivery |
| 7 | `app/` | Streamlit dispatcher screen with what-if sliders |

### Key decisions
- **Grain:** one row per **delivery promise (consignment)**, scored at the van's **actual departure**. That's the unit the team acts on: you call a customer, not a van.
- **No leakage:** forecasts issued after departure (18%), scans after departure (20%), delivery attempts, incidents and outcomes are never used as inputs. Driver and zone history uses only cases closed before departure. This is enforced by [`tests/test_leakage.py`](tests/test_leakage.py).
- **Honest validation:** train on the past, test on the future. A random split would leak information between stops on the same van and day.
- **The metric that matters:** precision in the daily top 15, because capacity is fixed.

More detail: [decision log](docs/decisions.md) · [model card](docs/model_card.md) · [monitoring plan](docs/monitoring.md) · [investigation notebook](notebooks/01_investigation.ipynb)

## Run it yourself

```bash
git clone https://github.com/arsumjavaid-cs/routesure-dispatch-risk.git
cd routesure-dispatch-risk
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # Mac / Linux
pip install -r requirements.txt
pip install -e .
```

Put the 14 CSVs in `data/raw/` (see [`data/README.md`](data/README.md)), then:

```bash
python -m routesure.pipeline                      # features -> train -> evaluate
python -m routesure.score --date 2026-03-10       # the day's ranked list
streamlit run app/streamlit_app.py                # dispatcher screen
pytest                                            # tests
```

## Repository layout

```
app/                 Streamlit dispatcher screen
data/raw/            raw CSVs (not committed)
docs/                decision log, model card, monitoring plan
notebooks/           investigation: EDA, grain, features, model, what-if
reports/             metrics.json, feature dictionary, charts
src/routesure/       pipeline: load, target, features, preprocess, train, evaluate, score
tests/               leakage and target tests (run on every push)
```

## Limitations
- The data is **synthetic**; real operations would have messier data and shifting patterns.
- The rupee value depends on the **intervention success rate**, which needs an A/B test to measure.
- The model ranks **risk**, not **who benefits most from a call**. An uplift model is the natural next step.
- Associations are not causes: e.g. rain and traffic forecasts both signal risk, but the model doesn't say why.

## Author
**Arsum Javaid** · [GitHub](https://github.com/arsumjavaid-cs)
