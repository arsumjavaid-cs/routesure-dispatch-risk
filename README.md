# RouteSure: Dispatch Risk Model

**Which delivery promises will break, and which 15 should the dispatch team try to save today?**

RouteSure is a fictional last-mile delivery company with 8 depots in India. About 1 in 4 deliveries misses its promised deadline, and the dispatch team can make only 15 proactive interventions a day (₹120 each, versus ₹350 for a missed promise).

This project builds a leakage-safe model that scores every delivery promise the moment its van leaves the depot, and ranks them so the team works on the riskiest first.

## Headline result (test period: Jan–Jun 2026)

| | Today's rule ("Priority first, then crowded routes") | Model |
|---|---|---|
| Real misses in the daily top 15 | 5.7 | **7.8** (+38%) |
| Wasted calls in the daily top 15 | 9.3 | **7.2** (−23%) |
| ROC-AUC | 0.64 | **0.75** |
| Net value per day (70% call success) | −₹412 | **+₹112** |

**≈ ₹1.9 lakh per year** more than today's rule at a 70% intervention success rate (range ₹1.4–2.7 lakh for 50–100%).

## Project status

- [x] Investigation notebook (`notebooks/01_investigation.ipynb`)
- [ ] Reusable pipeline in `src/routesure/` (load, target, features)
- [ ] Leakage tests
- [ ] Training, evaluation and daily scoring scripts
- [ ] Streamlit dispatcher app
- [ ] Model card and decision log

## Repository layout

```
data/raw/            raw CSVs (not committed, see data/README.md)
notebooks/           investigation notebook: EDA, grain, features, model, what-if
src/routesure/       reusable pipeline code
tests/               leakage and data tests
app/                 dispatcher dashboard
reports/             figures and feature dictionary
docs/                decisions, model card, monitoring plan
models/              saved model files (not committed)
```

## How to run

```bash
git clone https://github.com/arsumjavaid-cs/routesure-dispatch-risk.git
cd routesure-dispatch-risk
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# put the 14 CSVs in data/raw/
jupyter notebook notebooks/01_investigation.ipynb
```

## Data

All data is synthetic, generated for a case study. See [`data/README.md`](data/README.md).

## Author

Arsum Javaid · [GitHub](https://github.com/arsumjavaid-cs)
