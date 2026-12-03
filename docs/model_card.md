# Model card: RouteSure dispatch risk model

## What it does
Gives each delivery promise (consignment) a probability of missing its promised deadline, calculated when the van leaves the depot. The probabilities are used to **rank** the day's promises so a dispatch team with limited capacity works on the riskiest first.

## Intended use
- Prioritising proactive interventions (call the customer, verify the address, escalate a stop).
- Deciding how many interventions a day are worth making.

## Not intended for
- **Judging or penalising drivers.** Driver history and training band are risk signals for a stop, not performance ratings.
- Promising customers a delivery time.
- Explaining *why* deliveries are late (the model finds associations, not causes).

## Data
- 14 synthetic tables from a fictional Indian last-mile operator: 46,628 consignments, 4,200 routes, 8 depots, Jan 2025 – Jun 2026.
- One row per consignment; target `missed` = delivered after the deadline or never delivered (26.1% overall).

## Model
- Logistic regression (scikit-learn, L2, C = 1.0) on 46 features: time pressure, route workload, address and zone, parcel, weather forecast, vehicle, driver, depot scans, and past miss rates.
- Preprocessing (median fill-in, dummy columns, scaling) is fitted on training data only.

## Evaluation
- Train: Jan–Dec 2025 (31,705 rows). Test: Jan–Jun 2026 (14,923 rows, 167 days).
- ROC-AUC 0.747 (supervisor rule: 0.635).
- Daily top 15: 7.8 real misses (52% precision) vs 5.7 for the rule (38%).
- Consistent across groups: AUC 0.72 in each service tier; 0.73–0.77 in each depot.

## Limitations and risks
- Synthetic data; performance on real operations is unknown.
- The value estimate assumes an intervention success rate that has not been measured.
- If interventions start working, future outcomes change, and the model must be retrained on data that records which stops were contacted.
- Deliveries that are risky but can't be helped by a call still get ranked highly; an uplift model would address this.
