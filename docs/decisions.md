# Decision log

Each major choice, the alternatives considered, and why.

## 1. Prediction grain: one row per consignment, scored at actual departure
- **Alternatives:** one row per route; one row per parcel.
- **Why:** the supervisor's action (call a customer, verify an address) is about one customer promise. Route-level labels are almost always "some stop missed"; parcel-level rows double-count one promise.

## 2. Target: promise missed = delivered after deadline OR never delivered
- **Why:** returned and undeliverable consignments are broken promises from the customer's point of view.

## 3. Prediction time = `actual_departure_at`
- **Why:** this is when the manifest reaches the controller. Anything recorded after it (attempts, incidents, outcomes, later forecasts, later scans) is excluded from features.

## 4. Chronological split: train 2025, test Jan–Jun 2026
- **Why:** new dispatches are always in the future; a random split leaks route-day information (shared driver, weather, delay) between train and test.

## 5. Headline metric: precision of the daily top 15
- **Why:** capacity is fixed at 15 interventions a day, so the question is how many of those 15 are real risks, not overall recall.

## 6. Model: logistic regression
- **Alternatives:** gradient-boosted trees.
- **Why:** easy to explain (each feature has one weight), fast, and a strong baseline. Each prediction's reasons come directly from weight × value. Trees are the next experiment.

## 7. History features use only resolved cases
- **How:** `merge_asof` with `allow_exact_matches=False` picks running totals of cases closed strictly before the departure. Fewer than 20 past cases → treated as unknown.
- **Why:** using outcomes not yet known at departure would leak the future.

## 8. Depot scan timing instead of "missing scan" flags
- **Why:** every parcel has SORTED and LOADED scans before departure, so a "missing scan" flag is always 0. The time between the last scan and departure does carry signal.

## 9. Fixed tie-break for the supervisor rule
- **Why:** the rule gives many promises the same score. Sorting by consignment ID before ranking makes the baseline repeatable.
