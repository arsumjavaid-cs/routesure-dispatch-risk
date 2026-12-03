# Monitoring plan

What we would watch once the ranked list is in daily use.

## Weekly checks
| What | Why | Act when |
|---|---|---|
| Precision of the daily top 15 (once outcomes close) | The core business metric | Below 45% for 2 weeks in a row (test: 52%) |
| Overall miss rate | The base rate the model was trained on | Moves more than 5 points from 26% |
| Average risk score of the daily top 15 | Early sign the inputs have shifted | Moves more than 10 points |
| Share of each depot in the top 15 | One depot dominating may mean a data problem there | Any depot above 30% |
| Missing forecasts / scans | Broken data feeds silently degrade features | Any day above 5% |

## Retraining
- Retrain monthly on a rolling window, with the same chronological split and leakage tests.
- Retrain immediately after a big change: new depot, new routing strategy, new service tier.

## Measuring the real value (A/B test)
1. For 4 weeks, randomly split each day's top-ranked promises into two halves.
2. Intervene on one half only.
3. Compare miss rates between the halves. The difference is the true intervention success rate.
4. Plug that rate into the what-if analysis to set the daily number of calls.

Record which stops received an intervention, so future training data separates "would have been late" from "was saved".
