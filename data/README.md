# Data

The project uses 14 synthetic CSV tables from the RouteSure case study (a fictional Indian last-mile delivery company).
No real customer, courier or company data is included.

Raw files are **not committed** to this repository. To run the project, place these files in `data/raw/`:

| File | Rows | One row is |
|---|---:|---|
| `consignments.csv` | 46,628 | one customer delivery promise |
| `dispatch_runs.csv` | 4,200 | one van/route leaving a depot |
| `dispatch_stops.csv` | 46,628 | one planned stop on a route |
| `parcels.csv` | 66,276 | one physical box |
| `scan_events.csv` | 332,705 | one barcode scan (contains duplicates) |
| `forecast_updates.csv` | 5,116 | one weather/traffic forecast issued for a route |
| `maintenance_events.csv` | 1,333 | one completed vehicle service |
| `delivery_attempts.csv` | 48,379 | one delivery attempt (after departure) |
| `delivery_outcomes.csv` | 46,628 | final result of a promise (after departure) |
| `route_incidents.csv` | 434 | one disruption on a route (after departure) |
| `depots.csv` | 8 | one depot |
| `drivers.csv` | 280 | one driver |
| `vehicles.csv` | 200 | one vehicle |
| `zones.csv` | 40 | one delivery zone |

Tables marked "after departure" are never used as model inputs; `delivery_outcomes` is used only to build the target and past-performance history.
