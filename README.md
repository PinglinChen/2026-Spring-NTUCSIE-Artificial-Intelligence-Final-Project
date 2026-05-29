# linego-drl-dispatch

Data-driven Gymnasium-style simulator for LINEGO taxi dispatch optimization.

## What this repo contains

- Complete taxi dispatch simulation environment (`TaxiDispatchEnv`)
- Driver finite-state-machine (FSM)
- Request lifecycle simulation (pending/assigned/completed/cancelled)
- Gini coefficient fairness metric
- Data adapter for `trip_driver_log/*.parquet`
- Baseline policies (`nearest`, `fair`, `random`)
- Batch benchmark script and Streamlit demo UI

## Data source integrated

This simulator reads your provided dataset:

- `5.Taxi 派遣邏輯優化/trip_driver_log/*.parquet`

Mapped features used in simulation:

- Demand/location: `start_lat`, `start_lng`
- Trip profile: `distance`, `eta`, `surge_multiplier`
- Driver profile proxy: `did_hash`, `service_year`, `total_accept_7d`, `total_reject_7d`, `total_amount_7d`

## Project files

- `gymnasium_env_day1_4.py`: core simulator + data adapter + baseline policy
- `run_simulation_demo.py`: multi-episode benchmark runner
- `demo_frontend_streamlit.py`: quick demo frontend
- `simulator_report.md`: project report (Chinese)

## Requirements

Python 3.9+

Install packages:

```bash
pip install numpy pandas duckdb streamlit
```

Optional (if you want real `gymnasium` API runtime compatibility):

```bash
pip install gymnasium
```

## Quick start

Run baseline benchmark:

```bash
python3 run_simulation_demo.py
```

Run Streamlit demo UI:

```bash
streamlit run demo_frontend_streamlit.py
```

In the UI:

1. choose policy: `nearest` / `fair` / `random`
2. set simulation steps and seed
3. enable `Use trip_driver_log`
4. compare KPI curves and final metrics

## Environment design

### Action space

`Discrete(n_drivers + 1)`

- `0`: skip assignment
- `1..n_drivers`: assign first pending request to specified driver id

### Observation space

10-dim normalized vector:

1. idle ratio
2. to-pickup ratio
3. on-trip ratio
4. pending queue ratio
5. avg wait ratio
6. completed ratio
7. cancelled ratio
8. driver income gini
9. avg fatigue
10. avg accept rate (7d)

### Reward (current baseline)

Reward combines:

- completed bonus
- pending queue penalty
- cancellation penalty
- fairness penalty (income gini)
- assignment success bonus
- demand pressure penalty
- transition/rest penalty

## Demo recommendation

For presentation, use fixed seed and run three policies under identical conditions.
Compare:

- completed orders
- cancellation count
- avg wait time
- income gini
- utilization
- total revenue

This is enough to demonstrate:

- simulator validity
- dispatch tradeoff (efficiency vs fairness)
- DRL-ready environment

## Notes

- The environment includes a fallback if `gymnasium` is not installed.
- Data loading uses `duckdb`, so no `pyarrow` requirement.
- Current fare and ETA formulas are simulation-friendly approximations and can be recalibrated with real business rules.
