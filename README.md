# linego-drl-dispatch

This is the final project from Professor Wen-Huang Cheng's 2026 NTUCSIE "Artificial Intelligence" course.

A data-driven DRL simulator (Gymnasium-style environment) targeting the LINEGO dispatch scenario.

Won the **Top Prize** awarded by LINEGO (the project sponsor/company) for this final project. [Certificate](https://drive.google.com/file/d/1_6MKstTe0rEsPgnOyCxCaMiBGOrBEZpJ/view?usp=sharing)

<img src="assets/demo.gif" alt="Demo" width="92%">

## Project Contents

- Complete Taxi dispatch simulation environment (`TaxiDispatchEnv`)
- Driver finite state machine (FSM)
- Order lifecycle simulation (pending/assigned/completed/cancelled)
- Gini coefficient fairness metric
- `trip_driver_log/*.parquet` data adapter layer
- Baseline policies (`nearest`, `fair`, `random`)
- Batch benchmark scripts and Streamlit demo frontend

## Connected Data Sources

This project reads from the following directory:

- `5.Taxi 派遣邏輯優化/trip_driver_log/*.parquet`

Currently mapped fields:

- Demand/spatial distribution: `start_lat`, `start_lng`
- Trip features: `distance`, `eta`, `surge_multiplier`
- Driver feature proxies: `did_hash`, `service_year`, `total_accept_7d`, `total_reject_7d`, `total_amount_7d`

## File Descriptions

- `gymnasium_env_day1_4.py`: Core simulator + data adapter layer + baseline policy
- `run_simulation_demo.py`: Multi-round strategy comparison script
- `demo_frontend_streamlit.py`: Simple demo frontend
- `run_dqn.py`: Group 3 DQN training script
- `compare_dqn_vs_heuristics.py`: DQN vs. baseline policy comparison
- `streamlit.py` / `streamlit_all.py`: Integrated dashboard frontend
- `simulator_report.md`: Simulator implementation report
- `FINAL_PROJECT_REPORT.md`: Final project report draft
- `POSTER_WORKSHOP_GUIDE.md`: A0 poster and workshop presentation guide

## Requirements

- Python 3.9+

Install packages:

```bash
pip install numpy pandas duckdb streamlit plotly
```

Optional (for full Gymnasium runtime):

```bash
pip install gymnasium
```

## Quick Start

Run strategy comparison:

```bash
python3 run_simulation_demo.py
```

Launch demo frontend:

```bash
streamlit run demo_frontend_streamlit.py
```

Dashboard operations:

1. Select policy: `nearest` / `fair` / `random`
2. Set simulation steps, seed, and grid resolution
3. If parquet is available, check `使用 trip_driver_log`
4. Use the **時間重播** slider on the left, or press **▶ 一鍵播放動畫** to replay heatmap and driver map
5. Optional **策略 A/B 對比** (compare nearest vs. fair with same seed)
6. Tabs: heatmap (idle / pending / D̂ / gap), driver FSM map, Lorenz + Gini, Sankey, time-series KPI

## Environment Design

### Action Space

`Discrete(top_k_candidates + 1)`

- `0`: No dispatch this step, or random exploration among Top-K candidates by the environment
- `1..top_k_candidates`: Assign the foremost pending order to the `action - 1`-th candidate driver among Top-K

### Observation Space

Currently a 15-dimensional normalized vector:

1. Idle ratio
2. To-pickup ratio
3. On-trip ratio
4. Pending queue ratio
5. Average waiting time ratio
6. Completed order ratio
7. Cancelled order ratio
8. Driver income Gini coefficient
9. Average fatigue value
10. Average acceptance rate (7d)
11. D_hat average demand prediction
12. Distance from nearest idle driver to pending order
13. Demand density in the pending order's grid
14. Recent demand hotspot density
15. Variance of distances from idle drivers to pending orders

### Reward (current baseline)

Composed of the following:

- Completion reward
- Queue waiting penalty
- Cancellation penalty
- Fairness penalty (Gini coefficient)
- Dispatch success reward
- Demand pressure penalty
- State transition/rest penalty

## Demo Suggestions

For demonstrations, fix the same seed and compare three strategies under identical conditions:

- completed
- cancelled
- avg wait
- income gini
- utilization
- revenue
- total reward

This clearly demonstrates:

- Whether the simulator is effective
- Efficiency vs. fairness trade-off
- DRL improvement or trade-off relative to baselines

## Notes

- If `gymnasium` is not installed, the project can still run in fallback mode.
- Parquet reading uses `duckdb`; `pyarrow` is not a required dependency.
- Fare and ETA formulas are currently simulated approximations and can be recalibrated with actual business rules.