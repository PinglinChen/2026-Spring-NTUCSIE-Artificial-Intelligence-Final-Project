from __future__ import annotations

from pathlib import Path
from typing import Dict, List

try:
    import streamlit as st
except ImportError:
    raise SystemExit("streamlit not installed. Run: pip install streamlit && streamlit run demo_frontend_streamlit.py")

from gymnasium_env_day1_4 import TaxiDispatchEnv, TripDriverLogAdapter, select_action


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_GLOB = str(PROJECT_ROOT / "5.Taxi 派遣邏輯優化" / "trip_driver_log" / "*.parquet")


def run_once(policy: str, n_steps: int, seed: int, use_real_data: bool) -> List[Dict[str, float]]:
    adapter = TripDriverLogAdapter(DATA_GLOB, sample_rows=100000) if use_real_data else None
    env = TaxiDispatchEnv(n_drivers=80, max_steps=n_steps, seed=seed, data_adapter=adapter)
    env.reset(seed=seed)

    history: List[Dict[str, float]] = []
    for _ in range(n_steps):
        action = select_action(env, policy=policy)
        _, _, terminated, truncated, info = env.step(action)
        history.append(info)
        if terminated or truncated:
            break
    return history


def main() -> None:
    st.set_page_config(page_title="Taxi Dispatch Demo", layout="wide")
    st.title("LINEGO Taxi Dispatch Simulator")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        policy = st.selectbox("Dispatch Policy", ["nearest", "fair", "random"], index=0)
    with col2:
        steps = st.slider("Simulation Steps", min_value=120, max_value=1200, value=480, step=60)
    with col3:
        seed = st.number_input("Seed", min_value=0, max_value=9999, value=42, step=1)
    with col4:
        use_real_data = st.checkbox("Use trip_driver_log", value=True)

    if st.button("Run Simulation"):
        with st.spinner("Running simulation..."):
            history = run_once(policy=policy, n_steps=int(steps), seed=int(seed), use_real_data=use_real_data)

        latest = history[-1]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Completed", int(latest["completed"]))
        k2.metric("Cancelled", int(latest["cancelled"]))
        k3.metric("Avg Wait", "%.2f" % latest["avg_wait_completed"])
        k4.metric("Gini", "%.3f" % latest["income_gini"])

        c1, c2 = st.columns(2)
        with c1:
            st.line_chart({
                "completed": [x["completed"] for x in history],
                "cancelled": [x["cancelled"] for x in history],
                "pending": [x["pending"] for x in history],
            })
        with c2:
            st.line_chart({
                "avg_wait": [x["avg_wait_completed"] for x in history],
                "gini": [x["income_gini"] for x in history],
                "utilization": [x["driver_utilization"] for x in history],
            })


if __name__ == "__main__":
    main()
