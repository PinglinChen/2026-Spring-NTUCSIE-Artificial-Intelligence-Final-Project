from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd

from linego_group1_demand_prediction.demand_predictor import DemandPredictor


ROOT = Path(__file__).resolve().parent
G1_DIR = ROOT / "linego_group1_demand_prediction"


def build_state_from_dataset(ts: datetime, top_k: int = 30) -> pd.DataFrame:
    df = pd.read_csv(G1_DIR / "grid_demand_dataset_real.csv")
    df["time_slot"] = pd.to_datetime(df["time_slot"])

    window = df[df["time_slot"] <= ts].sort_values("time_slot").groupby("start_grid_id").tail(1)
    if len(window) > top_k:
        window = window.sort_values("demand", ascending=False).head(top_k)
    return window


def main() -> None:
    predictor = DemandPredictor.from_dir(G1_DIR)

    ts = datetime(2025, 7, 15, 18, 0, 0)
    state_df = build_state_from_dataset(ts, top_k=20)

    out = predictor.predict_next_demand(state_df)
    cols = ["start_grid_id", "time_slot", "demand", "predicted_demand_t_plus_1"]
    print(out[cols].head(20).to_string(index=False))


if __name__ == "__main__":
    main()
