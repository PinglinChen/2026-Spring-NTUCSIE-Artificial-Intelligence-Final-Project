from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable

import joblib
import numpy as np
import pandas as pd


@dataclass
class DemandPredictor:
    """Import-friendly predictor for Group-2/3 integration."""

    model_path: Path
    feature_cols_path: Path

    def __post_init__(self) -> None:
        self.model = joblib.load(self.model_path)
        self.feature_cols = joblib.load(self.feature_cols_path)

    @classmethod
    def from_dir(cls, model_dir: str | Path) -> "DemandPredictor":
        d = Path(model_dir)
        return cls(
            model_path=d / "linego_demand_lgbm.pkl",
            feature_cols_path=d / "feature_cols.pkl",
        )

    def predict_next_demand(self, state_df: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in self.feature_cols if c not in state_df.columns]
        if missing:
            raise ValueError(f"state_df missing columns: {missing}")
        x = state_df[self.feature_cols]
        pred = self.model.predict(x)
        out = state_df.copy()
        out["predicted_demand_t_plus_1"] = np.maximum(pred, 0)
        return out

    def predict_dict(self, state_df: pd.DataFrame, grid_col: str = "start_grid_id") -> Dict[str, float]:
        pred_df = self.predict_next_demand(state_df)
        grouped = pred_df.groupby(grid_col)["predicted_demand_t_plus_1"].mean()
        return {str(k): float(v) for k, v in grouped.items()}


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    predictor = DemandPredictor.from_dir(root)
    df = pd.read_csv(root / "grid_demand_dataset.csv")
    test = df.tail(12)
    print(predictor.predict_next_demand(test)[["start_grid_id", "time_slot", "predicted_demand_t_plus_1"]].head())
