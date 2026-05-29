from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

try:
    from lightgbm import LGBMRegressor
    HAS_LGBM = True
except Exception:
    HAS_LGBM = False


ROOT = Path(__file__).resolve().parent
INPUT_PATH = ROOT / "grid_demand_dataset_real.csv"
MODEL_PATH = ROOT / "linego_demand_lgbm.pkl"
FEATURE_COLS_PATH = ROOT / "feature_cols.pkl"


def main() -> None:
    df = pd.read_csv(INPUT_PATH)
    df["time_slot"] = pd.to_datetime(df["time_slot"])
    df = df.sort_values("time_slot").reset_index(drop=True)

    split_time = df["time_slot"].quantile(0.8)
    train_df = df[df["time_slot"] <= split_time].copy()
    test_df = df[df["time_slot"] > split_time].copy()

    feature_cols = [
        "grid_code",
        "hour_sin",
        "hour_cos",
        "day_sin",
        "day_cos",
        "lag_1",
        "lag_2",
        "lag_4",
        "rolling_mean_4",
        "avg_surge_multiplier",
        "avg_pre_tips",
        "avg_distance",
        "avg_eta",
        "avg_total_amount_7d",
        "avg_accept_notify_7",
        "unique_driver_count",
    ]

    x_train = train_df[feature_cols]
    y_train = train_df["target"]
    x_test = test_df[feature_cols]
    y_test = test_df["target"]

    if HAS_LGBM:
        model = LGBMRegressor(
            objective="regression",
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=20,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=42,
        )
        model.fit(x_train, y_train, categorical_feature=["grid_code"])
    else:
        model = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
        model.fit(x_train, y_train)

    pred = np.maximum(model.predict(x_test), 0)
    mae = mean_absolute_error(y_test, pred)
    rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
    print("MAE", round(float(mae), 4), "RMSE", round(rmse, 4), "model", type(model).__name__)

    result = test_df[["start_grid_id", "time_slot", "demand", "target"]].copy()
    result["predicted_demand_t_plus_1"] = pred
    result.to_csv(ROOT / "prediction_result_real.csv", index=False, encoding="utf-8-sig")

    joblib.dump(model, MODEL_PATH)
    joblib.dump(feature_cols, FEATURE_COLS_PATH)
    print("Saved", MODEL_PATH)


if __name__ == "__main__":
    main()
