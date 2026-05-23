"""
04_demand_predictor.py

目的：
提供給組別二 Gymnasium simulator 呼叫的 demand prediction function。

使用方式：
from 04_demand_predictor import predict_next_demand

注意：
Python 檔名如果前面有數字，不能直接 import。
正式使用時可把檔名改成 demand_predictor.py。
"""

import joblib
import numpy as np
import pandas as pd


MODEL_PATH = "linego_demand_lgbm.pkl"
FEATURE_COLS_PATH = "feature_cols.pkl"


model = joblib.load(MODEL_PATH)
feature_cols = joblib.load(FEATURE_COLS_PATH)


def predict_next_demand(state_df: pd.DataFrame) -> pd.DataFrame:
    """
    給組別二 Gymnasium simulator 呼叫。

    Parameters
    ----------
    state_df : pd.DataFrame
        必須包含 feature_cols.pkl 裡列出的所有欄位。
        例如：
        grid_code, hour_sin, hour_cos, day_sin, day_cos,
        lag_1, lag_2, lag_4, rolling_mean_4,
        avg_surge_multiplier, avg_pre_tips, avg_distance, avg_eta,
        avg_total_amount_7d, avg_accept_notify_7, unique_driver_count

    Returns
    -------
    pd.DataFrame
        原本 state_df 加上一欄 predicted_demand_t_plus_1
    """

    missing_cols = [col for col in feature_cols if col not in state_df.columns]
    if missing_cols:
        raise ValueError(f"state_df 缺少以下欄位：{missing_cols}")

    X = state_df[feature_cols]
    pred = model.predict(X)
    pred = np.maximum(pred, 0)

    result = state_df.copy()
    result["predicted_demand_t_plus_1"] = pred

    return result


if __name__ == "__main__":
    # 簡單測試：用 prediction_result.csv 的格式不夠完整，
    # 所以正式測試請用 grid_demand_dataset.csv 取最後幾列。
    df = pd.read_csv("grid_demand_dataset.csv")
    sample_state = df.tail(10).copy()

    output = predict_next_demand(sample_state)
    print(output[["start_grid_id", "time_slot", "predicted_demand_t_plus_1"]])
