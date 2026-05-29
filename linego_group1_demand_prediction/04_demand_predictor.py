"""
04_demand_predictor.py

目的：
提供給組別二 Gymnasium simulator 呼叫的 demand prediction function。

目前設定：
- Top 50 grids
- 30-minute interval
- 預測下一個 30 分鐘需求

使用方式：
from demand_predictor import predict_next_demand

注意：
正式使用時，建議把檔名改成 demand_predictor.py，
因為 Python 檔名開頭是數字時，不方便 import。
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
        每一列代表一個 grid 在目前 time_slot 的狀態。
        必須包含 feature_cols.pkl 裡列出的所有欄位。

    Required columns 通常包含：
        grid_code,
        hour_sin, hour_cos,
        day_sin, day_cos,
        is_peak_hour, is_weekend,
        lag_1, lag_2, lag_4, lag_8, lag_48,
        rolling_mean_4, rolling_mean_8,
        avg_surge_multiplier,
        avg_pre_tips,
        avg_distance,
        avg_eta,
        avg_total_amount_7d,
        avg_accept_notify_7,
        unique_driver_count

    Returns
    -------
    pd.DataFrame
        原本 state_df 加上一欄 predicted_demand_t_plus_1
    """

    missing_cols = [col for col in feature_cols if col not in state_df.columns]

    if missing_cols:
        raise ValueError(
            "state_df 缺少模型需要的欄位："
            f"{missing_cols}\n"
            "請確認 simulator 傳入的 state_df 是否與 feature_cols.pkl 一致。"
        )

    X = state_df[feature_cols]

    pred = model.predict(X)
    pred = np.maximum(pred, 0)

    result = state_df.copy()
    result["predicted_demand_t_plus_1"] = pred

    return result


def get_required_features():
    """
    回傳模型需要的 feature 欄位。
    給組別二確認 simulator state_df 需要提供哪些欄位。
    """
    return feature_cols


if __name__ == "__main__":
    # 用 grid_demand_dataset.csv 最後幾筆做簡單測試
    df = pd.read_csv("grid_demand_dataset.csv")

    sample_state = df.tail(10).copy()

    output = predict_next_demand(sample_state)

    print("模型需要的欄位：")
    print(get_required_features())

    print("\n預測結果：")
    print(
        output[
            [
                "start_grid_id",
                "time_slot",
                "predicted_demand_t_plus_1",
            ]
        ]
    )