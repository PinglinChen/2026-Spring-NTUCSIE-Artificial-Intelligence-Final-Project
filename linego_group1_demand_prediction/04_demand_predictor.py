"""
04_demand_predictor.py

目的：
提供給組別二 Gymnasium simulator 呼叫的 demand prediction function。

目前支援：
- regression 模型：outputs/regression/
- poisson 模型：outputs/poisson/

未來若新增其他模型，只要符合以下資料夾結構即可：
outputs/{MODEL_TYPE}/model.pkl
outputs/{MODEL_TYPE}/feature_cols.pkl

使用方式：
1. 預設使用 regression：
   python 04_demand_predictor.py

2. 使用 poisson：
   MODEL_TYPE=poisson python 04_demand_predictor.py

3. 在其他程式中使用：
   from demand_predictor import predict_next_demand
"""

from pathlib import Path
import os

import joblib
import numpy as np
import pandas as pd


# =====================
# 0. 選擇模型版本
# =====================

MODEL_TYPE = os.environ.get("MODEL_TYPE", "regression")

OUTPUT_DIR = Path(f"outputs/{MODEL_TYPE}")
MODEL_PATH = OUTPUT_DIR / "model.pkl"
FEATURE_COLS_PATH = OUTPUT_DIR / "feature_cols.pkl"


if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"找不到模型檔案：{MODEL_PATH}\n"
        "請先執行對應的訓練程式，例如：\n"
        "python 03_train_demand_model.py\n"
        "或\n"
        "python 03_train_demand_model_poisson.py"
    )

if not FEATURE_COLS_PATH.exists():
    raise FileNotFoundError(
        f"找不到 feature 欄位檔案：{FEATURE_COLS_PATH}\n"
        "請先執行對應的訓練程式。"
    )


model = joblib.load(MODEL_PATH)
feature_cols = joblib.load(FEATURE_COLS_PATH)


# =====================
# 1. 對外提供的 function
# =====================

def predict_next_demand(state_df: pd.DataFrame) -> pd.DataFrame:
    """
    給組別二 Gymnasium simulator 呼叫。

    Parameters
    ----------
    state_df : pd.DataFrame
        每一列代表一個 grid 在目前 time_slot 的狀態。
        必須包含 feature_cols.pkl 裡列出的所有欄位。

    Returns
    -------
    pd.DataFrame
        原本 state_df 加上：
        - predicted_demand_t_plus_1
        - model_type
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
    result["model_type"] = MODEL_TYPE

    return result


def get_required_features():
    """
    回傳模型需要的 feature 欄位。
    給組別二確認 simulator state_df 需要提供哪些欄位。
    """
    return feature_cols


def get_model_info():
    """
    回傳目前載入的模型資訊。
    """
    return {
        "model_type": MODEL_TYPE,
        "output_dir": str(OUTPUT_DIR),
        "model_path": str(MODEL_PATH),
        "feature_cols_path": str(FEATURE_COLS_PATH),
        "num_features": len(feature_cols),
        "feature_cols": feature_cols,
    }


# =====================
# 2. 本檔案單獨執行時的測試
# =====================

if __name__ == "__main__":
    print("=" * 80)
    print("Demand predictor test")
    print("=" * 80)

    info = get_model_info()

    print("目前使用模型：", info["model_type"])
    print("模型路徑：", info["model_path"])
    print("Feature 欄位路徑：", info["feature_cols_path"])

    print("\n模型需要的欄位：")
    print(get_required_features())

    dataset_path = Path("grid_demand_dataset.csv")

    if not dataset_path.exists():
        raise FileNotFoundError(
            "找不到 grid_demand_dataset.csv。\n"
            "請先執行 python 02_build_grid_demand_dataset.py"
        )

    df = pd.read_csv(dataset_path)

    sample_state = df.tail(10).copy()

    output = predict_next_demand(sample_state)

    print("\n預測結果：")
    print(
        output[
            [
                "start_grid_id",
                "time_slot",
                "predicted_demand_t_plus_1",
                "model_type",
            ]
        ]
    )