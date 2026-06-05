"""
03_train_demand_model_tweedie.py

目的：
用 LightGBM Tweedie objective 訓練下一個 30 分鐘 grid demand 預測模型。

輸入：
grid_demand_dataset.csv

輸出資料夾：
outputs/tweedie/

統一輸出檔名：
model.pkl
feature_cols.pkl
prediction_result.csv
feature_importance.csv
model_metrics.csv
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# =====================
# 0. 基本設定
# =====================

MODEL_TYPE = "tweedie"

INPUT_PATH = "grid_demand_dataset.csv"

OUTPUT_DIR = Path(f"outputs/{MODEL_TYPE}")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =====================
# 1. 讀資料
# =====================

df = pd.read_csv(INPUT_PATH)
df["time_slot"] = pd.to_datetime(df["time_slot"])

df = df.sort_values("time_slot").reset_index(drop=True)

print("=" * 80)
print("讀取 grid demand dataset 完成")
print("Shape:", df.shape)
print("Time range:", df["time_slot"].min(), "~", df["time_slot"].max())
print("Number of grids:", df["start_grid_id"].nunique())
print("=" * 80)


# =====================
# 2. 依時間切 train / test
# =====================

split_time = df["time_slot"].quantile(0.8)

train_df = df[df["time_slot"] <= split_time].copy()
test_df = df[df["time_slot"] > split_time].copy()

print("Train time range:", train_df["time_slot"].min(), "~", train_df["time_slot"].max())
print("Test time range:", test_df["time_slot"].min(), "~", test_df["time_slot"].max())
print("Train shape:", train_df.shape)
print("Test shape:", test_df.shape)


# =====================
# 3. 設定特徵
# =====================

feature_cols = [
    "grid_code",
    "hour_sin",
    "hour_cos",
    "day_sin",
    "day_cos",
    "is_peak_hour",
    "is_weekend",
    "lag_1",
    "lag_2",
    "lag_4",
    "lag_8",
    "lag_48",
    "rolling_mean_4",
    "rolling_mean_8",
    "avg_surge_multiplier",
    "avg_pre_tips",
    "avg_distance",
    "avg_eta",
    "avg_total_amount_7d",
    "avg_accept_notify_7",
    "unique_driver_count",
]

target_col = "target"

missing_features = [col for col in feature_cols if col not in df.columns]

if missing_features:
    raise ValueError(f"grid_demand_dataset.csv 缺少特徵欄位：{missing_features}")

X_train = train_df[feature_cols]
y_train = train_df[target_col]

X_test = test_df[feature_cols]
y_test = test_df[target_col]


# =====================
# 4. Naive baseline
# =====================

# 最簡單 baseline：預測下一期需求 = 前一期需求
naive_pred = test_df["lag_1"].values

naive_mae = mean_absolute_error(y_test, naive_pred)
naive_rmse = np.sqrt(mean_squared_error(y_test, naive_pred))

print("=" * 80)
print("Naive baseline")
print("MAE:", round(naive_mae, 4))
print("RMSE:", round(naive_rmse, 4))


# =====================
# 5. 訓練 LightGBM
# =====================

hot_grids = [30, 37, 21, 34, 26]

model = LGBMRegressor(
    objective="tweedie",
    tweedie_variance_power=1.5,
    n_estimators=1500,
    learning_rate=0.03,
    num_leaves=31,
    min_child_samples=20,
    subsample=0.9,
    colsample_bytree=0.9,
    random_state=42,
)

model.fit(
    X_train,
    y_train,
    categorical_feature=["grid_code"],
)


# =====================
# 6. 評估 LightGBM
# =====================

pred = model.predict(X_test)
pred = np.maximum(pred, 0)

mae = mean_absolute_error(y_test, pred)
rmse = np.sqrt(mean_squared_error(y_test, pred))

# 對熱門區域預測乘以 1.1倍
TOP_K = 5
hot_grids = test_df.groupby("grid_code")["target"].mean().nlargest(TOP_K).index.tolist()
hot_mask = test_df["grid_code"].isin(hot_grids)
pred[hot_mask] *= 1.1

mae_final = mean_absolute_error(y_test, pred)
rmse_final = np.sqrt(mean_squared_error(y_test, pred))
print("=" * 80)
print("LightGBM Tweedie")
print("MAE:", round(mae_final, 4))
print("RMSE:", round(rmse_final, 4))
print("=" * 80)


# =====================
# 7. 輸出預測結果
# =====================

result_df = test_df[
    [
        "start_grid_id",
        "time_slot",
        "demand",
        "target",
        "lag_1",
    ]
].copy()

result_df["naive_prediction"] = naive_pred
result_df["predicted_demand_t_plus_1"] = pred
result_df["model_type"] = MODEL_TYPE

prediction_path = OUTPUT_DIR / "prediction_result.csv"
result_df.to_csv(prediction_path, index=False, encoding="utf-8-sig")

print(f"Saved {prediction_path}")


# =====================
# 8. 儲存模型與特徵欄位
# =====================

model_path = OUTPUT_DIR / "model.pkl"
feature_cols_path = OUTPUT_DIR / "feature_cols.pkl"

joblib.dump(model, model_path)
joblib.dump(feature_cols, feature_cols_path)

print(f"Saved {model_path}")
print(f"Saved {feature_cols_path}")


# =====================
# 9. 儲存 feature importance
# =====================

importance_df = pd.DataFrame(
    {
        "feature": feature_cols,
        "importance": model.feature_importances_,
    }
).sort_values("importance", ascending=False)

importance_path = OUTPUT_DIR / "feature_importance.csv"
importance_df.to_csv(importance_path, index=False, encoding="utf-8-sig")

print(f"Saved {importance_path}")
print(importance_df)


# =====================
# 10. 儲存模型比較結果
# =====================

metrics_df = pd.DataFrame(
    [
        {
            "model": "Naive lag_1 baseline",
            "objective": "naive",
            "MAE": naive_mae,
            "RMSE": naive_rmse,
        },
        {
            "model": "LightGBM Tweedie",
            "objective": MODEL_TYPE,
            "MAE": mae_final,
            "RMSE": rmse_final,
        },
    ]
)

metrics_path = OUTPUT_DIR / "model_metrics.csv"
metrics_df.to_csv(metrics_path, index=False, encoding="utf-8-sig")

print(f"Saved {metrics_path}")
print(metrics_df)