"""
03_train_demand_model.py

目的：
用 LightGBM 訓練下一個 15 分鐘 grid demand 預測模型。

輸入：
grid_demand_dataset.csv

輸出：
linego_demand_lgbm.pkl
feature_cols.pkl
grid_code_mapping.csv
prediction_result.csv
feature_importance.csv
"""

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


INPUT_PATH = "grid_demand_dataset.csv"


# =====================
# 1. 讀資料
# =====================

df = pd.read_csv(INPUT_PATH)
df["time_slot"] = pd.to_datetime(df["time_slot"])

df = df.sort_values("time_slot").reset_index(drop=True)


# =====================
# 2. 依時間切 train / test
# =====================

# 不要 random split，因為時間序列預測應該用前面時間訓練，後面時間測試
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

target_col = "target"

X_train = train_df[feature_cols]
y_train = train_df[target_col]

X_test = test_df[feature_cols]
y_test = test_df[target_col]


# =====================
# 4. 訓練 LightGBM
# =====================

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

model.fit(
    X_train,
    y_train,
    categorical_feature=["grid_code"],
)


# =====================
# 5. 評估
# =====================

pred = model.predict(X_test)
pred = np.maximum(pred, 0)  # 需求量不應該是負數

mae = mean_absolute_error(y_test, pred)
rmse = np.sqrt(mean_squared_error(y_test, pred))

print("MAE:", round(mae, 4))
print("RMSE:", round(rmse, 4))


# =====================
# 6. 輸出預測結果
# =====================

result_df = test_df[
    ["start_grid_id", "time_slot", "demand", "target"]
].copy()

result_df["predicted_demand_t_plus_1"] = pred
result_df.to_csv("prediction_result.csv", index=False, encoding="utf-8-sig")

print("Saved prediction_result.csv")


# =====================
# 7. 儲存模型與欄位
# =====================

joblib.dump(model, "linego_demand_lgbm.pkl")
joblib.dump(feature_cols, "feature_cols.pkl")

print("Saved linego_demand_lgbm.pkl")
print("Saved feature_cols.pkl")


# =====================
# 8. 儲存 grid mapping，方便給組別二對接
# =====================

grid_code_mapping = (
    df[["start_grid_id", "grid_code"]]
    .drop_duplicates()
    .sort_values("grid_code")
    .reset_index(drop=True)
)

grid_code_mapping.to_csv("grid_code_mapping.csv", index=False, encoding="utf-8-sig")

print("Saved grid_code_mapping.csv")


# =====================
# 9. Feature importance
# =====================

importance_df = pd.DataFrame(
    {
        "feature": feature_cols,
        "importance": model.feature_importances_,
    }
).sort_values("importance", ascending=False)

importance_df.to_csv("feature_importance.csv", index=False, encoding="utf-8-sig")

print("Saved feature_importance.csv")
print(importance_df)
