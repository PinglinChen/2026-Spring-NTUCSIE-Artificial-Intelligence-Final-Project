"""
02_build_grid_demand_dataset.py

目的：
將 trip-level 訂單資料轉成 grid-time-level 的需求預測資料。

輸入：
synthetic_linego_trips.csv
或之後替換成真實 LINEGO data csv。

輸出：
grid_demand_dataset.csv
"""

import numpy as np
import pandas as pd


INPUT_PATH = "synthetic_linego_trips.csv"
OUTPUT_PATH = "grid_demand_dataset.csv"
TIME_FREQ = "15min"


# =====================
# 1. 讀取資料
# =====================

df = pd.read_csv(INPUT_PATH)

# datetime 欄位轉成 timestamp
df["datetime"] = pd.to_datetime(df["datetime"])

# estimate_amount 真實資料型態是 STRING，所以這裡轉成數字
df["estimate_amount"] = pd.to_numeric(df["estimate_amount"], errors="coerce")

# 基本防呆：確認必要欄位存在
required_cols = [
    "trip_id",
    "start_grid_id",
    "datetime",
    "estimate_amount",
    "surge_multiplier",
    "pre_tips",
    "distance",
    "eta",
    "driver_id",
    "total_amount_7d",
    "accept_notify_7",
]

missing_cols = [col for col in required_cols if col not in df.columns]
if missing_cols:
    raise ValueError(f"缺少必要欄位：{missing_cols}")


# =====================
# 2. 建立 15 分鐘 time slot
# =====================

df["time_slot"] = df["datetime"].dt.floor(TIME_FREQ)


# =====================
# 3. 聚合成 grid-time level
# =====================

grid_df = (
    df.groupby(["start_grid_id", "time_slot"])
    .agg(
        demand=("trip_id", "count"),
        avg_estimate_amount=("estimate_amount", "mean"),
        avg_surge_multiplier=("surge_multiplier", "mean"),
        avg_pre_tips=("pre_tips", "mean"),
        avg_distance=("distance", "mean"),
        avg_eta=("eta", "mean"),
        avg_total_amount_7d=("total_amount_7d", "mean"),
        avg_accept_notify_7=("accept_notify_7", "mean"),
        unique_driver_count=("driver_id", "nunique"),
    )
    .reset_index()
)


# =====================
# 4. 補齊所有 grid x time_slot
# =====================

all_grids = grid_df["start_grid_id"].unique()
all_times = pd.date_range(
    grid_df["time_slot"].min(),
    grid_df["time_slot"].max(),
    freq=TIME_FREQ,
)

full_index = pd.MultiIndex.from_product(
    [all_grids, all_times],
    names=["start_grid_id", "time_slot"],
)

grid_df = (
    grid_df.set_index(["start_grid_id", "time_slot"])
    .reindex(full_index)
    .reset_index()
)

# 沒有訂單的區間，demand 補 0
grid_df["demand"] = grid_df["demand"].fillna(0)

# 其他平均欄位沒有資料時先補 0
fill_cols = [
    "avg_estimate_amount",
    "avg_surge_multiplier",
    "avg_pre_tips",
    "avg_distance",
    "avg_eta",
    "avg_total_amount_7d",
    "avg_accept_notify_7",
    "unique_driver_count",
]

for col in fill_cols:
    grid_df[col] = grid_df[col].fillna(0)


# =====================
# 5. 時間週期特徵 Cyclic Time Encoding
# =====================

grid_df["hour"] = grid_df["time_slot"].dt.hour
grid_df["day_of_week"] = grid_df["time_slot"].dt.dayofweek

grid_df["hour_sin"] = np.sin(2 * np.pi * grid_df["hour"] / 24)
grid_df["hour_cos"] = np.cos(2 * np.pi * grid_df["hour"] / 24)

grid_df["day_sin"] = np.sin(2 * np.pi * grid_df["day_of_week"] / 7)
grid_df["day_cos"] = np.cos(2 * np.pi * grid_df["day_of_week"] / 7)


# =====================
# 6. Lag features
# =====================

grid_df = grid_df.sort_values(["start_grid_id", "time_slot"])

# 前 15 分鐘、前 30 分鐘、前 1 小時需求
grid_df["lag_1"] = grid_df.groupby("start_grid_id")["demand"].shift(1)
grid_df["lag_2"] = grid_df.groupby("start_grid_id")["demand"].shift(2)
grid_df["lag_4"] = grid_df.groupby("start_grid_id")["demand"].shift(4)

# 也可以加 rolling mean，讓模型看到近期趨勢
grid_df["rolling_mean_4"] = (
    grid_df.groupby("start_grid_id")["demand"]
    .shift(1)
    .rolling(window=4, min_periods=1)
    .mean()
    .reset_index(level=0, drop=True)
)

# target：下一個 15 分鐘的需求
grid_df["target"] = grid_df.groupby("start_grid_id")["demand"].shift(-1)

# 移除因為 lag / target 產生的缺值
grid_df = grid_df.dropna().reset_index(drop=True)

# grid 編碼
grid_df["grid_code"] = grid_df["start_grid_id"].astype("category").cat.codes


# =====================
# 7. 輸出
# =====================

grid_df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

print(grid_df.head())
print(f"Saved {OUTPUT_PATH}")
print("Shape:", grid_df.shape)
