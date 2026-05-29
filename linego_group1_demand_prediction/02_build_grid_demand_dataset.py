"""
02_build_grid_demand_dataset.py

目的：
將真實 LINEGO parquet trip-level 訂單資料
轉成 grid-time-level 的需求預測資料。

設定：
- 只保留訂單數前 50 個熱門 grid
- 使用 30 分鐘作為 time slot
- 預測下一個 30 分鐘需求

輸入：
data/ 資料夾底下所有 .parquet 檔案

輸出：
grid_demand_dataset.csv
grid_code_mapping.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd


# =====================
# 0. 基本設定
# =====================

DATA_DIR = Path("data")
OUTPUT_PATH = "grid_demand_dataset.csv"
GRID_MAPPING_PATH = "grid_code_mapping.csv"

TOP_N_GRIDS = 50
TIME_FREQ = "30min"


# =====================
# 1. 工具函數
# =====================

def parse_estimate_amount(value):
    """
    將 estimate_amount 轉成數字。

    真實資料可能長這樣：
    - "155"
    - "120,131,140"
    - 空值

    如果是 "120,131,140"，就取平均。
    """
    if pd.isna(value):
        return np.nan

    text = str(value).strip()

    if text == "":
        return np.nan

    parts = text.split(",")

    nums = []
    for part in parts:
        try:
            nums.append(float(part))
        except ValueError:
            pass

    if len(nums) == 0:
        return np.nan

    return float(np.mean(nums))


# =====================
# 2. 讀取 data/ 內所有 parquet
# =====================

parquet_files = sorted(DATA_DIR.glob("*.parquet"))

if len(parquet_files) == 0:
    raise FileNotFoundError(f"{DATA_DIR} 裡面找不到任何 parquet 檔案")

df_list = []

for file in parquet_files:
    print(f"Reading {file}")
    temp_df = pd.read_parquet(file)
    temp_df["source_file"] = file.name
    df_list.append(temp_df)

df = pd.concat(df_list, ignore_index=True)

print("=" * 80)
print("讀取 parquet 完成")
print("資料形狀:", df.shape)
print("欄位:", df.columns.tolist())
print("=" * 80)


# =====================
# 3. 欄位名稱整理
# =====================

# 真實資料是 did_hash，不是 driver_id
if "did_hash" in df.columns and "driver_id" not in df.columns:
    df = df.rename(columns={"did_hash": "driver_id"})


# =====================
# 4. 必要欄位檢查
# =====================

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
# 5. 型態清理
# =====================

df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")

df["estimate_amount_numeric"] = df["estimate_amount"].apply(parse_estimate_amount)

numeric_cols = [
    "surge_multiplier",
    "pre_tips",
    "distance",
    "eta",
    "total_amount_7d",
    "avg_amount_7d",
    "total_notify_7d",
    "total_reject_7d",
    "total_accept_7d",
    "accept_notify_7",
]

for col in numeric_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")


# =====================
# 6. 移除關鍵欄位缺失
# =====================

before_rows = len(df)

df = df.dropna(
    subset=[
        "trip_id",
        "start_grid_id",
        "datetime",
    ]
).copy()

after_rows = len(df)

print(f"移除 datetime/start_grid_id/trip_id 缺失資料：{before_rows - after_rows} 筆")


# =====================
# 7. 只保留 Top N 熱門 grid
# =====================

top_grids = (
    df["start_grid_id"]
    .value_counts()
    .head(TOP_N_GRIDS)
    .index
)

df = df[df["start_grid_id"].isin(top_grids)].copy()

print(f"只保留訂單數前 {TOP_N_GRIDS} 個 grid")
print("保留後資料形狀:", df.shape)
print("保留後 grid 數:", df["start_grid_id"].nunique())


# =====================
# 8. 補值
# =====================

df["estimate_amount_numeric"] = df["estimate_amount_numeric"].fillna(0)

fill_zero_cols = [
    "surge_multiplier",
    "pre_tips",
    "distance",
    "eta",
    "total_amount_7d",
    "avg_amount_7d",
    "total_notify_7d",
    "total_reject_7d",
    "total_accept_7d",
    "accept_notify_7",
]

for col in fill_zero_cols:
    if col in df.columns:
        df[col] = df[col].fillna(0)


# =====================
# 9. 建立 30 分鐘 time slot
# =====================

df["time_slot"] = df["datetime"].dt.floor(TIME_FREQ)


# =====================
# 10. 聚合成 grid-time level
# =====================

grid_df = (
    df.groupby(["start_grid_id", "time_slot"])
    .agg(
        demand=("trip_id", "count"),
        avg_estimate_amount=("estimate_amount_numeric", "mean"),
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

print("聚合後 grid-time rows:", grid_df.shape)


# =====================
# 11. 補齊所有 grid x time_slot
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

grid_df["demand"] = grid_df["demand"].fillna(0)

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
# 12. 時間週期特徵 Cyclic Time Encoding
# =====================

grid_df["hour"] = grid_df["time_slot"].dt.hour
grid_df["day_of_week"] = grid_df["time_slot"].dt.dayofweek

grid_df["hour_sin"] = np.sin(2 * np.pi * grid_df["hour"] / 24)
grid_df["hour_cos"] = np.cos(2 * np.pi * grid_df["hour"] / 24)

grid_df["day_sin"] = np.sin(2 * np.pi * grid_df["day_of_week"] / 7)
grid_df["day_cos"] = np.cos(2 * np.pi * grid_df["day_of_week"] / 7)

grid_df["is_peak_hour"] = grid_df["hour"].isin([7, 8, 9, 17, 18, 19, 20]).astype(int)
grid_df["is_weekend"] = grid_df["day_of_week"].isin([5, 6]).astype(int)


# =====================
# 13. Lag features
# =====================

grid_df = grid_df.sort_values(["start_grid_id", "time_slot"])

# 在 30 分鐘粒度下：
# lag_1 = 前 30 分鐘
# lag_2 = 前 1 小時
# lag_4 = 前 2 小時
# lag_8 = 前 4 小時
# lag_48 = 前一天同時段
grid_df["lag_1"] = grid_df.groupby("start_grid_id")["demand"].shift(1)
grid_df["lag_2"] = grid_df.groupby("start_grid_id")["demand"].shift(2)
grid_df["lag_4"] = grid_df.groupby("start_grid_id")["demand"].shift(4)
grid_df["lag_8"] = grid_df.groupby("start_grid_id")["demand"].shift(8)
grid_df["lag_48"] = grid_df.groupby("start_grid_id")["demand"].shift(48)

# rolling mean
# rolling_mean_4 = 過去 2 小時平均
# rolling_mean_8 = 過去 4 小時平均
grid_df["rolling_mean_4"] = (
    grid_df.groupby("start_grid_id")["demand"]
    .transform(lambda x: x.shift(1).rolling(window=4, min_periods=1).mean())
)

grid_df["rolling_mean_8"] = (
    grid_df.groupby("start_grid_id")["demand"]
    .transform(lambda x: x.shift(1).rolling(window=8, min_periods=1).mean())
)

# target：下一個 30 分鐘需求
grid_df["target"] = grid_df.groupby("start_grid_id")["demand"].shift(-1)


# =====================
# 14. 移除 lag / target 造成的缺值
# =====================

grid_df = grid_df.dropna().reset_index(drop=True)


# =====================
# 15. grid 編碼
# =====================

grid_df["grid_code"] = grid_df["start_grid_id"].astype("category").cat.codes


# =====================
# 16. 輸出
# =====================

grid_df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

grid_code_mapping = (
    grid_df[["start_grid_id", "grid_code"]]
    .drop_duplicates()
    .sort_values("grid_code")
)

grid_code_mapping.to_csv(GRID_MAPPING_PATH, index=False, encoding="utf-8-sig")

print("=" * 80)
print(f"Saved {OUTPUT_PATH}")
print("Shape:", grid_df.shape)
print(grid_df.head())
print("=" * 80)

print("demand summary:")
print(grid_df["demand"].describe())

print("\ntarget summary:")
print(grid_df["target"].describe())

print("\ntime range:")
print(grid_df["time_slot"].min(), "~", grid_df["time_slot"].max())

print("\nnumber of grids:")
print(grid_df["start_grid_id"].nunique())

zero_ratio = (grid_df["demand"] == 0).mean()
target_zero_ratio = (grid_df["target"] == 0).mean()

print("\ndemand = 0 ratio:", round(zero_ratio, 4))
print("target = 0 ratio:", round(target_zero_ratio, 4))