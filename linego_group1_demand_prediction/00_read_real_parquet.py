# 00_read_real_parquet.py

import pandas as pd
from pathlib import Path

# =====================
# 1. 設定資料路徑
# =====================

DATA_PATH = Path("data/trip_driver_log_000000000019.parquet")



# =====================
# 2. 檢查檔案是否存在
# =====================

print("=" * 80)
print("檢查資料路徑")
print("=" * 80)

print("目前設定的資料路徑：")
print(DATA_PATH)

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"找不到檔案：{DATA_PATH}\n"
        "請確認 parquet 檔案是不是放在 data/ 資料夾裡，"
        "或是跟這支 Python 檔案放在同一層。"
    )


# =====================
# 3. 讀取 parquet
# =====================

df = pd.read_parquet(DATA_PATH)

print("\n" + "=" * 80)
print("資料讀取成功")
print("=" * 80)


# =====================
# 4. 基本檢查
# =====================

print("\n資料形狀 shape:")
print(df.shape)

print("\n欄位名稱 columns:")
print(df.columns.tolist())

print("\n前 5 筆資料:")
print(df.head())

print("\n資料型態 dtypes:")
print(df.dtypes)

print("\n缺失值 missing values:")
print(df.isna().sum())


# =====================
# 5. 檢查 datetime 欄位
# =====================

if "datetime" in df.columns:
    print("\ndatetime 欄位範圍:")

    # 這份資料的 datetime 應該已經是時間格式
    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")

    print("最小時間:", df["datetime"].min())
    print("最大時間:", df["datetime"].max())

    print("\ndatetime 轉換後型態:")
    print(df["datetime"].dtype)
else:
    print("\n資料中沒有 datetime 欄位")


# =====================
# 6. 額外檢查幾個重要欄位
# =====================

important_cols = [
    "is_next_trip",
    "start_county",
    "end_county",
    "vehicle_type",
    "accept_notify_7",
]

for col in important_cols:
    if col in df.columns:
        print("\n" + "=" * 80)
        print(f"{col} 分布")
        print("=" * 80)
        print(df[col].value_counts(dropna=False).head(20))


# =====================
# 7. 輸出一份 sample csv，方便檢查
# =====================

output_path = "real_data_sample_019.csv"

# 不建議直接輸出全部，因為這份有 20 多萬列，CSV 會很大
df.to_csv(output_path, index=False, encoding="utf-8-sig")

print("\n" + "=" * 80)
print("輸出完成")
print("=" * 80)
print(f"已輸出前 1000 筆資料到：{output_path}")