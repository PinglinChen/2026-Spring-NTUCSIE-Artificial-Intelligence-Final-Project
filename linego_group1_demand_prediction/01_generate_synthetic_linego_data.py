"""
01_generate_synthetic_linego_data.py

目的：
生成一份欄位名稱與 LINEGO 真實資料相同的 synthetic trip-level dataset。
真實資料還沒拿到前，可以先用這份假資料跑完整個 pipeline。

輸出：
synthetic_linego_trips.csv
"""

import hashlib
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)


# =====================
# 1. 基本設定
# =====================

N = 50000
START_DATE = datetime(2026, 5, 1)
NUM_DAYS = 14

# 模擬台北 / 新北幾個熱門行政區
TOWN_INFO = {
    "信義區": {
        "county": "台北市",
        "lat": 25.0330,
        "lng": 121.5654,
        "grid_id": 1001,
        "weight": 0.25,
    },
    "大安區": {
        "county": "台北市",
        "lat": 25.0262,
        "lng": 121.5435,
        "grid_id": 1002,
        "weight": 0.22,
    },
    "中正區": {
        "county": "台北市",
        "lat": 25.0478,
        "lng": 121.5170,
        "grid_id": 1003,
        "weight": 0.18,
    },
    "松山區": {
        "county": "台北市",
        "lat": 25.0492,
        "lng": 121.5777,
        "grid_id": 1004,
        "weight": 0.15,
    },
    "板橋區": {
        "county": "新北市",
        "lat": 25.0143,
        "lng": 121.4638,
        "grid_id": 1005,
        "weight": 0.12,
    },
    "新店區": {
        "county": "新北市",
        "lat": 24.9675,
        "lng": 121.5410,
        "grid_id": 1006,
        "weight": 0.08,
    },
}

TOWNS = list(TOWN_INFO.keys())
TOWN_PROBS = np.array([TOWN_INFO[t]["weight"] for t in TOWNS])
TOWN_PROBS = TOWN_PROBS / TOWN_PROBS.sum()

VEHICLE_TYPES = ["一般計程車", "多元計程車", "豪華車"]
VEHICLE_PROBS = [0.75, 0.20, 0.05]

NUM_DRIVERS = 1200
DRIVER_IDS = np.arange(1, NUM_DRIVERS + 1)


# =====================
# 2. 工具函數
# =====================

def sample_datetime() -> datetime:
    """生成具有尖峰效果的叫車時間。"""
    day_offset = np.random.randint(0, NUM_DAYS)

    hour_probs = np.ones(24)
    hour_probs[7:10] *= 3.0      # 早高峰
    hour_probs[17:21] *= 4.0     # 晚高峰
    hour_probs[22:24] *= 1.8     # 夜間需求
    hour_probs = hour_probs / hour_probs.sum()

    hour = np.random.choice(np.arange(24), p=hour_probs)
    minute = np.random.randint(0, 60)
    second = np.random.randint(0, 60)

    return START_DATE + timedelta(
        days=int(day_offset),
        hours=int(hour),
        minutes=int(minute),
        seconds=int(second),
    )


def sample_town():
    town = np.random.choice(TOWNS, p=TOWN_PROBS)
    info = TOWN_INFO[town]
    return town, info


def sample_lat_lng(base_lat: float, base_lng: float):
    """在行政區中心附近加一點 noise，生成經緯度。"""
    lat = base_lat + np.random.normal(0, 0.006)
    lng = base_lng + np.random.normal(0, 0.006)
    return lat, lng


def haversine_km(lat1, lng1, lat2, lng2) -> float:
    """計算兩個經緯度之間的球面距離，單位 km。"""
    earth_radius_km = 6371
    lat1, lng1, lat2, lng2 = map(np.radians, [lat1, lng1, lat2, lng2])
    dlat = lat2 - lat1
    dlng = lng2 - lng1
    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin(dlng / 2) ** 2
    )
    c = 2 * np.arcsin(np.sqrt(a))
    return earth_radius_km * c


def hash_driver_id(driver_id: int) -> int:
    """模擬 SHA256 雜湊後的匿名 driver_id。"""
    text = str(driver_id).encode("utf-8")
    hashed = hashlib.sha256(text).hexdigest()
    return int(hashed[:12], 16)


# =====================
# 3. 生成假資料
# =====================

rows = []

for i in range(N):
    request_time = sample_datetime()

    start_town, start_info = sample_town()
    end_town, end_info = sample_town()

    start_lat, start_lng = sample_lat_lng(start_info["lat"], start_info["lng"])
    end_lat, end_lng = sample_lat_lng(end_info["lat"], end_info["lng"])

    # 行程距離：上車點到下車點
    trip_distance = haversine_km(start_lat, start_lng, end_lat, end_lng)
    trip_distance = max(trip_distance, np.random.uniform(0.5, 2.0))

    # distance 欄位：乘客與司機距離，不是行程距離
    pickup_distance = np.random.exponential(scale=0.8)
    pickup_distance = min(pickup_distance, 5.0)

    eta = pickup_distance / 25 * 60 + np.random.normal(2, 1)
    eta = max(eta, 1)

    hour = request_time.hour
    is_peak = int((7 <= hour <= 9) or (17 <= hour <= 20))

    surge_multiplier = np.random.choice(
        [1.0, 1.1, 1.2, 1.3, 1.5],
        p=[0.65, 0.15, 0.10, 0.07, 0.03],
    )

    if is_peak:
        surge_multiplier = max(surge_multiplier, np.random.choice([1.1, 1.2, 1.3]))

    pre_tips = np.random.choice(
        [0, 10, 20, 30, 50],
        p=[0.75, 0.08, 0.08, 0.06, 0.03],
    )

    base_fare = 85
    estimate_amount = base_fare + trip_distance * 28 + eta * 2 + pre_tips
    estimate_amount = estimate_amount * surge_multiplier + np.random.normal(0, 15)
    estimate_amount = max(estimate_amount, 85)

    driver_raw_id = np.random.choice(DRIVER_IDS)
    driver_hash_id = hash_driver_id(driver_raw_id)

    age = np.random.randint(25, 66)
    service_year = min(np.random.poisson(6), max(age - 20, 1))

    total_notify_7d = np.random.randint(20, 160)
    accept_rate = np.random.beta(7, 3)
    total_accept_7d = int(total_notify_7d * accept_rate)
    total_reject_7d = total_notify_7d - total_accept_7d
    accept_notify_7 = total_accept_7d / total_notify_7d if total_notify_7d > 0 else 0

    avg_amount_7d = np.random.normal(260, 60)
    avg_amount_7d = max(avg_amount_7d, 100)

    total_amount_7d = int(avg_amount_7d * total_accept_7d)

    vehicle_type = np.random.choice(VEHICLE_TYPES, p=VEHICLE_PROBS)
    is_next_trip = np.random.choice([0, 1], p=[0.85, 0.15])

    rows.append(
        {
            "trip_id": i + 1,
            "start_county": start_info["county"],
            "start_town": start_town,
            "start_grid_id": start_info["grid_id"],
            "end_county": end_info["county"],
            "end_town": end_town,
            "end_grid_id": end_info["grid_id"],
            "start_lat": round(start_lat, 6),
            "start_lng": round(start_lng, 6),
            "estimate_amount": str(int(round(estimate_amount, 0))),
            "driver_id": driver_hash_id,
            "surge_multiplier": round(float(surge_multiplier), 2),
            "pre_tips": int(pre_tips),
            "distance": round(float(pickup_distance), 3),
            "is_next_trip": int(is_next_trip),
            "eta": round(float(eta), 2),
            "vehicle_type": vehicle_type,
            "age": int(age),
            "service_year": int(service_year),
            "total_amount_7d": int(total_amount_7d),
            "avg_amount_7d": round(float(avg_amount_7d), 2),
            "total_notify_7d": float(total_notify_7d),
            "total_reject_7d": int(total_reject_7d),
            "total_accept_7d": int(total_accept_7d),
            "accept_notify_7": round(float(accept_notify_7), 4),
            "datetime": request_time,
        }
    )

df = pd.DataFrame(rows)
df = df.sort_values("datetime").reset_index(drop=True)

output_path = "synthetic_linego_trips.csv"
df.to_csv(output_path, index=False, encoding="utf-8-sig")

print(df.head())
print(df.dtypes)
print(f"Saved {output_path}")
print("Shape:", df.shape)
