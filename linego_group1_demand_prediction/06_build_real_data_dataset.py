from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import duckdb


ROOT = Path(__file__).resolve().parent
PARQUET_GLOB = ROOT.parent / "5.Taxi 派遣邏輯優化" / "trip_driver_log" / "*.parquet"
OUTPUT_PATH = ROOT / "grid_demand_dataset_real.csv"
TIME_FREQ = "15min"
SAMPLE_ROWS = 2_000_000


def main() -> None:
    con = duckdb.connect()
    query = f"""
    SELECT
        trip_id,
        start_grid_id,
        datetime,
        estimate_amount,
        surge_multiplier,
        pre_tips,
        distance,
        eta,
        did_hash AS driver_id,
        total_amount_7d,
        accept_notify_7
    FROM read_parquet('{PARQUET_GLOB.as_posix()}')
    WHERE start_grid_id IS NOT NULL
      AND datetime IS NOT NULL
    USING SAMPLE reservoir({SAMPLE_ROWS} ROWS)
    """
    df = con.execute(query).df()

    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    df["estimate_amount"] = pd.to_numeric(df["estimate_amount"], errors="coerce")

    numeric_cols = [
        "surge_multiplier",
        "pre_tips",
        "distance",
        "eta",
        "total_amount_7d",
        "accept_notify_7",
    ]
    for c in numeric_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=["start_grid_id", "datetime"])
    df["time_slot"] = df["datetime"].dt.floor(TIME_FREQ)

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

    all_grids = grid_df["start_grid_id"].unique()
    all_times = pd.date_range(grid_df["time_slot"].min(), grid_df["time_slot"].max(), freq=TIME_FREQ)
    full_index = pd.MultiIndex.from_product([all_grids, all_times], names=["start_grid_id", "time_slot"])
    grid_df = grid_df.set_index(["start_grid_id", "time_slot"]).reindex(full_index).reset_index()

    fill_cols = [
        "demand",
        "avg_estimate_amount",
        "avg_surge_multiplier",
        "avg_pre_tips",
        "avg_distance",
        "avg_eta",
        "avg_total_amount_7d",
        "avg_accept_notify_7",
        "unique_driver_count",
    ]
    for c in fill_cols:
        grid_df[c] = grid_df[c].fillna(0)

    grid_df["hour"] = grid_df["time_slot"].dt.hour
    grid_df["day_of_week"] = grid_df["time_slot"].dt.dayofweek
    grid_df["hour_sin"] = np.sin(2 * np.pi * grid_df["hour"] / 24)
    grid_df["hour_cos"] = np.cos(2 * np.pi * grid_df["hour"] / 24)
    grid_df["day_sin"] = np.sin(2 * np.pi * grid_df["day_of_week"] / 7)
    grid_df["day_cos"] = np.cos(2 * np.pi * grid_df["day_of_week"] / 7)

    grid_df = grid_df.sort_values(["start_grid_id", "time_slot"])
    grid_df["lag_1"] = grid_df.groupby("start_grid_id")["demand"].shift(1)
    grid_df["lag_2"] = grid_df.groupby("start_grid_id")["demand"].shift(2)
    grid_df["lag_4"] = grid_df.groupby("start_grid_id")["demand"].shift(4)
    grid_df["rolling_mean_4"] = (
        grid_df.groupby("start_grid_id")["demand"].shift(1).rolling(window=4, min_periods=1).mean().reset_index(level=0, drop=True)
    )
    grid_df["target"] = grid_df.groupby("start_grid_id")["demand"].shift(-1)

    grid_df = grid_df.dropna().reset_index(drop=True)
    grid_df["grid_code"] = grid_df["start_grid_id"].astype("category").cat.codes

    grid_df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
    print("Saved", OUTPUT_PATH)
    print("Shape", grid_df.shape)


if __name__ == "__main__":
    main()
