"""
05_plot_results.py

目的：
把模型結果畫成圖表，方便放報告或簡報。

目前支援：
- regression 結果：outputs/regression/
- poisson 結果：outputs/poisson/

未來若新增其他模型，只要符合以下資料夾結構即可：
outputs/{MODEL_TYPE}/prediction_result.csv
outputs/{MODEL_TYPE}/feature_importance.csv

輸出：
outputs/{MODEL_TYPE}/plots/
"""

from pathlib import Path
import os

import matplotlib.pyplot as plt
import pandas as pd


# =====================
# 0. 選擇要畫哪個模型
# =====================

MODEL_TYPE = os.environ.get("MODEL_TYPE", "regression")

INPUT_DIR = Path(f"outputs/{MODEL_TYPE}")
PREDICTION_FILE = INPUT_DIR / "prediction_result.csv"
IMPORTANCE_FILE = INPUT_DIR / "feature_importance.csv"

PLOT_DIR = INPUT_DIR / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)


if not PREDICTION_FILE.exists():
    raise FileNotFoundError(f"找不到預測結果檔案：{PREDICTION_FILE}")

if not IMPORTANCE_FILE.exists():
    raise FileNotFoundError(f"找不到 feature importance 檔案：{IMPORTANCE_FILE}")


# =====================
# 1. 讀取預測結果
# =====================

pred_df = pd.read_csv(PREDICTION_FILE)
pred_df["time_slot"] = pd.to_datetime(pred_df["time_slot"])


# =====================
# 2. 單一熱門 grid：Actual vs Predicted
# =====================

grid_summary = (
    pred_df.groupby("start_grid_id")["target"]
    .sum()
    .sort_values(ascending=False)
)

best_grid_id = grid_summary.index[0]

print("使用模型:", MODEL_TYPE)
print("選到的熱門 grid:", best_grid_id)
print("該 grid 測試集總需求:", grid_summary.iloc[0])

plot_df = pred_df[pred_df["start_grid_id"] == best_grid_id].copy()
plot_df = plot_df.sort_values("time_slot")

peak_time = plot_df.loc[plot_df["target"].idxmax(), "time_slot"]

start_time = peak_time - pd.Timedelta(hours=12)
end_time = peak_time + pd.Timedelta(hours=12)

plot_df = plot_df[
    (plot_df["time_slot"] >= start_time)
    & (plot_df["time_slot"] <= end_time)
].copy()

plt.figure(figsize=(12, 5))

plt.plot(
    plot_df["time_slot"],
    plot_df["target"],
    label="Actual demand",
    marker="o",
    linewidth=1.5,
)

plt.plot(
    plot_df["time_slot"],
    plot_df["predicted_demand_t_plus_1"],
    label="Predicted demand",
    marker="o",
    linewidth=1.5,
)

plt.xlabel("Time")
plt.ylabel("Demand")
plt.title(f"Actual vs Predicted Demand, Grid {best_grid_id} ({MODEL_TYPE})")
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()

single_plot_path = PLOT_DIR / "prediction_sample_plot.png"
plt.savefig(single_plot_path, dpi=200)
plt.close()

print(f"Saved {single_plot_path}")


# =====================
# 3. Aggregate demand：Top grids 總需求
# =====================

agg_df = (
    pred_df.groupby("time_slot")
    .agg(
        actual_total_demand=("target", "sum"),
        predicted_total_demand=("predicted_demand_t_plus_1", "sum"),
        naive_total_demand=("naive_prediction", "sum"),
    )
    .reset_index()
)

peak_time = agg_df.loc[agg_df["actual_total_demand"].idxmax(), "time_slot"]

start_time = peak_time - pd.Timedelta(days=2)
end_time = peak_time + pd.Timedelta(days=2)

agg_plot_df = agg_df[
    (agg_df["time_slot"] >= start_time)
    & (agg_df["time_slot"] <= end_time)
].copy()

plt.figure(figsize=(12, 5))

plt.plot(
    agg_plot_df["time_slot"],
    agg_plot_df["actual_total_demand"],
    label="Actual total demand",
    linewidth=1.8,
)

plt.plot(
    agg_plot_df["time_slot"],
    agg_plot_df["predicted_total_demand"],
    label="Predicted total demand",
    linewidth=1.8,
)

plt.plot(
    agg_plot_df["time_slot"],
    agg_plot_df["naive_total_demand"],
    label="Naive baseline",
    linewidth=1.2,
    linestyle="--",
)

plt.xlabel("Time")
plt.ylabel("Total Demand")
plt.title(f"Aggregate Actual vs Predicted Demand across Top Grids ({MODEL_TYPE})")
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()

aggregate_plot_path = PLOT_DIR / "aggregate_prediction_plot.png"
plt.savefig(aggregate_plot_path, dpi=200)
plt.close()

print(f"Saved {aggregate_plot_path}")


# =====================
# 4. Feature importance 圖
# =====================

importance_df = pd.read_csv(IMPORTANCE_FILE)
importance_df = importance_df.sort_values("importance", ascending=True)

plt.figure(figsize=(9, 7))

plt.barh(
    importance_df["feature"],
    importance_df["importance"],
)

plt.xlabel("Importance")
plt.ylabel("Feature")
plt.title(f"LightGBM Feature Importance ({MODEL_TYPE})")
plt.tight_layout()

importance_plot_path = PLOT_DIR / "feature_importance_plot.png"
plt.savefig(importance_plot_path, dpi=200)
plt.close()

print(f"Saved {importance_plot_path}")


# =====================
# 5. 印出簡單摘要
# =====================

print("=" * 80)
print("Aggregate demand summary")
print(agg_df[["actual_total_demand", "predicted_total_demand"]].describe())
print("=" * 80)