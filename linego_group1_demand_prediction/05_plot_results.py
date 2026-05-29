"""
05_plot_results.py

目的：
把模型結果畫成圖表，方便放報告或簡報。

輸入：
prediction_result.csv
feature_importance.csv

輸出：
prediction_sample_plot.png
aggregate_prediction_plot.png
feature_importance_plot.png
"""

import matplotlib.pyplot as plt
import pandas as pd


# =====================
# 1. 讀取預測結果
# =====================

pred_df = pd.read_csv("prediction_result.csv")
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

print("選到的熱門 grid:", best_grid_id)
print("該 grid 測試集總需求:", grid_summary.iloc[0])

plot_df = pred_df[pred_df["start_grid_id"] == best_grid_id].copy()
plot_df = plot_df.sort_values("time_slot")

# 找出 actual demand 最大的時間點
peak_time = plot_df.loc[plot_df["target"].idxmax(), "time_slot"]

# 畫 peak_time 前後各 12 小時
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
plt.title(f"Actual vs Predicted Demand, Grid {best_grid_id}")
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.savefig("prediction_sample_plot.png", dpi=200)
plt.close()

print("Saved prediction_sample_plot.png")


# =====================
# 3. Aggregate demand：Top 50 grids 總需求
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

# 選一段總需求最高附近的時間畫圖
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
plt.title("Aggregate Actual vs Predicted Demand across Top Grids")
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.savefig("aggregate_prediction_plot.png", dpi=200)
plt.close()

print("Saved aggregate_prediction_plot.png")


# =====================
# 4. Feature importance 圖
# =====================

importance_df = pd.read_csv("feature_importance.csv")
importance_df = importance_df.sort_values("importance", ascending=True)

plt.figure(figsize=(9, 7))

plt.barh(
    importance_df["feature"],
    importance_df["importance"],
)

plt.xlabel("Importance")
plt.ylabel("Feature")
plt.title("LightGBM Feature Importance")
plt.tight_layout()
plt.savefig("feature_importance_plot.png", dpi=200)
plt.close()

print("Saved feature_importance_plot.png")


# =====================
# 5. 印出簡單摘要
# =====================

print("=" * 80)
print("Aggregate demand summary")
print(agg_df[["actual_total_demand", "predicted_total_demand"]].describe())
print("=" * 80)