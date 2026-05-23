"""
05_plot_results.py

目的：
把模型結果畫成簡單圖表，方便放報告或簡報。

輸入：
prediction_result.csv
feature_importance.csv

輸出：
prediction_sample_plot.png
feature_importance_plot.png
"""

import matplotlib.pyplot as plt
import pandas as pd


# =====================
# 1. 預測結果折線圖
# =====================

pred_df = pd.read_csv("prediction_result.csv")
pred_df["time_slot"] = pd.to_datetime(pred_df["time_slot"])

# 選一個 grid 畫圖
grid_id = pred_df["start_grid_id"].iloc[0]
plot_df = pred_df[pred_df["start_grid_id"] == grid_id].copy()
plot_df = plot_df.sort_values("time_slot").head(96)  # 大約一天，15 分鐘 x 96

plt.figure(figsize=(12, 5))
plt.plot(plot_df["time_slot"], plot_df["target"], label="Actual demand")
plt.plot(plot_df["time_slot"], plot_df["predicted_demand_t_plus_1"], label="Predicted demand")
plt.xlabel("Time")
plt.ylabel("Demand")
plt.title(f"Actual vs Predicted Demand, Grid {grid_id}")
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.savefig("prediction_sample_plot.png", dpi=200)
plt.close()

print("Saved prediction_sample_plot.png")


# =====================
# 2. Feature importance 圖
# =====================

importance_df = pd.read_csv("feature_importance.csv")
importance_df = importance_df.sort_values("importance", ascending=True)

plt.figure(figsize=(8, 6))
plt.barh(importance_df["feature"], importance_df["importance"])
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.title("LightGBM Feature Importance")
plt.tight_layout()
plt.savefig("feature_importance_plot.png", dpi=200)
plt.close()

print("Saved feature_importance_plot.png")
