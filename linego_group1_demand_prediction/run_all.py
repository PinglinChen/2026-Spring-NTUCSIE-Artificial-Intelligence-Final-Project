"""
run_all.py

一次跑完整真實資料 pipeline：
1. 建立 grid demand dataset
2. 訓練 LightGBM
3. 畫圖

注意：
現在已經有真實 parquet，所以不要再跑 01_generate_synthetic_linego_data.py
"""

import subprocess
import sys


scripts = [
    "02_build_grid_demand_dataset.py",
    "03_train_demand_model.py",
    "05_plot_results.py",
]

for script in scripts:
    print("=" * 80)
    print(f"Running {script}")
    print("=" * 80)

    result = subprocess.run([sys.executable, script])

    if result.returncode != 0:
        raise RuntimeError(f"{script} 執行失敗，請檢查錯誤訊息。")

print("=" * 80)
print("全部完成！")
print("=" * 80)