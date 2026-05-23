"""
run_all.py

一次跑完整組別一 pipeline：

1. 生成 synthetic LINEGO trip-level data
2. 建立 grid-time demand dataset
3. 訓練 LightGBM demand model
4. 畫圖

執行方式：
python run_all.py
"""

import subprocess
import sys


scripts = [
    "01_generate_synthetic_linego_data.py",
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
