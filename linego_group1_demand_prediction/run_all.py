"""
run_all.py

一次跑完整真實資料 pipeline。

支援四種模式：

1. regression
   建立 grid demand dataset
   訓練 LightGBM regression
   畫 regression 圖

2. poisson
   建立 grid demand dataset
   訓練 LightGBM poisson
   畫 poisson 圖

3. tweedie
   建立 grid demand dataset
   訓練 LightGBM tweedie
   畫 tweedie 圖

4. all
   建立 grid demand dataset
   訓練 regression + poisson + tweedie
   分別畫 regression + poisson + tweedie 圖

使用方式：

python run_all.py regression
python run_all.py poisson
python run_all.py tweedie
python run_all.py all

如果不輸入參數，預設跑 regression。

如果已經有 grid_demand_dataset.csv，不想重跑 02：

python run_all.py regression --skip-build
python run_all.py poisson --skip-build
python run_all.py tweedie --skip-build
python run_all.py all --skip-build
"""

import argparse
import os
import subprocess
import sys


def run_script(script_name, env=None):
    """
    執行單一 Python script。
    如果 script 執行失敗，就中止整個 pipeline。
    """
    print("=" * 80)
    print(f"Running {script_name}")
    print("=" * 80)

    result = subprocess.run(
        [sys.executable, script_name],
        env=env,
    )

    if result.returncode != 0:
        raise RuntimeError(f"{script_name} 執行失敗，請檢查錯誤訊息。")


def run_plot(model_type):
    """
    執行 05_plot_results.py，並用環境變數指定模型類型。
    """
    env = os.environ.copy()
    env["MODEL_TYPE"] = model_type
    run_script("05_plot_results.py", env=env)


def main():
    parser = argparse.ArgumentParser(
        description="Run LINEGO group1 demand prediction pipeline."
    )

    parser.add_argument(
        "model",
        nargs="?",
        default="regression",
        choices=["regression", "poisson", "tweedie", "both", "all"],
        help="選擇要跑的模型：regression, poisson, tweedie, both, or all。預設是 regression。",
    )

    parser.add_argument(
        "--skip-build",
        action="store_true",
        help="跳過 02_build_grid_demand_dataset.py，直接使用現有 grid_demand_dataset.csv。",
    )

    args = parser.parse_args()

    model_type = args.model

    print("=" * 80)
    print("LINEGO Group1 Demand Prediction Pipeline")
    print(f"Selected model: {model_type}")
    print(f"Skip build dataset: {args.skip_build}")
    print("=" * 80)

    # 1. 建立 grid demand dataset
    if not args.skip_build:
        run_script("02_build_grid_demand_dataset.py")
    else:
        print("Skip 02_build_grid_demand_dataset.py")

    # 2. 訓練模型 + 畫圖
    if model_type == "regression":
        run_script("03_train_demand_model.py")
        run_plot("regression")

    elif model_type == "poisson":
        run_script("03_train_demand_model_poisson.py")
        run_plot("poisson")

    elif model_type == "tweedie":
        run_script("03_train_demand_model_tweedie.py")
        run_plot("tweedie")

    elif model_type == "both":
        run_script("03_train_demand_model.py")
        run_plot("regression")

        run_script("03_train_demand_model_poisson.py")
        run_plot("poisson")

    elif model_type == "all":
        run_script("03_train_demand_model.py")
        run_plot("regression")

        run_script("03_train_demand_model_poisson.py")
        run_plot("poisson")

        run_script("03_train_demand_model_tweedie.py")
        run_plot("tweedie")

    print("=" * 80)
    print("全部完成！")
    print("=" * 80)


if __name__ == "__main__":
    main()