# 組別一模型輸出架構更新說明

說明我們目前把需求預測模型的輸出架構重新整理成比較好擴充的版本。

---

## 這次主要改了什麼？

原本不同模型輸出的檔名可能不一樣，例如：

```text
prediction_result.csv
prediction_result_poisson.csv
feature_importance.csv
feature_importance_poisson.csv
linego_demand_lgbm.pkl
linego_demand_lgbm_poisson.pkl
```

這樣雖然可以用，但之後如果我們再加 Tweedie、XGBoost 或其他模型，程式會越來越難維護。

所以現在改成：

> 不同模型放在不同資料夾，但每個資料夾裡面的檔名都統一。

---

## 新的資料夾架構

目前輸出會統一放在 `outputs/` 底下：

```text
outputs/
├── regression/
│   ├── model.pkl
│   ├── feature_cols.pkl
│   ├── prediction_result.csv
│   ├── feature_importance.csv
│   ├── model_metrics.csv
│   └── plots/
│       ├── prediction_sample_plot.png
│       ├── aggregate_prediction_plot.png
│       └── feature_importance_plot.png
│
└── poisson/
    ├── model.pkl
    ├── feature_cols.pkl
    ├── prediction_result.csv
    ├── feature_importance.csv
    ├── model_metrics.csv
    └── plots/
        ├── prediction_sample_plot.png
        ├── aggregate_prediction_plot.png
        └── feature_importance_plot.png
```

重點是：

```text
outputs/{model_type}/
```

代表不同模型版本，例如：

```text
outputs/regression/
outputs/poisson/
```

未來如果要加 Tweedie，就可以新增：

```text
outputs/tweedie/
```

如果要加 XGBoost，就可以新增：

```text
outputs/xgboost/
```

---

## 為什麼要這樣改？

這樣做的好處是：

1. **檔名更乾淨**  
   不需要再寫 `prediction_result_poisson.csv` 這種很長的檔名，因為資料夾名稱已經表示模型類型。

2. **比較好擴充**  
   未來新增模型時，只要新增一個資料夾，不需要一直改 `04_demand_predictor.py` 和 `05_plot_results.py`。

3. **比較不會覆蓋結果**  
   Regression 的結果會存在 `outputs/regression/`，Poisson 的結果會存在 `outputs/poisson/`，兩邊不會互相覆蓋。

4. **方便比較模型**  
   每個模型都有自己的 `model_metrics.csv`，可以直接比較 MAE / RMSE。

---

## 目前有哪幾個模型？

目前支援兩個版本：

| 模型 | 檔案 | 輸出資料夾 |
|---|---|---|
| LightGBM Regression | `03_train_demand_model.py` | `outputs/regression/` |
| LightGBM Poisson | `03_train_demand_model_poisson.py` | `outputs/poisson/` |

---

## 每個輸出檔案是什麼？

每個模型資料夾裡面都會有這些檔案：

| 檔案 | 用途 |
|---|---|
| `model.pkl` | 訓練好的模型 |
| `feature_cols.pkl` | 模型需要的 feature 欄位 |
| `prediction_result.csv` | 測試集預測結果 |
| `feature_importance.csv` | LightGBM 特徵重要性 |
| `model_metrics.csv` | Naive baseline 和模型的 MAE / RMSE |
| `plots/prediction_sample_plot.png` | 單一熱門 grid 的預測圖 |
| `plots/aggregate_prediction_plot.png` | Top grids 總需求預測圖 |
| `plots/feature_importance_plot.png` | 特徵重要性圖 |

---

## 如何執行？

### 1. 跑 Regression 模型

```bash
python run_all.py regression
```

結果會存在：

```text
outputs/regression/
```

---

### 2. 跑 Poisson 模型

```bash
python run_all.py poisson
```

結果會存在：

```text
outputs/poisson/
```

---

### 3. Regression 和 Poisson 都跑

```bash
python run_all.py both
```

這會同時產生：

```text
outputs/regression/
outputs/poisson/
```

---

## 如果已經有 `grid_demand_dataset.csv`，可以跳過 02

因為 `02_build_grid_demand_dataset.py` 需要讀大量 parquet，資料很多時會跑比較久。

如果已經有產生好的：

```text
grid_demand_dataset.csv
```

就可以用 `--skip-build` 跳過資料整理，直接訓練模型和畫圖。

```bash
python run_all.py regression --skip-build
python run_all.py poisson --skip-build
python run_all.py both --skip-build
```

---

## `04_demand_predictor.py` 怎麼使用？

`04_demand_predictor.py` 是之後給組別二 simulator 呼叫的 prediction API。

它會根據 `MODEL_TYPE` 決定要載入哪個模型。

預設使用 regression：

```bash
python 04_demand_predictor.py
```

如果要使用 poisson：

```bash
MODEL_TYPE=poisson python 04_demand_predictor.py
```

它會去讀：

```text
outputs/{MODEL_TYPE}/model.pkl
outputs/{MODEL_TYPE}/feature_cols.pkl
```

例如：

```text
outputs/regression/model.pkl
outputs/poisson/model.pkl
```

---

## `05_plot_results.py` 怎麼知道要畫哪個模型？

`05_plot_results.py` 也會根據 `MODEL_TYPE` 決定要讀哪個資料夾。

```bash
MODEL_TYPE=regression python 05_plot_results.py
MODEL_TYPE=poisson python 05_plot_results.py
```

如果用 `run_all.py` 執行，就不用手動設定，`run_all.py` 會自動幫你設定好。

---

## 未來要新增其他模型怎麼做？

假設之後要加 Tweedie，可以新增一個檔案：

```text
03_train_demand_model_tweedie.py
```

然後讓它輸出到：

```text
outputs/tweedie/
```

並且資料夾裡面一樣使用統一檔名：

```text
model.pkl
feature_cols.pkl
prediction_result.csv
feature_importance.csv
model_metrics.csv
```

這樣 `04_demand_predictor.py` 和 `05_plot_results.py` 原則上不用再大改。

---

## GitHub 要不要推 outputs？

可以推程式碼和 README。

至於 `outputs/` 裡的結果要不要推，可以看需求。

### 建議可以推

```text
outputs/*/model_metrics.csv
outputs/*/feature_importance.csv
outputs/*/plots/*.png
```

這些檔案比較適合讓組員看結果和放簡報。

### 不建議推

```text
data/*.parquet
```

`.parquet` 是真實資料，不建議放到 GitHub。

如果要推 outputs，但 `.gitignore` 忽略了 `.csv`、`.png`、`.pkl`，可以用：

```bash
git add -f linego_group1_demand_prediction/outputs/
```

但推之前一定要先確認沒有把 `data/*.parquet` 加進去：

```bash
git status
```

---

## 簡單結論

這次更新的核心是：

> 我們把不同模型的輸出統一整理到 `outputs/{model_type}/`，讓 regression、poisson，以及未來其他模型都可以用同一套規則管理。

現在的執行方式是：

```bash
python run_all.py regression
python run_all.py poisson
python run_all.py both
```

如果已經有 `grid_demand_dataset.csv`，就用：

```bash
python run_all.py both --skip-build
```

這樣可以避免每次都重跑很大的 parquet 資料處理。
