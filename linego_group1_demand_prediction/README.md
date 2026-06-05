# LINEGO 組別一：時空需求預測 Pipeline

這份程式碼是給「組別一：時空預測與數據工程」使用。

目前 pipeline 已改為使用 LINEGO 真實 `.parquet` 資料，將 trip-level 訂單資料轉換成 grid-time-level demand dataset，並用 LightGBM 預測下一個時間區間的叫車需求量。

---

## 目標

本模組的目標是預測：

> 每個 `start_grid_id` 在下一個 30 分鐘的叫車需求量。

也就是：

```text
D_hat_{grid, t+1}
```

其中：

- `grid`：上車地點所在的網格區域，也就是 `start_grid_id`
- `t`：目前 30 分鐘 time slot
- `t+1`：下一個 30 分鐘 time slot

這個預測結果之後會提供給組別二的 Gymnasium 模擬器，作為 DRL state 裡面的未來需求訊號。

---

## 目前設定

目前正式版本使用：

```text
TOP_N_GRIDS = 50
TIME_FREQ = "30min"
```

也就是：

1. 只保留訂單數前 50 名的熱門 `start_grid_id`
2. 以 30 分鐘作為一個 time slot
3. 預測每個 grid 在下一個 30 分鐘的需求量

選擇 Top 50 grids 的原因是：原始資料中大部分需求集中在少數熱門區域，保留前 50 個 grid 可以涵蓋絕大部分訂單，同時降低 grid-time dataset 的稀疏性。

選擇 30 分鐘的原因是：單一 grid 在 15 分鐘粒度下需求較稀疏，常出現 0 或 1 筆訂單；改成 30 分鐘可以在即時性與預測穩定性之間取得平衡。

---

## 檔案說明

| 檔案 | 用途 |
|---|---|
| `01_generate_synthetic_linego_data.py` | 生成假資料，目前作為備用測試用，不是正式流程 |
| `02_build_grid_demand_dataset.py` | 讀取真實 parquet，將 trip-level data 聚合成 grid-time-level demand dataset |
| `03_train_demand_model.py` | 用 LightGBM 訓練下一個 30 分鐘需求預測模型 |
| `04_demand_predictor.py` | 給組別二 simulator 呼叫的預測 function |
| `05_plot_results.py` | 產生預測結果圖、aggregate demand 圖與 feature importance 圖 |
| `run_all.py` | 一次跑完整真實資料 pipeline |
| `requirements.txt` | 需要安裝的套件 |

---

## 資料放置方式

真實資料請放在：

```text
linego_group1_demand_prediction/
└── data/
    ├── trip_driver_log_000000000019.parquet
    ├── trip_driver_log_000000000058.parquet
    └── ...
```

`02_build_grid_demand_dataset.py` 會自動讀取 `data/` 資料夾底下所有 `.parquet` 檔案並合併。

---

## 安裝套件

```bash
pip install -r requirements.txt
```

如果讀取 parquet 時出錯，請確認有安裝：

```bash
pip install pyarrow
```

---

## 一次跑完整流程

目前已使用真實 parquet，因此正式流程不需要再跑 synthetic data。

```bash
python run_all.py
```

或手動依序執行：

```bash
python 02_build_grid_demand_dataset.py
python 03_train_demand_model.py
python 05_plot_results.py
```

---

## 成功後會產生的檔案

| 輸出檔案 | 說明 |
|---|---|
| `grid_demand_dataset.csv` | 模型訓練用的 grid-time-level demand dataset |
| `grid_code_mapping.csv` | `start_grid_id` 與 `grid_code` 的對照 |
| `linego_demand_lgbm.pkl` | 訓練好的 LightGBM 模型 |
| `feature_cols.pkl` | 模型使用的特徵欄位 |
| `prediction_result.csv` | 測試集預測結果 |
| `feature_importance.csv` | LightGBM 特徵重要性 |
| `model_metrics.csv` | Naive baseline 與 LightGBM 的 MAE / RMSE 比較 |
| `prediction_sample_plot.png` | 單一熱門 grid 的實際需求 vs 預測需求圖 |
| `aggregate_prediction_plot.png` | Top grids 總需求的實際值 vs 預測值圖 |
| `feature_importance_plot.png` | 特徵重要性圖 |

---

## 真實資料欄位處理

目前真實資料欄位包含：

```text
trip_id
start_county
start_town
start_grid_id
end_county
end_town
end_grid_id
start_lat
start_lng
estimate_amount
did_hash
surge_multiplier
pre_tips
distance
is_next_trip
eta
vehicle_type
age
service_year
total_amount_7d
avg_amount_7d
total_notify_7d
total_reject_7d
total_accept_7d
accept_notify_7
datetime
```

其中需要特別處理：

| 真實欄位 | 處理方式 |
|---|---|
| `did_hash` | 重新命名為 `driver_id` |
| `estimate_amount` | 可能是 `"120,131,140"` 這種字串，會解析成平均數值 |
| `datetime` | 轉成 pandas datetime |
| `start_grid_id` | 直接作為空間區域 ID，不額外使用 H3 |
| `accept_notify_7` | 直接使用真實資料欄位 |

---

## 需求預測資料格式

`grid_demand_dataset.csv` 會包含：

```text
start_grid_id
time_slot
demand
avg_estimate_amount
avg_surge_multiplier
avg_pre_tips
avg_distance
avg_eta
avg_total_amount_7d
avg_accept_notify_7
unique_driver_count
hour
day_of_week
hour_sin
hour_cos
day_sin
day_cos
is_peak_hour
is_weekend
lag_1
lag_2
lag_4
lag_8
lag_48
rolling_mean_4
rolling_mean_8
target
grid_code
```

其中：

| 欄位 | 意思 |
|---|---|
| `start_grid_id` | 上車位置所在網格 |
| `time_slot` | 30 分鐘時間區間 |
| `demand` | 這個 grid 在這 30 分鐘內的叫車數 |
| `lag_1` | 前 30 分鐘 demand |
| `lag_2` | 前 1 小時 demand |
| `lag_4` | 前 2 小時 demand |
| `lag_8` | 前 4 小時 demand |
| `lag_48` | 前一天同時段 demand |
| `rolling_mean_4` | 過去 2 小時平均需求 |
| `rolling_mean_8` | 過去 4 小時平均需求 |
| `target` | 下一個 30 分鐘 demand，也就是模型要預測的答案 |
| `grid_code` | 模型使用的 grid 數字編碼 |

---

## 模型訓練方式

`03_train_demand_model.py` 使用時間切分，而不是 random split。

也就是：

```text
前 80% 時間資料：train set
後 20% 時間資料：test set
```

這樣可以避免時間序列資料洩漏。

模型會比較兩種方法：

| 模型 | 說明 |
|---|---|
| Naive baseline | 直接用 `lag_1` 當作下一期預測 |
| LightGBM | 使用時間特徵、lag features、rolling features、供需狀態特徵進行預測 |

---

## 目前模型特徵

LightGBM 使用：

```python
feature_cols = [
    "grid_code",
    "hour_sin",
    "hour_cos",
    "day_sin",
    "day_cos",
    "is_peak_hour",
    "is_weekend",
    "lag_1",
    "lag_2",
    "lag_4",
    "lag_8",
    "lag_48",
    "rolling_mean_4",
    "rolling_mean_8",
    "avg_surge_multiplier",
    "avg_pre_tips",
    "avg_distance",
    "avg_eta",
    "avg_total_amount_7d",
    "avg_accept_notify_7",
    "unique_driver_count",
]
```

---

## 給組別二的輸出

組別二可以使用：

```python
from demand_predictor import predict_next_demand

result_df = predict_next_demand(state_df)
```

輸出會多一欄：

```text
predicted_demand_t_plus_1
```

目前這個欄位代表：

> 該 grid 在下一個 30 分鐘的預測需求量。

注意：正式使用時，建議將：

```text
04_demand_predictor.py
```

改名成：

```text
demand_predictor.py
```

因為 Python 檔名開頭是數字時，不方便 import。

---

## 給組別二的 state_df 需求

組別二 simulator 傳入的 `state_df` 必須包含模型訓練時的所有 feature 欄位。

可以透過以下 function 查詢：

```python
from demand_predictor import get_required_features

print(get_required_features())
```

短期整合時，如果組別二還沒有完成 simulator state，也可以先使用：

```text
prediction_result.csv
```

或：

```text
grid_demand_dataset.csv
```

作為模擬器測試資料。

---

## 圖表說明

`05_plot_results.py` 會產生三張圖：

| 圖片 | 說明 |
|---|---|
| `prediction_sample_plot.png` | 單一熱門 grid 的 actual vs predicted demand |
| `aggregate_prediction_plot.png` | Top 50 grids 的 aggregate actual vs predicted demand |
| `feature_importance_plot.png` | LightGBM feature importance |

簡報最推薦使用：

```text
aggregate_prediction_plot.png
feature_importance_plot.png
model_metrics.csv
```

原因是單一 grid 的需求在 30 分鐘粒度下仍可能較稀疏，而 aggregate demand 圖可以更清楚呈現整體預測趨勢。

---

## 注意事項

1. 真實資料請放在 `data/` 資料夾。
2. `data/` 和 `.parquet` 檔案不應該 push 到 GitHub。
3. `start_grid_id` 直接使用真實資料提供的網格 ID，目前不額外使用 H3。
4. `did_hash` 會在前處理中重新命名為 `driver_id`。
5. `estimate_amount` 是字串，會被解析成數值。
6. 訓練 / 測試切分使用時間切分，不使用 random split。
7. 特徵只能使用目前或過去的資訊，不能使用未來資訊。
8. 目前正式設定為 Top 50 grids + 30-minute interval。

---

## 建議 `.gitignore`

真實資料和模型輸出不建議上傳到 GitHub，請確認 `.gitignore` 包含：

```gitignore
# real data
data/
*.parquet

# generated output
*.csv
*.pkl
*.png

# python cache
__pycache__/
*.pyc

# macOS
.DS_Store
```
