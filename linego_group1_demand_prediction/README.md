# LINEGO 組別一：時空需求預測 Pipeline

這份程式碼是給「組別一：時空預測與數據工程」使用。

目前真實資料還沒拿到，所以先用 synthetic data 模擬 LINEGO 真實欄位，讓整個 pipeline 可以先跑通。

---

## 目標

預測：

> 每個 `start_grid_id` 在下一個 15 分鐘的叫車需求量。

也就是：

```text
D_hat_{grid, t+1}
```

這個預測結果之後會提供給組別二的 Gymnasium 模擬器，作為 DRL state 裡面的未來需求訊號。

---

## 檔案說明

| 檔案 | 用途 |
|---|---|
| `01_generate_synthetic_linego_data.py` | 生成假資料，欄位與真實 LINEGO 資料一致 |
| `02_build_grid_demand_dataset.py` | 將 trip-level data 聚合成 grid-time-level demand dataset |
| `03_train_demand_model.py` | 用 LightGBM 訓練下一個 15 分鐘需求預測模型 |
| `04_demand_predictor.py` | 給組別二 simulator 呼叫的預測 function |
| `05_plot_results.py` | 產生預測結果圖與 feature importance 圖 |
| `run_all.py` | 一次跑完整 pipeline |
| `requirements.txt` | 需要安裝的套件 |

---

## 安裝套件

```bash
pip install -r requirements.txt
```

---

## 一次跑完整流程

```bash
python run_all.py
```

成功後會產生：

| 輸出檔案 | 說明 |
|---|---|
| `synthetic_linego_trips.csv` | 假的原始訂單資料 |
| `grid_demand_dataset.csv` | 模型訓練用資料 |
| `linego_demand_lgbm.pkl` | 訓練好的 LightGBM 模型 |
| `feature_cols.pkl` | 模型使用的特徵欄位 |
| `grid_code_mapping.csv` | start_grid_id 與 grid_code 的對照 |
| `prediction_result.csv` | 測試集預測結果 |
| `feature_importance.csv` | 特徵重要性 |
| `prediction_sample_plot.png` | 實際需求 vs 預測需求圖 |
| `feature_importance_plot.png` | 特徵重要性圖 |

---

## 真實資料來了之後怎麼改？

只要把 `02_build_grid_demand_dataset.py` 裡面的：

```python
INPUT_PATH = "synthetic_linego_trips.csv"
```

改成：

```python
INPUT_PATH = "你的真實資料檔名.csv"
```

例如：

```python
INPUT_PATH = "linego_real_data.csv"
```

只要真實資料欄位跟題目提供的一樣，後面程式原則上不用大改。

---

## 目前使用的真實資料欄位

程式假設原始資料至少包含：

```text
trip_id
start_grid_id
datetime
estimate_amount
driver_id
surge_multiplier
pre_tips
distance
eta
total_amount_7d
accept_notify_7
```

完整 synthetic data 會包含：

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
driver_id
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
lag_1
lag_2
lag_4
rolling_mean_4
target
grid_code
```

其中：

| 欄位 | 意思 |
|---|---|
| `demand` | 這個 grid 在這 15 分鐘內的叫車數 |
| `lag_1` | 前 15 分鐘 demand |
| `lag_2` | 前 30 分鐘 demand |
| `lag_4` | 前 1 小時 demand |
| `rolling_mean_4` | 過去 1 小時平均需求 |
| `target` | 下一個 15 分鐘 demand，也就是模型要預測的答案 |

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

注意：正式使用時，建議把 `04_demand_predictor.py` 改名成：

```text
demand_predictor.py
```

因為 Python 檔名開頭是數字時，不方便 import。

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
    "lag_1",
    "lag_2",
    "lag_4",
    "rolling_mean_4",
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

## 注意事項

1. `estimate_amount` 在題目裡是 STRING，所以程式中會先轉成數字。
2. 目前 `start_grid_id` 直接使用真實資料欄位格式，不額外使用 H3。
3. 如果之後資料沒有 `start_grid_id`，才需要用經緯度轉 H3。
4. 訓練 / 測試切分使用時間切分，不使用 random split，避免時間序列資料洩漏。
5. 特徵只能使用目前或過去的資訊，不能用未來資訊。

---

## 真實資料版本（已導入）

新增檔案：

- `06_build_real_data_dataset.py`：從 `../5.Taxi 派遣邏輯優化/trip_driver_log/*.parquet` 建立訓練資料
- `07_train_real_data_model.py`：訓練真實資料模型（優先用 LightGBM，無 LightGBM 時自動 fallback RandomForest）
- `demand_predictor.py`：可 import 的預測模組（給組二/組三直接調用）

執行順序：

```bash
python 06_build_real_data_dataset.py
python 07_train_real_data_model.py
```

組二整合示範：

```bash
python ../group1_group2_integration_demo.py
```
