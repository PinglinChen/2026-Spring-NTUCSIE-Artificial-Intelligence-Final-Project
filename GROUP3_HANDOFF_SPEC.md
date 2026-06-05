# 組三交付文件：DRL 對接規格（組二 -> 組三）

本文件定義組三訓練 DRL 時，與組二模擬器的固定介面契約。

## 0. GitHub main 檔案位置（組三先看這裡）

以下路徑都以 repo 根目錄（`main` branch）為準：

- 環境主檔：`gymnasium_env_day1_4.py`
- 模擬 benchmark：`run_simulation_demo.py`
- DRL 訓練腳本：`run_dqn.py`
- DRL 與 baseline 比較：`compare_dqn_vs_heuristics.py`
- DRL 說明：`README_DRL.md`
- 前端 demo：`demo_frontend_streamlit.py`
- 整合版前端：`streamlit.py`, `streamlit_all.py`
- 組一需求預測模組（可 import）：`linego_group1_demand_prediction/demand_predictor.py`
- 組一真實資料建模腳本：
  - `linego_group1_demand_prediction/06_build_real_data_dataset.py`
  - `linego_group1_demand_prediction/07_train_real_data_model.py`
- 組一/組二整合示範：`group1_group2_integration_demo.py`
- 本交付文件：`GROUP3_HANDOFF_SPEC.md`

## 1. 環境（Environment）

## 1.1 檔案與類別

- 檔案：`gymnasium_env_day1_4.py`
- 類別：`TaxiDispatchEnv`

## 1.2 初始化參數（常用）

- `n_drivers: int`：司機數（預設 80）
- `max_steps: int`：單回合最大步數（預設 720）
- `seed: int | None`：隨機種子
- `data_adapter: TripDriverLogAdapter | None`：是否用真實資料分佈
- `demand_predictor: Any | None`：組一需求預測器（提供 D_hat）

## 1.3 Gym 介面

```python
obs, info = env.reset(seed=42)
next_obs, reward, terminated, truncated, info = env.step(action)
done = terminated or truncated
```

- `obs`：numpy array（15 維）
- `reward`：float
- `terminated`：目前固定 `False`
- `truncated`：`current_step >= max_steps` 時為 `True`
- `info`：dict，含 KPI 與 debug 欄位

## 1.4 info 主要欄位

- `step`
- `completed`
- `cancelled`
- `pending`
- `avg_wait_completed`
- `total_revenue`
- `income_gini`
- `driver_utilization`
- `predicted_demand_mean`

---

## 2. State（Observation）

## 2.1 維度與順序（固定）

`obs.shape == (15,)`

1. `idle_ratio`
2. `to_pickup_ratio`
3. `on_trip_ratio`
4. `pending_norm`
5. `avg_wait_norm`
6. `completed_norm`
7. `cancellation_norm`
8. `income_gini`
9. `avg_fatigue`
10. `avg_accept_rate`
11. `dhat_norm`
12. `min_dist_to_request`
13. `request_density`
14. `idle_density`
15. `distance_variance`

## 2.2 每維意義

1. `idle_ratio`：可派司機比例
2. `to_pickup_ratio`：接客途中司機比例
3. `on_trip_ratio`：載客中司機比例
4. `pending_norm`：未處理訂單壓力
5. `avg_wait_norm`：平均等待壓力
6. `completed_norm`：完成進度
7. `cancellation_norm`：取消壓力
8. `income_gini`：收入不均程度
9. `avg_fatigue`：整體疲勞
10. `avg_accept_rate`：整體接單傾向
11. `dhat_norm`：組一預測需求 D_hat 正規化值
12. `min_dist_to_request`：最近 idle 司機到最前面 pending 訂單的距離
13. `request_density`：pending 訂單所在網格的近期需求密度
14. `idle_density`：近期需求熱點分布密度
15. `distance_variance`：idle 司機到 pending 訂單距離的分散程度

## 2.3 D_hat 說明

- 來源：`demand_predictor.predict_demand(current_time, grid_ids)`
- 環境內使用平均值做摘要：`predicted_demand_mean`
- `dhat_norm = min(1.0, predicted_demand_mean / 20.0)`

---

## 3. Action（動作）

## 3.1 Action space

`Discrete(top_k_candidates + 1)`，目前 `top_k_candidates = 10`

- `0`：此 step 不派單，或由環境在 Top-K 候選中隨機探索
- `1..top_k_candidates`：將「佇列最前面 pending 訂單」指派給 Top-K 候選司機中的第 `action - 1` 位

## 3.2 非法/失敗 action 行為

以下情況 `assignment_ok=False`：

- action 不在合法範圍
- 沒有 pending 訂單
- Top-K 候選中沒有可用 IDLE 司機
- 司機拒單（由 accept_rate + fatigue 決定）

環境仍會前進 step 並回傳 observation/reward/info。

---

## 4. 組三最小訓練迴圈範例

```python
from gymnasium_env_day1_4 import TaxiDispatchEnv

env = TaxiDispatchEnv(n_drivers=80, max_steps=720, seed=42)
obs, info = env.reset(seed=42)

for _ in range(720):
    action = agent.act(obs)  # 組三模型
    next_obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
    agent.learn(obs, action, reward, next_obs, done)
    obs = next_obs
    if done:
        break
```

---

## 5. 版本凍結建議（避免對接破壞）

組三開始正式訓練前，請凍結以下契約：

1. `reset()/step()` 回傳簽名不變
2. observation 維度與順序不變（15 維）
3. action 定義不變（Discrete top_k_candidates+1）

若需要改規格（例如改成 grid-level action），請先另開 `v2` 類別，不要直接破壞現行 `v1`。
