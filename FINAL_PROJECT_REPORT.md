# LINEGO 智慧車隊派遣與公平性優化系統

## 1. 專案摘要

本專案以 LINEGO 計程車派遣資料為基礎，建立一套結合需求預測、Gymnasium 模擬環境與深度強化學習（DRL）的智慧派遣系統。系統目標不是單純最大化完成訂單數，而是在平台效率、乘客等待時間、司機收益公平性之間取得平衡。

整體架構分成三個模組。組一負責將 `trip_driver_log` 轉換成 grid-time demand dataset，並訓練下一個時間窗的需求預測模型，輸出 `D_hat`。組二負責建立 `TaxiDispatchEnv`，模擬司機狀態、訂單生成、派遣、取消、完成與收益分配。組三負責以 DQN 訓練派遣 agent，並與 `nearest`、`fair`、`random` 等 baseline 比較。

## 2. 問題背景與目標

傳統派遣策略常以最近司機或短期效率為主要依據。這類策略容易在尖峰時段造成局部供需失衡，也可能使部分司機長期接到較高價值訂單，造成收益不均。對叫車平台而言，派遣策略應同時考慮完成率、等待時間、取消率、平台收益與司機公平性。

本專案的研究問題為：在真實叫車資料分佈下，能否透過需求預測與 DRL 決策，使派遣策略兼顧服務效率與司機收益公平性？

核心目標包含：

- 使用真實 `trip_driver_log` 建立可重播的模擬市場
- 預測各 grid 未來需求作為 DRL state 的前瞻訊號
- 建立符合 Gymnasium API 的環境，支援 `reset()` / `step()`
- 將基尼係數納入 reward，追蹤司機收益公平性
- 比較 heuristic baseline 與 DQN policy 的表現差異

## 3. 資料與需求預測

資料來源為 `5.Taxi 派遣邏輯優化/trip_driver_log/*.parquet`。目前使用欄位包含：

- 空間與需求：`start_lat`, `start_lng`, `start_grid_id`
- 行程特徵：`distance`, `eta`, `surge_multiplier`
- 司機特徵：`did_hash`, `service_year`, `total_accept_7d`, `total_reject_7d`, `total_amount_7d`
- 時間特徵：`datetime`

組一將 trip-level logs 聚合為 grid-time-level dataset。每個 15 分鐘 time slot 會計算該 grid 的需求量、平均 ETA、平均距離、平均 surge、歷史 lag features 與 rolling mean。模型目標為預測下一個 15 分鐘的需求量：

```text
D_hat(grid, t+1)
```

目前 repo 中保留 regression、Poisson、Tweedie 等版本的模型與輸出。這些模型輸出的 `prediction_result.csv`、`feature_importance.csv` 與 plot 圖可直接支援報告與海報展示。

## 4. Gymnasium 模擬環境

組二實作的環境為 `TaxiDispatchEnv`，主檔為 `gymnasium_env_day1_4.py`。環境維持標準 Gymnasium 介面：

```python
obs, info = env.reset(seed=42)
next_obs, reward, terminated, truncated, info = env.step(action)
```

模擬器包含：

- 司機狀態機：`IDLE`, `TO_PICKUP`, `ON_TRIP`, `RESTING`, `OFFLINE`
- 訂單生命週期：`PENDING`, `ASSIGNED`, `COMPLETED`, `CANCELLED`
- Poisson demand generation 與真實資料取樣模式
- 司機接單率、疲勞、收益與位置更新
- pending queue、等待超時取消、完成訂單車資計算
- 基尼係數作為公平性指標

合併後最新版 observation 為 15 維正規化向量：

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

action space 為：

```text
Discrete(top_k_candidates + 1)
```

其中 `0` 代表不派單或探索，`1..top_k_candidates` 代表從最接近 pending 訂單的 Top-K idle 司機候選中選擇一位派遣。

## 5. Reward 設計

Reward 同時反映營運效率與公平性。主要訊號包含：

- 完成訂單獎勵
- revenue delta
- pending queue 懲罰
- 取消訂單懲罰
- 司機收入基尼係數懲罰
- 派單成功與非法/失敗 action 懲罰

這樣的設計讓 agent 不只追求短期完成訂單，也會受到等待、取消與收益不均的長期影響。

## 6. DRL Agent 與 Baseline

組三在 `run_dqn.py` 中使用 DQN 訓練派遣 agent，並以 `compare_dqn_vs_heuristics.py` 和 baseline 策略比較。Baseline 包含：

- `nearest`：派給最近候選司機
- `fair`：兼顧距離與司機收入公平
- `random`：隨機選擇候選司機
- `dqn`：DRL 學得的 policy

模型檔目前位於 `models/dqn_linego.zip`，訓練曲線位於 `models/training_metrics.png`。比較時建議固定 seed 與 episode 數，觀察 `completed`, `cancelled`, `avg_wait_completed`, `income_gini`, `total_revenue`, `total_reward`。

## 7. 前端與 Workshop Demo

前端提供兩種展示方式：

- `demo_frontend_streamlit.py`：輕量版，適合看 KPI 與組一預測圖
- `streamlit.py` / `streamlit_all.py`：整合版戰情室，包含熱力圖、司機地圖、Lorenz curve、Sankey 與策略重播

Workshop 現場建議展示流程：

1. 用海報解釋整體 pipeline：資料 -> D_hat -> 環境 -> DRL action -> KPI
2. 開啟前端，以同一 seed 切換 baseline 策略
3. 展示 DQN 與 baseline 的比較結果
4. 指出公平性指標 `income_gini`，說明系統不是只追求完成率

## 8. 成果與限制

目前成果：

- 成功將 LINEGO parquet logs 接入模擬器
- 完成組一需求預測 pipeline 與多模型輸出
- 完成 Gymnasium-compatible dispatch environment
- 完成 DQN 訓練與 baseline 比較腳本
- 完成 Streamlit 戰情室與 Workshop 可視化素材

主要限制：

- 模擬器中的車資、ETA 與接單機率仍為近似規則
- 現行 action 為 Top-K 單訂單派遣，尚未擴展到多車多單 matching
- D_hat 目前以摘要訊號進入 state，未完全使用完整 grid matrix state
- 真實世界路網、天氣、司機策略性行為尚未納入

## 9. 組員貢獻

請在最終 report 最後一頁填入各成員貢獻。建議格式如下：

| 成員 | 負責內容 | 具體交付 |
|---|---|---|
| 組一成員 A | 需求預測 | 資料清洗、grid-time dataset、模型訓練 |
| 組一成員 B | 模型與圖表 | Poisson/Tweedie/Regression、feature importance、預測圖 |
| 組二成員 A | 模擬環境 | `TaxiDispatchEnv`、state/action/reward、司機 FSM |
| 組二成員 B | 前端與整合 | Streamlit demo、KPI、戰情室、組間 API |
| 組三成員 A | DQN 訓練 | `run_dqn.py`、模型訓練、policy export |
| 組三成員 B | 實驗比較 | baseline 比較、reward curve、結果分析 |

