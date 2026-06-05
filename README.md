# linego-drl-dispatch

以 LINEGO 派遣情境為目標的資料驅動 DRL 模擬器（Gymnasium 風格環境）。

## 專案內容

- 完整 Taxi 派遣模擬環境（`TaxiDispatchEnv`）
- 司機有限狀態機（FSM）
- 訂單生命週期模擬（pending/assigned/completed/cancelled）
- 基尼係數公平性指標
- `trip_driver_log/*.parquet` 資料轉接層
- 基準策略（`nearest`、`fair`、`random`）
- 批次 benchmark 腳本與 Streamlit Demo 前端

## 已串接資料來源

本專案讀取以下資料夾：

- `5.Taxi 派遣邏輯優化/trip_driver_log/*.parquet`

目前已映射欄位：

- 需求/空間分佈：`start_lat`, `start_lng`
- 行程特徵：`distance`, `eta`, `surge_multiplier`
- 司機特徵代理：`did_hash`, `service_year`, `total_accept_7d`, `total_reject_7d`, `total_amount_7d`

## 檔案說明

- `gymnasium_env_day1_4.py`：核心模擬器 + 資料轉接層 + baseline policy
- `run_simulation_demo.py`：多回合策略比較腳本
- `demo_frontend_streamlit.py`：簡易 Demo 前端
- `run_dqn.py`：組三 DQN 訓練腳本
- `compare_dqn_vs_heuristics.py`：DQN 與 baseline 策略比較
- `streamlit.py` / `streamlit_all.py`：整合版戰情室前端
- `simulator_report.md`：模擬器實作報告
- `FINAL_PROJECT_REPORT.md`：期末書面報告草稿
- `POSTER_WORKSHOP_GUIDE.md`：A0 海報與 Workshop 呈現建議

## 環境需求

- Python 3.9+

安裝套件：

```bash
pip install numpy pandas duckdb streamlit plotly
```

選用（若要完整 Gymnasium 執行環境）：

```bash
pip install gymnasium
```

## 快速開始

執行策略比較：

```bash
python3 run_simulation_demo.py
```

啟動前端 Demo：

```bash
streamlit run demo_frontend_streamlit.py
```

戰情室操作：

1. 選擇策略：`nearest` / `fair` / `random`
2. 設定模擬步數、seed 與網格解析度
3. 有 parquet 時勾選 `使用 trip_driver_log`
4. 左側 **時間重播** 拉桿，或按 **▶ 一鍵播放動畫** 重播熱力圖與司機地圖
5. 可選 **策略 A/B 對比**（同 seed 比較 nearest vs fair）
6. 分頁：熱力圖（空車 / 待派 / D̂ / 缺口）、司機 FSM 地圖、Lorenz + 基尼、Sankey、時序 KPI

## 環境設計

### Action Space

`Discrete(top_k_candidates + 1)`

- `0`：本 step 不派單，或由環境在 Top-K 候選中隨機探索
- `1..top_k_candidates`：將最前面的 pending 訂單指派給 Top-K 候選司機中的第 `action - 1` 位

### Observation Space

目前為 15 維正規化向量：

1. idle 比例
2. to-pickup 比例
3. on-trip 比例
4. pending 佇列比例
5. 平均等待時間比例
6. 完成訂單比例
7. 取消訂單比例
8. 司機收入基尼係數
9. 平均疲勞值
10. 平均接單率（7d）
11. D_hat 平均需求預測
12. 最近 idle 司機到 pending 訂單距離
13. pending request 所在網格需求密度
14. 近期需求熱點密度
15. idle 司機到 pending 訂單距離變異

### Reward（目前 baseline）

由以下項目組成：

- 完成獎勵
- 佇列等待懲罰
- 取消懲罰
- 公平性懲罰（基尼係數）
- 派單成功獎勵
- 需求壓力懲罰
- 狀態轉移/休息懲罰

## Demo 建議

展示時建議固定同一個 seed，對照三種策略在相同條件下的結果：

- completed
- cancelled
- avg wait
- income gini
- utilization
- revenue
- total reward

可清楚呈現：

- 模擬器是否有效
- 效率與公平性權衡
- DRL 相對 baseline 的改善或取捨

## 備註

- 若未安裝 `gymnasium`，專案仍可用 fallback 模式執行。
- Parquet 讀取使用 `duckdb`，不強制依賴 `pyarrow`。
- 車資與 ETA 公式目前為模擬近似，可依實際商業規則再校準。
