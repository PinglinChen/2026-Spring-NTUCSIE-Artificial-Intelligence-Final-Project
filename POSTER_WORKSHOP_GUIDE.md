# A0 海報與 Workshop 展示建議

## 1. 海報主軸

建議標題：

```text
LINEGO 智慧車隊派遣與公平性優化系統
```

一句話摘要：

```text
結合需求預測、Gymnasium 模擬器與 DQN 派遣策略，在完成率、等待時間與司機收益公平性之間取得平衡。
```

海報不是簡報投影片，重點是讓路過的人 30 秒內看懂專案，2 分鐘內看出技術亮點，5 分鐘內理解結果。

## 2. A0 版面建議

建議使用三欄式：

### 左欄：問題與資料

放：

- 問題背景：需求集中、等待時間、司機收益不均
- 資料來源：`trip_driver_log/*.parquet`
- 組一流程：trip log -> grid-time dataset -> D_hat
- 圖：`prediction_sample_plot.png`
- 圖：`feature_importance_plot.png`

重點句：

```text
D_hat 提供未來 15 分鐘需求訊號，讓 DRL 不只根據當下排隊狀態決策。
```

### 中欄：模擬環境

放：

- `TaxiDispatchEnv` 架構圖
- 司機狀態機：IDLE -> TO_PICKUP -> ON_TRIP -> IDLE/RESTING
- 訂單流程：PENDING -> ASSIGNED -> COMPLETED / CANCELLED
- state/action/reward 表
- 前端 observation 時序圖截圖

重點句：

```text
組二將派遣問題轉成 Gymnasium-compatible environment，使組三可直接以 DRL 訓練 policy。
```

### 右欄：DRL 與結果

放：

- DQN 架構：obs -> Q-network -> action
- baseline 比較：nearest / fair / random / dqn
- reward curve：`models/training_metrics.png`
- KPI 表：completed, cancelled, avg_wait, income_gini, revenue
- 戰情室截圖：熱力圖或司機地圖

重點句：

```text
DRL policy 可在效率與公平性之間學習可調整的派遣策略。
```

## 3. 必放圖表清單

組一：

- `linego_group1_demand_prediction/outputs/regression/plots/prediction_sample_plot.png`
- `linego_group1_demand_prediction/outputs/regression/plots/feature_importance_plot.png`
- 可選：Poisson/Tweedie 的 aggregate prediction plot

組二：

- Streamlit 戰情室截圖
- Observation 時序圖，特別標出 `dhat_norm`, `income_gini`, `pending_norm`
- 司機狀態機流程圖

組三：

- `models/training_metrics.png`
- DQN vs baseline comparison table
- policy map HTML 的截圖，例如 `taxi_dqn_policy_map.html`

## 4. 現場 Demo 動線

### 30 秒版

```text
我們把 LINEGO 計程車派遣問題拆成三段：組一預測未來需求 D_hat，組二建立可訓練的 Gymnasium 模擬器，組三用 DQN 學派遣策略。最後比較 nearest、fair、random 和 DQN 在完成率、等待時間與司機收益公平性的差異。
```

### 2 分鐘版

1. 指左欄：說明資料與 D_hat
2. 指中欄：說明 env 的 state/action/reward
3. 指右欄：說明 DQN 與 baseline 比較
4. 打開前端：用同一 seed 切換策略
5. 收尾：強調公平性指標 `income_gini`

### 5 分鐘版

1. 問題：最近司機策略不一定公平，也不一定能預判未來需求
2. 組一：將 trip log 聚合為 grid-time dataset，預測下一時間窗需求
3. 組二：模擬司機/訂單/收益/取消，回傳 15 維 state 與 reward
4. 組三：DQN 以 state 選 action，學習長期 reward
5. 結果：用 KPI 與圖表比較效率、公平性與收益

## 5. 分工建議

組一交付：

- 最佳模型圖
- feature importance
- 一句話解釋 D_hat

組二交付：

- 系統架構圖
- state/action/reward 表
- 前端截圖與 demo 流程

組三交付：

- DQN 訓練曲線
- baseline comparison
- trained model 與 policy map 截圖

統籌者：

- 統一字體、配色、圖表樣式
- 確認 A0 可讀性
- 6/9 23:59 前輸出 PDF 上傳 NTU Cool

## 6. 海報檢查清單

- 標題一眼看得懂
- 有完整 pipeline 圖
- 每組至少一個可視化成果
- 有 baseline vs DQN 比較
- 有公平性指標 `income_gini`
- 有資料來源與模型方法
- 最後一角列出 GitHub repo / QR code / demo 指令

