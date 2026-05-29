# Gymnasium 模擬機完成報告（組別二）

## 1. 我完成了哪些內容

我已把原本 day1-4 的外殼升級為可完整跑 episode 的 Taxi dispatch 模擬機，主程式在：
- `/Users/lintsaiying/Desktop/AI/FP/gymnasium_env_day1_4.py`

另外新增批次測試腳本：
- `/Users/lintsaiying/Desktop/AI/FP/run_simulation_demo.py`

核心完成項目如下。

1. Gymnasium 標準環境
- 類別：`TaxiDispatchEnv(gym.Env)`
- 完整實作 `reset()`、`step()`、`render()`
- `action_space`: `Discrete(n_drivers + 1)`
- `observation_space`: `Box(shape=(8,))`

2. 司機狀態機（Driver FSM）
- 狀態：`OFFLINE`, `IDLE`, `TO_PICKUP`, `ON_TRIP`, `RESTING`
- 類別：`DriverStateMachine`
- 嚴格檢查狀態轉移是否合法

3. 訂單生命週期（Request FSM）
- 狀態：`PENDING`, `ASSIGNED`, `COMPLETED`, `CANCELLED`
- 支援排隊、等待超時取消、完成結單

4. 空間與需求模擬
- 二維地圖（`map_size`）
- hotspot demand 生成（Poisson + 三個熱點）
- 每 step 自動產生新叫車需求

5. 派遣流程
- action 指定派單司機，若非法/不可派則失敗
- 計算司機到上車點 ETA 與行程 ETA
- 自動推進司機移動與完成訂單

6. 收益與公平性
- 收益模型（base fare + distance fare）
- 司機疲勞模型與休息狀態
- `gini_coefficient()` 作為收入不均指標

7. reward 設計
- 正向：完成率、成功派單
- 負向：等待佇列、取消、需求壓力、收入不均
- 可直接作為 RL baseline reward

8. baseline policy 與實驗入口
- `select_action()`：`nearest` / `fair` / `random`
- `run_episode()` 可快速產生統計
- `run_simulation_demo.py` 可多回合比較策略平均表現

## 2. 如何執行

```bash
cd /Users/lintsaiying/Desktop/AI/FP
python3 run_simulation_demo.py
```

## 3. 目前可觀察 KPI

- completed（完成訂單數）
- cancelled（取消訂單數）
- avg_wait_completed（平均等候）
- income_gini（司機收入不均）
- utilization（司機忙碌率）
- revenue（平台總營收）
- total_reward（RL 總獎勵）

## 4. 模型可擴充方向（下一階段）

1. 接資料欄位
- 把你們 xlsx 裡的司機特徵與 trip log 欄位接進 observation
- 讓 demand intensity 隨真實時段浮動

2. action 升級
- 由「單一 request 指派」改為「多 request matching」
- 加入拒單機率、接單偏好

3. reward 對齊商業目標
- 服務率、ETA 偏差、司機留存、乘客滿意度

4. RL 介接
- 可直接接 DQN / PPO / A2C 做訓練

## 5. Demo 呈現建議（你問的前端問題）

結論：**建議做一個簡易前端**，但不用花太多時間，重點是「可視化決策效果」。

最小可行前端（MVP）建議：
1. 左側地圖
- 顯示司機點位（依狀態變色）
- 顯示 pending request（紅點）

2. 右側即時 KPI
- completed / cancelled / avg wait / gini / utilization

3. 下方策略切換
- `nearest` vs `fair` vs `random`
- 同場景重跑後，直接比較 KPI 變化

4. 一鍵重播
- 固定 seed，讓評審可重現結果

如果時間有限，不一定要做完整 Web App；至少做：
- 一個「每 step 存 snapshot」的腳本
- 用 matplotlib 產生動畫或逐格圖

這樣已足夠支撐期末 demo 的說服力。
