from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import os

try:
    import streamlit as st
except ImportError:
    raise SystemExit(
        "streamlit not installed. Run: pip install streamlit plotly && "
        "streamlit run demo_frontend_streamlit.py"
    )

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
except ImportError:
    raise SystemExit("plotly not installed. Run: pip install plotly")

from stable_baselines3 import DQN

from gymnasium_env_day1_4 import (
    TaxiDispatchEnv,
    TripDriverLogAdapter,
    resolve_trip_driver_log_glob,
    select_action,  # 這負責 nearest, fair, random
    trip_driver_log_available,
)
from linego_group1_demand_prediction.demand_predictor import DemandPredictor

# 與 gymnasium_env_day1_4._geo_to_xy 一致
TAIPEI_LAT_RANGE = (24.90, 25.20)
TAIPEI_LNG_RANGE = (121.40, 121.70)

# LINE GO 品牌色 + 淺色戰情室
COLOR_IDLE = "#06C755"
COLOR_PICKUP = "#E69500"
COLOR_TRIP = "#E03E3E"
COLOR_REST = "#64748B"
COLOR_INK = "#0f172a"
COLOR_BODY = "#334155"
COLOR_MUTED = "#64748b"
COLOR_BORDER = "#e2e8f0"
COLOR_SURFACE = "#ffffff"
COLOR_PAGE = "#f1f5f9"

STATUS_LABELS = {
    "idle": "空車 IDLE",
    "to_pickup": "接客 PICKING",
    "on_trip": "送客 TRIP",
    "resting": "休息",
    "offline": "離線",
}

STATUS_COLORS = {
    "idle": COLOR_IDLE,
    "to_pickup": COLOR_PICKUP,
    "on_trip": COLOR_TRIP,
    "resting": COLOR_REST,
    "offline": "#4a5568",
}

AXIS_STYLE = dict(
    gridcolor=COLOR_BORDER,
    zerolinecolor=COLOR_BORDER,
    linecolor="#94a3b8",
    tickfont=dict(color=COLOR_BODY, size=11),
    title_font=dict(color=COLOR_INK, size=12),
)

COLORBAR_TICKS = dict(tickfont=dict(color=COLOR_BODY, size=11))


def style_figure(fig: go.Figure, *, title: Optional[str] = None, height: Optional[int] = None) -> go.Figure:
    layout: Dict[str, Any] = dict(
        paper_bgcolor=COLOR_SURFACE,
        plot_bgcolor="#f8fafc",
        font=dict(color=COLOR_INK, size=13),
        margin=dict(l=52, r=28, t=56, b=44),
        legend=dict(font=dict(color=COLOR_BODY), bgcolor="rgba(255,255,255,0.92)"),
    )
    if title:
        layout["title"] = dict(text=title, font=dict(color=COLOR_INK, size=16))
    if height:
        layout["height"] = height
    fig.update_layout(**layout)
    fig.update_xaxes(**AXIS_STYLE)
    fig.update_yaxes(**AXIS_STYLE)
    return fig


def inject_theme() -> None:
    st.markdown(
        """
        <style>
        .stApp, [data-testid="stAppViewContainer"] {
            background-color: #f1f5f9 !important;
            color: #0f172a !important;
        }
        [data-testid="stSidebar"] {
            background-color: #ffffff !important;
            border-right: 1px solid #e2e8f0 !important;
        }
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] .stMarkdown,
        [data-testid="stSidebar"] p { color: #334155 !important; }
        [data-testid="stMetric"] {
            background: #ffffff !important;
            border: 1px solid #e2e8f0 !important;
            border-radius: 12px !important;
            padding: 12px 16px !important;
            box-shadow: 0 1px 3px rgba(15,23,42,.08) !important;
        }
        [data-testid="stMetricLabel"] { color: #64748b !important; font-size: 0.85rem !important; }
        [data-testid="stMetricValue"] { color: #059669 !important; font-weight: 700 !important; }
        h1, h2, h3, .stMarkdown, p, label, span { color: #0f172a !important; }
        .stCaption, .warroom-caption { color: #475569 !important; }
        div[data-testid="stTabs"] button {
            color: #334155 !important;
            font-weight: 600 !important;
        }
        div[data-testid="stTabs"] button[aria-selected="true"] {
            color: #059669 !important;
            border-bottom-color: #06C755 !important;
        }
        .stSlider label { color: #334155 !important; }
        div[data-testid="stAlert"] { color: #0f172a !important; }
        [data-testid="stMain"] div.replay-toolbar {
            position: sticky !important;
            top: 0.75rem !important;
            z-index: 999 !important;
            background: rgba(255, 255, 255, 0.96) !important;
            border: 1px solid #e2e8f0 !important;
            border-radius: 12px !important;
            padding: 0.65rem 0.85rem 0.35rem 0.85rem !important;
            margin-bottom: 0.75rem !important;
            box-shadow: 0 4px 16px rgba(15, 23, 42, 0.08) !important;
            backdrop-filter: blur(8px);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


REPLAY_SPEED_SEC = {"慢": 0.4, "正常": 0.18, "快": 0.06}


def _queue_replay_cmd(cmd: str) -> None:
    st.session_state.replay_cmd = cmd


def _apply_replay_command(max_idx: int) -> None:
    st.session_state.setdefault("replay_playing", False)
    st.session_state.setdefault("replay_loop", True)
    st.session_state.setdefault("replay_speed", "正常")

    cmd = st.session_state.pop("replay_cmd", None)
    if cmd == "play":
        st.session_state.replay_step = 0
        st.session_state.replay_playing = True
    elif cmd == "resume":
        st.session_state.replay_playing = True
    elif cmd == "pause":
        st.session_state.replay_playing = False
    elif cmd == "reset":
        st.session_state.replay_step = 0
        st.session_state.replay_playing = False
    elif cmd == "advance":
        cur = int(st.session_state.get("replay_step", 0))
        if cur >= max_idx:
            if st.session_state.get("replay_loop", True) and max_idx > 0:
                st.session_state.replay_step = 0
            else:
                st.session_state.replay_playing = False
        else:
            st.session_state.replay_step = cur + 1

    if "replay_step" not in st.session_state:
        st.session_state.replay_step = 0
    st.session_state.replay_step = int(np.clip(int(st.session_state.replay_step), 0, max_idx))


def render_replay_sidebar(snapshots: List[Dict[str, Any]]) -> int:
    n = len(snapshots)
    max_idx = max(0, n - 1)
    _apply_replay_command(max_idx)

    st.sidebar.divider()
    st.sidebar.subheader("時間重播")
    if st.session_state.replay_playing:
        st.sidebar.success("播放中 Step %d / %d" % (st.session_state.replay_step, max_idx))
    else:
        st.sidebar.caption("拖曳或一鍵播放，重播熱力圖與司機地圖")

    st.session_state.replay_speed = st.sidebar.select_slider(
        "播放速度",
        options=list(REPLAY_SPEED_SEC.keys()),
        value=st.session_state.replay_speed,
    )
    st.session_state.replay_loop = st.sidebar.checkbox("播完循環", value=st.session_state.replay_loop)

    b1, b2, b3 = st.sidebar.columns(3)
    with b1:
        if st.button("▶", help="從目前步驟播放", use_container_width=True):
            _queue_replay_cmd("resume")
            st.rerun()
    with b2:
        if st.button("⏸", help="暫停", use_container_width=True):
            _queue_replay_cmd("pause")
            st.rerun()
    with b3:
        if st.button("↺", help="回到 Step 0", use_container_width=True):
            _queue_replay_cmd("reset")
            st.rerun()

    def _pause_on_scrub() -> None:
        st.session_state.replay_playing = False

    st.sidebar.slider(
        "時間軸 Step",
        min_value=0,
        max_value=max_idx,
        key="replay_step",
        on_change=_pause_on_scrub,
    )
    step_idx = int(st.session_state.replay_step)
    snap = snapshots[step_idx]
    st.sidebar.caption(
        "模擬 step **%d** · 待派 **%d** · 基尼 **%.3f**"
        % (snap["step"], snap["pending"], snap["income_gini"])
    )
    return int(step_idx)


def render_replay_toolbar(snapshots: List[Dict[str, Any]], step_idx: int) -> None:
    max_idx = max(0, len(snapshots) - 1)
    st.markdown('<div class="replay-toolbar">', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns([1.4, 1, 1, 2.6])
    with c1:
        if st.button("▶ 一鍵播放動畫", type="primary", use_container_width=True, key="replay_play_main"):
            _queue_replay_cmd("play")
            st.rerun()
    with c2:
        if st.button("⏸ 暫停", use_container_width=True, key="replay_pause_main"):
            _queue_replay_cmd("pause")
            st.rerun()
    with c3:
        if st.button("↺ 重設", use_container_width=True, key="replay_reset_main"):
            _queue_replay_cmd("reset")
            st.rerun()
    with c4:
        if st.session_state.replay_playing:
            st.markdown(
                "**播放中** · 畫面 %d / %d（Step %d）· 側欄可調速度"
                % (step_idx, max_idx, snapshots[step_idx]["step"])
            )
        else:
            st.markdown(
                "**已暫停** · 畫面 %d / %d（Step %d）· 時間軸在左側側欄"
                % (step_idx, max_idx, snapshots[step_idx]["step"])
            )
    st.markdown("</div>", unsafe_allow_html=True)


def tick_replay_autoplay(n_snapshots: int) -> None:
    if not st.session_state.get("replay_playing"):
        return
    delay = REPLAY_SPEED_SEC.get(st.session_state.get("replay_speed", "正常"), 0.18)
    _queue_replay_cmd("advance")
    time.sleep(delay)
    st.rerun()


def _plotly_chart(fig: go.Figure) -> None:
    st.plotly_chart(fig, use_container_width=True)


def make_env(
    n_steps: int,
    seed: int,
    use_real_data: bool,
    grid_bins: int,
) -> TaxiDispatchEnv:
    data_glob = resolve_trip_driver_log_glob()
    adapter = None
    if use_real_data and trip_driver_log_available(data_glob):
        adapter = TripDriverLogAdapter(data_glob, sample_rows=100000)

    root = Path(__file__).resolve().parent
    g1_dir = root / "linego_group1_demand_prediction"
    predictor = None
    predictor_state = None
    state_path = g1_dir / "grid_demand_dataset.csv"
    if state_path.exists():
        try:
            predictor = DemandPredictor.from_dir(g1_dir)
            predictor_state = pd.read_csv(state_path)
        except Exception:
            predictor = None
            predictor_state = None

    return TaxiDispatchEnv(
        n_drivers=80,
        max_steps=n_steps,
        seed=seed,
        data_adapter=adapter,
        demand_predictor=predictor,
        demand_predictor_state=predictor_state,
        grid_bins=grid_bins,
    )


def _snapshot(env: TaxiDispatchEnv) -> Dict[str, Any]:
    if not hasattr(env, "build_warroom_snapshot"):
        raise RuntimeError(
            "gymnasium_env_day1_4.py 版本過舊，缺少 build_warroom_snapshot()。"
        )
    return env.build_warroom_snapshot()


# 💡 核心修改：優化模擬流程，支援載入並執行 DQN 模型
def run_simulation(
    policy: str,
    n_steps: int,
    seed: int,
    use_real_data: bool,
    grid_bins: int,
    model_path: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    env = make_env(n_steps, seed, use_real_data, grid_bins)
    obs, _ = env.reset(seed=seed)
    
    # 如果選擇了 dqn，且模型路徑存在，則載入模型
    model = None
    if policy == "dqn" and model_path and os.path.exists(model_path):
        model = DQN.load(model_path)

    history: List[Dict[str, Any]] = []
    snapshots: List[Dict[str, Any]] = []
    snapshots.append(_snapshot(env))

    for _ in range(n_steps):
        # 💡 判斷當前策略是否為 dqn 且成功載入模型
        if policy == "dqn" and model is not None:
            action, _ = model.predict(obs, deterministic=True)
            action = int(action)
        else:
            # 原本的 Heuristic 策略 (nearest, fair, random)
            action = select_action(env, policy=policy)
            
        obs, _, terminated, truncated, info = env.step(action)
        history.append(info)
        snapshots.append(_snapshot(env))
        if terminated or truncated:
            break
            
    env.close()
    return history, snapshots


def _lat_lng_axes(grid_bins: int) -> Tuple[np.ndarray, np.ndarray]:
    lat = np.linspace(TAIPEI_LAT_RANGE[0], TAIPEI_LAT_RANGE[1], grid_bins)
    lng = np.linspace(TAIPEI_LNG_RANGE[0], TAIPEI_LNG_RANGE[1], grid_bins)
    return lat, lng


def fig_grid_heatmap(
    grid: List[List[float]],
    title: str,
    colorscale: str = "Tealgrn",
    zmid: Optional[float] = None,
) -> go.Figure:
    z = np.asarray(grid, dtype=np.float64)
    lat, lng = _lat_lng_axes(z.shape[0])
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=lng,
            y=lat,
            colorscale=colorscale,
            zmid=zmid,
            colorbar=COLORBAR_TICKS,
            hovertemplate="緯度 %{y:.3f}<br>經度 %{x:.3f}<br>值 %{z:.1f}<extra></extra>",
        )
    )
    fig.update_layout(
        xaxis_title="經度",
        yaxis=dict(title="緯度", scaleanchor="x", scaleratio=1.2),
    )
    return style_figure(fig, title=title)


def fig_gap_heatmap(gap_grid: List[List[float]]) -> go.Figure:
    z = np.asarray(gap_grid, dtype=np.float64)
    lat, lng = _lat_lng_axes(z.shape[0])
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=lng,
            y=lat,
            colorscale="RdBu",
            zmid=0.0,
            colorbar=dict(
                tickfont=dict(color=COLOR_BODY, size=11),
                title=dict(text="缺口", font=dict(color=COLOR_INK, size=12)),
            ),
            hovertemplate="待派 − 空車 = %{z:.0f}<extra></extra>",
        )
    )
    fig.update_layout(
        xaxis_title="經度",
        yaxis=dict(title="緯度", scaleanchor="x", scaleratio=1.2),
    )
    return style_figure(fig, title="供需缺口（紅=缺車 · 藍=空車過多）")


def fig_drivers_map(snapshot: Dict[str, Any]) -> go.Figure:
    drivers = snapshot["drivers"]
    if not drivers:
        fig = go.Figure()
        return style_figure(fig, title="司機即時位置")

    by_status: Dict[str, Dict[str, List[Any]]] = {}
    for d in drivers:
        st_key = d["status"]
        bucket = by_status.setdefault(st_key, {"lat": [], "lng": [], "id": [], "income": []})
        bucket["lat"].append(d["lat"])
        bucket["lng"].append(d["lng"])
        bucket["id"].append(d["id"])
        bucket["income"].append(d["income"])

    fig = go.Figure()
    for status, data in by_status.items():
        fig.add_trace(
            go.Scattergl(
                x=data["lng"],
                y=data["lat"],
                mode="markers",
                name=STATUS_LABELS.get(status, status),
                marker=dict(
                    size=9,
                    color=STATUS_COLORS.get(status, COLOR_MUTED),
                    line=dict(width=1, color="#ffffff"),
                    opacity=0.92,
                ),
                text=[f"司機 #{i}" for i in data["id"]],
                customdata=data["income"],
                hovertemplate="%{text}<br>7日收入代理 %{customdata:.0f}<extra></extra>",
            )
        )

    fig.update_layout(
        xaxis_title="經度",
        yaxis=dict(title="緯度", scaleanchor="x", scaleratio=1.2),
        legend=dict(orientation="h", yanchor="bottom", y=1.05, x=0),
    )
    return style_figure(fig, title="司機狀態機 · 台北營運區")


def fig_lorenz(incomes: List[float], gini: float) -> go.Figure:
    arr = np.sort(np.maximum(np.asarray(incomes, dtype=np.float64), 0.0))
    n = arr.size
    if n == 0 or arr.sum() <= 0:
        cum = np.linspace(0, 1, 11)
        pop = cum
        values = np.zeros_like(cum)
    else:
        cum_income = np.cumsum(arr) / arr.sum()
        pop = np.arange(1, n + 1, dtype=np.float64) / n
        values = cum_income

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=pop,
            y=values,
            mode="lines",
            fill="tozeroy",
            name="Lorenz",
            line=dict(color=COLOR_IDLE, width=3),
            fillcolor="rgba(6,199,85,0.15)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="完全平等",
            line=dict(color=COLOR_MUTED, dash="dash", width=2),
        )
    )
    fig.update_layout(
        xaxis_title="司機累積比例",
        yaxis_title="收入累積比例",
        xaxis=dict(range=[0, 1], tickformat=".0%"),
        yaxis=dict(range=[0, 1], tickformat=".0%"),
        showlegend=True,
    )
    return style_figure(fig, title="Lorenz 曲線 · 基尼 %.3f" % gini)


def fig_sankey(status: Dict[str, int]) -> go.Figure:
    labels = ["待處理", "已指派", "已完成", "已取消"]
    keys = ["pending", "assigned", "completed", "cancelled"]
    values = [int(status.get(k, 0)) for k in keys]
    total = max(1, sum(values))

    fig = go.Figure(
        data=[
            go.Sankey(
                arrangement="snap",
                node=dict(
                    pad=18,
                    thickness=22,
                    label=labels,
                    color=["#64748b", COLOR_PICKUP, COLOR_IDLE, COLOR_TRIP],
                ),
                link=dict(
                    source=[0, 0, 1],
                    target=[1, 3, 2],
                    value=[
                        min(values[1], values[0]) if values[0] else 0,
                        values[3],
                        values[2],
                    ],
                    color=["rgba(255,176,32,0.45)", "rgba(255,77,79,0.45)", "rgba(6,199,85,0.45)"],
                ),
            )
        ]
    )
    return style_figure(fig, title="訂單生命週期（當前累積 %d 筆）" % total, height=380)


def fig_policy_compare(
    hist_a: List[Dict[str, Any]],
    hist_b: List[Dict[str, Any]],
    name_a: str,
    name_b: str,
) -> go.Figure:
    steps = list(range(1, min(len(hist_a), len(hist_b)) + 1))
    fig = make_subplots(rows=1, cols=3, subplot_titles=("完成單", "基尼係數", "營收"))

    fig.add_trace(
        go.Scatter(x=steps, y=[h["completed"] for h in hist_a[: len(steps)]], name=name_a, line=dict(color=COLOR_IDLE)),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=steps, y=[h["completed"] for h in hist_b[: len(steps)]], name=name_b, line=dict(color=COLOR_PICKUP)),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=steps, y=[h["income_gini"] for h in hist_a[: len(steps)]], name=name_a, showlegend=False, line=dict(color=COLOR_IDLE)),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter(x=steps, y=[h["income_gini"] for h in hist_b[: len(steps)]], name=name_b, showlegend=False, line=dict(color=COLOR_PICKUP)),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter(x=steps, y=[h["total_revenue"] for h in hist_a[: len(steps)]], name=name_a, showlegend=False, line=dict(color=COLOR_IDLE)),
        row=1,
        col=3,
    )
    fig.add_trace(
        go.Scatter(x=steps, y=[h["total_revenue"] for h in hist_b[: len(steps)]], name=name_b, showlegend=False, line=dict(color=COLOR_PICKUP)),
        row=1,
        col=3,
    )
    return style_figure(fig, height=340)


def fig_income_hist(incomes: List[float]) -> go.Figure:
    fig = go.Figure(
        go.Histogram(
            x=incomes,
            nbinsx=14,
            marker_color=COLOR_IDLE,
            opacity=0.85,
        )
    )
    fig.update_layout(xaxis_title="income_7d 代理")
    return style_figure(fig, title="司機收入分布")


def fig_timeseries(history: List[Dict[str, Any]], key: str, title: str, color: str) -> go.Figure:
    steps = [h["step"] for h in history]
    fig = go.Figure(
        go.Scatter(x=steps, y=[h[key] for h in history], mode="lines", line=dict(color=color, width=2))
    )
    fig.update_layout(xaxis_title="Step")
    return style_figure(fig, title=title)


def render_warroom(
    policy: str,
    history: List[Dict[str, Any]],
    snapshots: List[Dict[str, Any]],
    step_idx: int,
    compare: Optional[Tuple[str, List[Dict[str, Any]], List[Dict[str, Any]]]] = None,
) -> None:
    render_replay_toolbar(snapshots, step_idx)
    snap = snapshots[step_idx]
    info_at = history[min(step_idx, len(history) - 1)] if history else snap

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Step", int(snap["step"]))
    m2.metric("完成", int(info_at.get("completed", snap["completed"])))
    m3.metric("待派", int(info_at.get("pending", snap["pending"])))
    m4.metric("基尼", "%.3f" % snap["income_gini"])
    m5.metric("利用率", "%.1f%%" % (100.0 * snap["utilization"]))

    st.markdown(
        '<p class="warroom-caption">網格觀測 (Num_Grids×3)：空車 · 待派單 · '
        "模組一 D̂（EMA 需求代理，可替換為模組一預測檔）</p>",
        unsafe_allow_html=True,
    )

    tab_heat, tab_map, tab_fair, tab_flow, tab_ts, tab_ab = st.tabs(
        ["熱力圖", "司機地圖", "公平性", "訂單流", "時序 KPI", "策略對比"],
    )

    with tab_heat:
        layer = st.radio(
            "圖層",
            ["空車數", "待派單", "D̂ 需求預測", "供需缺口"],
            horizontal=True,
            label_visibility="collapsed",
        )
        if layer == "空車數":
            _plotly_chart(fig_grid_heatmap(snap["idle_grid"], "空車分布", "Greens"))
        elif layer == "待派單":
            _plotly_chart(fig_grid_heatmap(snap["pending_grid"], "待派單分布", "Oranges"))
        elif layer == "D̂ 需求預測":
            _plotly_chart(fig_grid_heatmap(snap["demand_hat_grid"], "未來 15 分鐘需求 D̂（代理）", "Blues"))
        else:
            _plotly_chart(fig_gap_heatmap(snap["gap_grid"]))

        c1, c2 = st.columns(2)
        with c1:
            _plotly_chart(fig_timeseries(history, "pending", "待派隊列", COLOR_PICKUP))
        with c2:
            _plotly_chart(fig_timeseries(history, "income_gini", "基尼係數", COLOR_TRIP))

    with tab_map:
        _plotly_chart(fig_drivers_map(snap))
        st.caption("綠=IDLE · 黃=PICKING(to_pickup) · 紅=TRIP(on_trip)")

    with tab_fair:
        col_l, col_r = st.columns([1, 1])
        with col_l:
            _plotly_chart(fig_lorenz(snap["incomes"], snap["income_gini"]))
        with col_r:
            _plotly_chart(fig_income_hist(snap["incomes"]))
            _plotly_chart(fig_timeseries(history, "total_revenue", "累積營收", COLOR_IDLE))
            incomes = np.asarray(snap["incomes"], dtype=np.float64)
            st.write(
                "**收入摘要** · 平均 `%.0f` · 中位數 `%.0f` · 標準差 `%.0f`"
                % (float(np.mean(incomes)), float(np.median(incomes)), float(np.std(incomes)))
            )

    with tab_flow:
        _plotly_chart(fig_sankey(snap["request_status"]))

    with tab_ts:
        a, b = st.columns(2)
        with a:
            _plotly_chart(fig_timeseries(history, "completed", "完成單", COLOR_IDLE))
        with b:
            _plotly_chart(fig_timeseries(history, "cancelled", "取消單", COLOR_TRIP))
        _plotly_chart(fig_timeseries(history, "driver_utilization", "司機利用率", COLOR_PICKUP))

    with tab_ab:
        if compare:
            name_b, hist_b, _ = compare
            _plotly_chart(fig_policy_compare(history, hist_b, policy, name_b))
            final_a, final_b = history[-1], hist_b[-1]
            t1, t2, t3 = st.columns(3)
            t1.metric("完成單 Δ", int(final_b["completed"] - final_a["completed"]))
            t2.metric("基尼 Δ", "%.3f" % (final_b["income_gini"] - final_a["income_gini"]))
            t3.metric("營收 Δ", "%.0f" % (final_b["total_revenue"] - final_a["total_revenue"]))
        else:
            st.info("在側欄開啟「策略 A/B 對比」並重新執行模擬。")


def main() -> None:
    st.set_page_config(page_title="LINE GO Gymnasium 模擬", layout="wide", page_icon="🚕")
    inject_theme()

    st.title("LINE GO Gymnasium 模擬")
    st.caption("Gymnasium 模擬 · 網格供需 · 司機 FSM · 基尼公平性 · DQN 戰力展示")

    with st.sidebar:
        st.header("控制面板")
        
        # 💡 1. 策略清單加入 "dqn"
        policy_options = ["nearest", "fair", "random", "dqn"]
        policy = st.selectbox("派遣策略", policy_options, index=3)  # 預設直接選 dqn
        
        # 💡 2. 當選擇 dqn 時，動態秀出模型檔案路徑輸入框
        model_path = "models/dqn_linego"
        if policy == "dqn" or st.get_option("server.enableCORS"): # 保留彈性
            model_path = st.text_input("DQN 模型路徑 (.zip)", value="models/dqn_linego")
            if not os.path.exists(model_path) and not os.path.exists(model_path + ".zip"):
                st.error(f"⚠️ 找不到模型：{model_path}，執行時將退回預設策略。")

        steps = st.slider("模擬步數", min_value=120, max_value=1200, value=480, step=60)
        seed = st.number_input("隨機種子", min_value=0, max_value=9999, value=42, step=1)
        grid_bins = st.slider("網格解析度", min_value=8, max_value=24, value=16, step=2)
        use_real_data = st.checkbox("使用 trip_driver_log", value=trip_driver_log_available())
        
        st.divider()
        compare_on = st.checkbox("策略 A/B 對比", value=False)
        policy_b = st.selectbox("對比策略 B", policy_options, index=0, disabled=not compare_on)
        
        # 💡 3. 如果對比策略選了 dqn，同樣需要模型路徑
        model_path_b = "models/dqn_linego"
        if compare_on and policy_b == "dqn":
            model_path_b = st.text_input("對比 DQN 模型路徑 (.zip)", value="models/dqn_linego", key="model_b")

        run_btn = st.button("執行模擬", type="primary", use_container_width=True)

    if run_btn:
        data_glob = resolve_trip_driver_log_glob()
        if use_real_data and not trip_driver_log_available(data_glob):
            st.warning("找不到 trip_driver_log：%s，改為合成需求。" % data_glob)

        with st.spinner("模擬進行中…"):
            # 💡 執行策略 A
            history, snapshots = run_simulation(
                policy=policy,
                n_steps=int(steps),
                seed=int(seed),
                use_real_data=use_real_data,
                grid_bins=int(grid_bins),
                model_path=model_path,
            )
            
            compare_data = None
            if compare_on and policy_b != policy:
                # 💡 執行策略 B
                hist_b, snap_b = run_simulation(
                    policy=policy_b,
                    n_steps=int(steps),
                    seed=int(seed),
                    use_real_data=use_real_data,
                    grid_bins=int(grid_bins),
                    model_path=model_path_b,
                )
                compare_data = (policy_b, hist_b, snap_b)
            elif compare_on:
                st.sidebar.warning("策略 A 與 B 相同，請選不同策略。")

        st.session_state["warroom"] = {
            "policy": policy,
            "seed": int(seed),
            "history": history,
            "snapshots": snapshots,
            "compare": compare_data,
        }
        _queue_replay_cmd("reset")

    if "warroom" not in st.session_state:
        st.info("請在左側設定參數後，點擊「執行模擬」啟動戰情室。")
        st.markdown(
            """
            **戰情室包含**
            - 三層熱力圖（空車 / 待派 / D̂）+ 供需缺口
            - 司機狀態散點地圖（時間軸重播）
            - Lorenz 曲線與基尼即時追蹤
            - 訂單 Sankey 與策略 A/B 賽馬圖 (支援 DQN 戰力展示)
            """
        )
        return

    data = st.session_state["warroom"]
    snapshots = data["snapshots"]
    step_idx = render_replay_sidebar(snapshots)

    st.success(
        "策略 `%s` · %d steps · seed %d · 按 **▶ 一鍵播放動畫** 或左側 **▶**"
        % (data["policy"], len(data["history"]), data.get("seed", 0))
    )
    render_warroom(
        policy=data["policy"],
        history=data["history"],
        snapshots=snapshots,
        step_idx=step_idx,
        compare=data.get("compare"),
    )
    tick_replay_autoplay(len(snapshots))


if __name__ == "__main__":
    main()
