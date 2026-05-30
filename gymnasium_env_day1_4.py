from __future__ import annotations

import glob
import os
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import duckdb
import numpy as np
import pandas as pd

# 台北營運區邊界（供戰情室地圖與網格熱力圖使用）
TAIPEI_LAT_RANGE = (24.90, 25.20)
TAIPEI_LNG_RANGE = (121.40, 121.70)

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:
    class _FallbackEnv(object):
        def reset(self, *args, **kwargs):
            return None

    class _FallbackDiscrete(object):
        def __init__(self, n: int):
            self.n = n

        def sample(self) -> int:
            return int(np.random.randint(0, self.n))

    class _FallbackBox(object):
        def __init__(self, low: float, high: float, shape: Tuple[int, ...], dtype=np.float32):
            self.low = low
            self.high = high
            self.shape = shape
            self.dtype = dtype

    class _FallbackGym(object):
        Env = _FallbackEnv

    class _FallbackSpaces(object):
        Discrete = _FallbackDiscrete
        Box = _FallbackBox

    gym = _FallbackGym()
    spaces = _FallbackSpaces()


class DriverStatus(str, Enum):
    OFFLINE = "offline"
    IDLE = "idle"
    TO_PICKUP = "to_pickup"
    ON_TRIP = "on_trip"
    RESTING = "resting"


class RequestStatus(str, Enum):
    PENDING = "pending"
    ASSIGNED = "assigned"
    COMPLETED = "completed"
    CANCELLED = "cancelled"


@dataclass
class RideRequest:
    request_id: int
    created_step: int
    origin_x: float
    origin_y: float
    dest_x: float
    dest_y: float
    expected_distance: float
    expected_eta: float
    surge_multiplier: float = 1.0
    status: RequestStatus = RequestStatus.PENDING
    assigned_driver_id: Optional[int] = None
    waiting_steps: int = 0


@dataclass
class Driver:
    driver_id: int
    x: float
    y: float
    status: DriverStatus = DriverStatus.IDLE
    income: float = 0.0
    fatigue: float = 0.0
    service_year: float = 1.0
    accept_rate_7d: float = 0.5
    active_request_id: Optional[int] = None
    eta_to_pickup: int = 0
    eta_to_dropoff: int = 0


class DriverStateMachine:
    _allowed_transitions: Dict[DriverStatus, set] = {
        DriverStatus.OFFLINE: {DriverStatus.IDLE},
        DriverStatus.IDLE: {DriverStatus.TO_PICKUP, DriverStatus.RESTING, DriverStatus.OFFLINE},
        DriverStatus.TO_PICKUP: {DriverStatus.ON_TRIP, DriverStatus.IDLE, DriverStatus.OFFLINE},
        DriverStatus.ON_TRIP: {DriverStatus.IDLE, DriverStatus.RESTING, DriverStatus.OFFLINE},
        DriverStatus.RESTING: {DriverStatus.IDLE, DriverStatus.OFFLINE},
    }

    def transit(self, driver: Driver, to_status: DriverStatus) -> None:
        if to_status not in self._allowed_transitions.get(driver.status, set()):
            raise ValueError("Invalid driver transition: %s -> %s" % (driver.status, to_status))
        driver.status = to_status


def default_trip_driver_log_glob() -> str:
    """Default parquet glob under repo-local `5.Taxi 派遣邏輯優化/trip_driver_log/`."""
    root = Path(__file__).resolve().parent
    return str(root / "5.Taxi 派遣邏輯優化" / "trip_driver_log" / "*.parquet")


def resolve_trip_driver_log_glob() -> str:
    """Resolve glob from TRIP_DRIVER_LOG_GLOB env or project default."""
    return os.environ.get("TRIP_DRIVER_LOG_GLOB", default_trip_driver_log_glob())


def trip_driver_log_available(glob_path: Optional[str] = None) -> bool:
    path = glob_path or resolve_trip_driver_log_glob()
    return bool(glob.glob(path))


class TripDriverLogAdapter:
    """Load sampling distributions from LINEGO trip_driver_log parquet files."""

    def __init__(self, parquet_glob_path: str, sample_rows: int = 200000):
        self.parquet_glob_path = parquet_glob_path
        self.sample_rows = sample_rows
        self.loaded = False
        self.df_sample: Optional[pd.DataFrame] = None
        self.driver_profiles: Optional[pd.DataFrame] = None
        self.origin_points: Optional[np.ndarray] = None

    def load(self) -> None:
        con = duckdb.connect()
        sql = f"""
        SELECT
            start_lat,
            start_lng,
            end_grid_id,
            start_grid_id,
            distance,
            eta,
            surge_multiplier,
            did_hash,
            COALESCE(service_year, 1) AS service_year,
            COALESCE(total_accept_7d, 0) AS total_accept_7d,
            COALESCE(total_reject_7d, 0) AS total_reject_7d,
            COALESCE(total_amount_7d, 0) AS total_amount_7d
        FROM read_parquet('{self.parquet_glob_path}')
        WHERE start_lat IS NOT NULL
          AND start_lng IS NOT NULL
          AND distance IS NOT NULL
          AND eta IS NOT NULL
        USING SAMPLE reservoir({self.sample_rows} ROWS)
        """
        df = con.execute(sql).df()

        if df.empty:
            raise ValueError("No rows loaded from trip_driver_log parquet files")

        df["distance"] = pd.to_numeric(df["distance"], errors="coerce")
        df["eta"] = pd.to_numeric(df["eta"], errors="coerce")
        df["surge_multiplier"] = pd.to_numeric(df["surge_multiplier"], errors="coerce").fillna(1.0)
        df = df.dropna(subset=["distance", "eta", "start_lat", "start_lng"])

        driver = (
            df.groupby("did_hash", as_index=False)
            .agg(
                avg_service_year=("service_year", "mean"),
                total_accept_7d=("total_accept_7d", "mean"),
                total_reject_7d=("total_reject_7d", "mean"),
                total_amount_7d=("total_amount_7d", "mean"),
                base_lat=("start_lat", "median"),
                base_lng=("start_lng", "median"),
            )
        )

        denom = driver["total_accept_7d"] + driver["total_reject_7d"]
        driver["accept_rate_7d"] = np.where(denom > 0, driver["total_accept_7d"] / denom, 0.5)

        self.df_sample = df
        self.driver_profiles = driver
        self.origin_points = df[["start_lat", "start_lng"]].to_numpy(dtype=np.float64)
        self.loaded = True

    def _check(self) -> None:
        if not self.loaded:
            self.load()

    def demand_lambda(self) -> float:
        self._check()
        # Conservative setting from sampled request density.
        return float(np.clip(len(self.df_sample) / 120000.0, 0.8, 3.2))

    def sample_origin(self, rng: np.random.Generator) -> Tuple[float, float]:
        self._check()
        idx = int(rng.integers(0, len(self.origin_points)))
        lat, lng = self.origin_points[idx]
        return float(lat), float(lng)

    def sample_trip(self, rng: np.random.Generator) -> Dict[str, float]:
        self._check()
        row = self.df_sample.iloc[int(rng.integers(0, len(self.df_sample)))]
        return {
            "distance": float(max(100.0, row["distance"])),
            "eta": float(max(30.0, row["eta"])),
            "surge_multiplier": float(max(1.0, row["surge_multiplier"])),
        }

    def sample_driver_profiles(self, n: int, rng: np.random.Generator) -> pd.DataFrame:
        self._check()
        if len(self.driver_profiles) == 0:
            raise ValueError("driver_profiles is empty")
        idx = rng.integers(0, len(self.driver_profiles), size=n)
        return self.driver_profiles.iloc[idx].reset_index(drop=True)


def gini_coefficient(values: List[float]) -> float:
    arr = np.asarray(values, dtype=np.float64).flatten()
    if arr.size == 0:
        return 0.0
    if np.any(arr < 0):
        raise ValueError("Gini coefficient expects non-negative values")
    total = float(arr.sum())
    if total == 0:
        return 0.0

    arr = np.sort(arr)
    n = arr.size
    idx = np.arange(1, n + 1, dtype=np.float64)
    gini = (2.0 * np.sum(idx * arr)) / (n * total) - (n + 1.0) / n
    return float(np.clip(gini, 0.0, 1.0))


class TaxiDispatchEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        n_drivers: int = 80,
        max_steps: int = 720,
        map_size: float = 10.0,
        demand_lambda: float = 1.6,
        max_pending: int = 200,
        max_wait_steps: int = 15,
        speed: float = 0.8,
        seed: Optional[int] = None,
        data_adapter: Optional[TripDriverLogAdapter] = None,
        grid_bins: int = 16,
    ):
        super().__init__()
        self.n_drivers = n_drivers
        self.max_steps = max_steps
        self.map_size = map_size
        self.grid_bins = max(4, int(grid_bins))
        self.demand_lambda = demand_lambda
        self.max_pending = max_pending
        self.max_wait_steps = max_wait_steps
        self.speed = speed
        self.data_adapter = data_adapter

        self.current_step = 0
        self.next_request_id = 1
        self._rng = np.random.default_rng(seed)

        self.state_machine = DriverStateMachine()
        self.drivers: List[Driver] = []
        self.requests: Dict[int, RideRequest] = {}
        self.pending_queue: List[int] = []

        self.total_completed = 0
        self.total_cancelled = 0
        self.total_revenue = 0.0
        self.sum_wait_steps_completed = 0
        self.demand_hat_grid = np.zeros((self.grid_bins, self.grid_bins), dtype=np.float32)

        self.action_space = spaces.Discrete(self.n_drivers + 1)
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(10,), dtype=np.float32)

        if self.data_adapter is not None:
            self.data_adapter.load()
            self.demand_lambda = self.data_adapter.demand_lambda()

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        self.current_step = 0
        self.next_request_id = 1
        self.requests = {}
        self.pending_queue = []

        self.total_completed = 0
        self.total_cancelled = 0
        self.total_revenue = 0.0
        self.sum_wait_steps_completed = 0
        self.demand_hat_grid = np.zeros((self.grid_bins, self.grid_bins), dtype=np.float32)

        self.drivers = self._init_drivers()

        observation = self._build_observation()
        info = self._build_info()
        info["phase"] = "reset"
        return observation, info

    def _init_drivers(self) -> List[Driver]:
        drivers: List[Driver] = []
        if self.data_adapter is None:
            for i in range(self.n_drivers):
                drivers.append(
                    Driver(
                        driver_id=i,
                        x=float(self._rng.uniform(0, self.map_size)),
                        y=float(self._rng.uniform(0, self.map_size)),
                        status=DriverStatus.IDLE,
                        service_year=float(self._rng.uniform(0.5, 8.0)),
                        accept_rate_7d=float(self._rng.uniform(0.35, 0.95)),
                    )
                )
            return drivers

        profiles = self.data_adapter.sample_driver_profiles(self.n_drivers, self._rng)
        lat_min, lat_max = profiles["base_lat"].min(), profiles["base_lat"].max()
        lng_min, lng_max = profiles["base_lng"].min(), profiles["base_lng"].max()

        for i, row in profiles.iterrows():
            x = self._normalize(float(row["base_lat"]), float(lat_min), float(lat_max)) * self.map_size
            y = self._normalize(float(row["base_lng"]), float(lng_min), float(lng_max)) * self.map_size
            drivers.append(
                Driver(
                    driver_id=i,
                    x=x,
                    y=y,
                    status=DriverStatus.IDLE,
                    service_year=float(max(0.5, row["avg_service_year"])),
                    accept_rate_7d=float(np.clip(row["accept_rate_7d"], 0.05, 0.99)),
                    income=float(max(0.0, row["total_amount_7d"] / 7.0)),
                )
            )
        return drivers

    def step(self, action: int):
        self.current_step += 1

        transition_penalty = self._update_driver_progress()
        generated = self._generate_requests()
        cancelled = self._update_waiting_and_cancellations()

        assignment_ok = self._apply_dispatch_action(int(action))

        reward = self._calculate_reward(
            assignment_ok=assignment_ok,
            transition_penalty=transition_penalty,
            n_new_requests=generated,
            n_cancelled=cancelled,
        )

        observation = self._build_observation()
        terminated = False
        truncated = self.current_step >= self.max_steps
        info = self._build_info()
        info.update({"new_requests": generated, "cancelled_this_step": cancelled, "assignment_ok": assignment_ok, "action": int(action)})
        return observation, reward, terminated, truncated, info

    def _build_info(self) -> Dict[str, Any]:
        incomes = [d.income for d in self.drivers]
        status_counts = {s.value: 0 for s in RequestStatus}
        for req in self.requests.values():
            status_counts[req.status.value] += 1
        return {
            "step": self.current_step,
            "completed": self.total_completed,
            "cancelled": self.total_cancelled,
            "pending": len(self.pending_queue),
            "avg_wait_completed": self._avg_wait_completed(),
            "total_revenue": self.total_revenue,
            "income_gini": gini_coefficient(incomes),
            "driver_utilization": self._utilization_ratio(),
            "request_status": status_counts,
        }

    def _bin_index(self, x: float, y: float) -> Tuple[int, int]:
        gx = int(np.clip(x / max(self.map_size, 1e-6) * self.grid_bins, 0, self.grid_bins - 1))
        gy = int(np.clip(y / max(self.map_size, 1e-6) * self.grid_bins, 0, self.grid_bins - 1))
        return gx, gy

    def _xy_to_geo(self, x: float, y: float) -> Tuple[float, float]:
        lat_min, lat_max = TAIPEI_LAT_RANGE
        lng_min, lng_max = TAIPEI_LNG_RANGE
        lat = lat_min + (x / max(self.map_size, 1e-6)) * (lat_max - lat_min)
        lng = lng_min + (y / max(self.map_size, 1e-6)) * (lng_max - lng_min)
        return float(lat), float(lng)

    def _update_demand_hat(self, new_origins: List[Tuple[float, float]]) -> None:
        self.demand_hat_grid *= 0.92
        for ox, oy in new_origins:
            i, j = self._bin_index(ox, oy)
            self.demand_hat_grid[i, j] += 1.0

    def build_warroom_snapshot(self) -> Dict[str, Any]:
        idle_grid = np.zeros((self.grid_bins, self.grid_bins), dtype=np.float32)
        pending_grid = np.zeros((self.grid_bins, self.grid_bins), dtype=np.float32)

        for d in self.drivers:
            if d.status == DriverStatus.IDLE:
                i, j = self._bin_index(d.x, d.y)
                idle_grid[i, j] += 1.0

        for req_id in self.pending_queue:
            req = self.requests[req_id]
            i, j = self._bin_index(req.origin_x, req.origin_y)
            pending_grid[i, j] += 1.0

        gap_grid = pending_grid - idle_grid
        drivers_payload = []
        for d in self.drivers:
            lat, lng = self._xy_to_geo(d.x, d.y)
            drivers_payload.append({
                "id": d.driver_id,
                "x": d.x,
                "y": d.y,
                "lat": lat,
                "lng": lng,
                "status": d.status.value,
                "income": float(d.income),
            })

        incomes = [d.income for d in self.drivers]
        status_counts = {s.value: 0 for s in RequestStatus}
        for req in self.requests.values():
            status_counts[req.status.value] += 1

        return {
            "step": self.current_step,
            "grid_bins": self.grid_bins,
            "idle_grid": idle_grid.tolist(),
            "pending_grid": pending_grid.tolist(),
            "demand_hat_grid": self.demand_hat_grid.copy().tolist(),
            "gap_grid": gap_grid.tolist(),
            "drivers": drivers_payload,
            "incomes": incomes,
            "income_gini": gini_coefficient(incomes),
            "request_status": status_counts,
            "completed": self.total_completed,
            "cancelled": self.total_cancelled,
            "pending": len(self.pending_queue),
            "utilization": self._utilization_ratio(),
            "total_revenue": float(self.total_revenue),
        }

    def _utilization_ratio(self) -> float:
        busy = sum(d.status in (DriverStatus.TO_PICKUP, DriverStatus.ON_TRIP) for d in self.drivers)
        return float(busy / max(1, self.n_drivers))

    def _avg_wait_completed(self) -> float:
        if self.total_completed == 0:
            return 0.0
        return self.sum_wait_steps_completed / float(self.total_completed)

    def _build_observation(self) -> np.ndarray:
        counts = {status: 0 for status in DriverStatus}
        incomes, fatigue, accept = [], [], []
        for d in self.drivers:
            counts[d.status] += 1
            incomes.append(d.income)
            fatigue.append(d.fatigue)
            accept.append(d.accept_rate_7d)

        idle_ratio = counts[DriverStatus.IDLE] / max(1, self.n_drivers)
        to_pickup_ratio = counts[DriverStatus.TO_PICKUP] / max(1, self.n_drivers)
        on_trip_ratio = counts[DriverStatus.ON_TRIP] / max(1, self.n_drivers)

        pending_norm = min(1.0, len(self.pending_queue) / max(1, self.max_pending))
        avg_wait_norm = min(1.0, self._avg_wait_completed() / max(1, self.max_wait_steps))
        completed_norm = min(1.0, self.total_completed / max(1, self.max_steps))
        cancellation_norm = min(1.0, self.total_cancelled / max(1, self.max_steps))
        gini = gini_coefficient(incomes)
        avg_fatigue = float(np.mean(fatigue)) if fatigue else 0.0
        avg_accept_rate = float(np.mean(accept)) if accept else 0.0

        return np.array([
            idle_ratio,
            to_pickup_ratio,
            on_trip_ratio,
            pending_norm,
            avg_wait_norm,
            completed_norm,
            cancellation_norm,
            gini,
            min(1.0, avg_fatigue),
            min(1.0, avg_accept_rate),
        ], dtype=np.float32)

    def _generate_requests(self) -> int:
        n_new = int(self._rng.poisson(self.demand_lambda))
        new_origins: List[Tuple[float, float]] = []
        for _ in range(n_new):
            if len(self.pending_queue) >= self.max_pending:
                break

            if self.data_adapter is None:
                ox, oy = self._sample_hotspot_point()
                dx, dy = self._sample_hotspot_point()
                expected_distance = self._distance(ox, oy, dx, dy) * 180.0
                expected_eta = max(40.0, expected_distance / 7.0)
                surge = float(np.clip(self._rng.normal(1.0, 0.05), 1.0, 1.5))
            else:
                lat1, lng1 = self.data_adapter.sample_origin(self._rng)
                lat2, lng2 = self.data_adapter.sample_origin(self._rng)
                trip = self.data_adapter.sample_trip(self._rng)
                ox, oy = self._geo_to_xy(lat1, lng1)
                dx, dy = self._geo_to_xy(lat2, lng2)
                expected_distance = trip["distance"]
                expected_eta = trip["eta"]
                surge = trip["surge_multiplier"]

            req = RideRequest(
                request_id=self.next_request_id,
                created_step=self.current_step,
                origin_x=ox,
                origin_y=oy,
                dest_x=dx,
                dest_y=dy,
                expected_distance=expected_distance,
                expected_eta=expected_eta,
                surge_multiplier=surge,
            )
            self.requests[req.request_id] = req
            self.pending_queue.append(req.request_id)
            new_origins.append((ox, oy))
            self.next_request_id += 1
        if new_origins:
            self._update_demand_hat(new_origins)
        return n_new

    def _geo_to_xy(self, lat: float, lng: float) -> Tuple[float, float]:
        # Taipei range approximate normalization
        lat_min, lat_max = 24.90, 25.20
        lng_min, lng_max = 121.40, 121.70
        x = self._normalize(lat, lat_min, lat_max) * self.map_size
        y = self._normalize(lng, lng_min, lng_max) * self.map_size
        return float(np.clip(x, 0.0, self.map_size)), float(np.clip(y, 0.0, self.map_size))

    @staticmethod
    def _normalize(v: float, lo: float, hi: float) -> float:
        if hi - lo <= 1e-12:
            return 0.5
        return (v - lo) / (hi - lo)

    def _sample_hotspot_point(self) -> Tuple[float, float]:
        hotspots = [(2.0, 2.0), (8.0, 3.0), (6.0, 8.0)]
        probs = [0.35, 0.40, 0.25]
        c = hotspots[int(self._rng.choice(len(hotspots), p=probs))]
        x = float(np.clip(self._rng.normal(c[0], 1.0), 0.0, self.map_size))
        y = float(np.clip(self._rng.normal(c[1], 1.0), 0.0, self.map_size))
        return x, y

    def _update_waiting_and_cancellations(self) -> int:
        cancelled_now = 0
        still_pending = []
        for req_id in self.pending_queue:
            req = self.requests[req_id]
            req.waiting_steps += 1
            if req.waiting_steps > self.max_wait_steps:
                req.status = RequestStatus.CANCELLED
                self.total_cancelled += 1
                cancelled_now += 1
            else:
                still_pending.append(req_id)
        self.pending_queue = still_pending
        return cancelled_now

    def _apply_dispatch_action(self, action: int) -> bool:
        if action == 0 or not self.pending_queue:
            return False
        driver_id = action - 1
        if not (0 <= driver_id < self.n_drivers):
            return False

        driver = self.drivers[driver_id]
        if driver.status != DriverStatus.IDLE:
            return False

        req_id = self.pending_queue.pop(0)
        req = self.requests[req_id]

        accept_prob = float(np.clip(0.25 + 0.7 * driver.accept_rate_7d - 0.15 * driver.fatigue, 0.05, 0.99))
        if float(self._rng.uniform()) > accept_prob:
            # Reject and return request to queue tail.
            self.pending_queue.append(req_id)
            return False

        req.status = RequestStatus.ASSIGNED
        req.assigned_driver_id = driver.driver_id

        dist_pickup = self._distance(driver.x, driver.y, req.origin_x, req.origin_y) * 250.0
        driver.active_request_id = req_id
        driver.eta_to_pickup = max(1, int(np.ceil(dist_pickup / 220.0)))
        driver.eta_to_dropoff = max(1, int(np.ceil(req.expected_eta / 30.0)))
        self.state_machine.transit(driver, DriverStatus.TO_PICKUP)
        return True

    def _update_driver_progress(self) -> float:
        penalty = 0.0
        for d in self.drivers:
            if d.status == DriverStatus.TO_PICKUP:
                d.eta_to_pickup -= 1
                if d.eta_to_pickup <= 0:
                    self.state_machine.transit(d, DriverStatus.ON_TRIP)
            elif d.status == DriverStatus.ON_TRIP:
                d.eta_to_dropoff -= 1
                if d.eta_to_dropoff <= 0:
                    self._finish_trip(d)
            elif d.status == DriverStatus.RESTING:
                d.fatigue = max(0.0, d.fatigue - 0.2)
                if d.fatigue <= 0.2:
                    self.state_machine.transit(d, DriverStatus.IDLE)
            else:
                d.fatigue = max(0.0, d.fatigue - 0.05)

            if d.status == DriverStatus.IDLE and d.fatigue >= 1.0:
                self.state_machine.transit(d, DriverStatus.RESTING)
                penalty -= 0.05
        return penalty

    def _finish_trip(self, driver: Driver) -> None:
        if driver.active_request_id is None:
            self.state_machine.transit(driver, DriverStatus.IDLE)
            return

        req = self.requests[driver.active_request_id]
        req.status = RequestStatus.COMPLETED

        driver.x = req.dest_x
        driver.y = req.dest_y

        fare = (70.0 + 0.12 * req.expected_distance + 0.35 * req.expected_eta) * req.surge_multiplier
        driver.income += fare
        driver.fatigue = min(1.5, driver.fatigue + 0.25)

        self.total_revenue += fare
        self.total_completed += 1
        self.sum_wait_steps_completed += req.waiting_steps

        driver.active_request_id = None
        driver.eta_to_pickup = 0
        driver.eta_to_dropoff = 0
        self.state_machine.transit(driver, DriverStatus.IDLE)

    def _calculate_reward(self, assignment_ok: bool, transition_penalty: float, n_new_requests: int, n_cancelled: int) -> float:
        completed_bonus = 1.0 * (self.total_completed / max(1, self.current_step))
        wait_penalty = -0.05 * len(self.pending_queue)
        cancellation_penalty = -0.8 * n_cancelled
        fairness_penalty = -0.3 * gini_coefficient([d.income for d in self.drivers])
        assignment_bonus = 0.2 if assignment_ok else -0.05
        demand_pressure_penalty = -0.01 * n_new_requests
        return float(completed_bonus + wait_penalty + cancellation_penalty + fairness_penalty + assignment_bonus + demand_pressure_penalty + transition_penalty)

    @staticmethod
    def _distance(x1: float, y1: float, x2: float, y2: float) -> float:
        return float(np.hypot(x1 - x2, y1 - y2))

    def render(self) -> None:
        info = self._build_info()
        print("step=%d pending=%d completed=%d cancelled=%d avg_wait=%.2f gini=%.3f util=%.2f" % (
            info["step"], info["pending"], info["completed"], info["cancelled"], info["avg_wait_completed"], info["income_gini"], info["driver_utilization"]
        ))


def select_action(env: TaxiDispatchEnv, policy: str = "nearest") -> int:
    if not env.pending_queue:
        return 0

    req = env.requests[env.pending_queue[0]]
    idle_drivers = [d for d in env.drivers if d.status == DriverStatus.IDLE]
    if not idle_drivers:
        return 0

    if policy == "random":
        return idle_drivers[int(env._rng.integers(0, len(idle_drivers)))].driver_id + 1

    if policy == "fair":
        incomes = np.array([d.income for d in env.drivers], dtype=np.float64)
        mean_income = float(np.mean(incomes))
        std_income = float(np.std(incomes) + 1e-6)

        best = None
        best_score = float("inf")
        for d in idle_drivers:
            dist = env._distance(d.x, d.y, req.origin_x, req.origin_y)
            income_z = (d.income - mean_income) / std_income
            accept_bonus = -0.5 * d.accept_rate_7d
            score = 0.85 * dist + 0.55 * income_z + accept_bonus
            if score < best_score:
                best_score = score
                best = d
        return best.driver_id + 1

    best = min(idle_drivers, key=lambda d: env._distance(d.x, d.y, req.origin_x, req.origin_y))
    return best.driver_id + 1


def run_episode(env: TaxiDispatchEnv, policy: str = "nearest", seed: Optional[int] = None) -> Dict[str, float]:
    env.reset(seed=seed)
    rewards: List[float] = []

    while True:
        action = select_action(env, policy=policy)
        _, reward, terminated, truncated, info = env.step(action)
        rewards.append(reward)
        if terminated or truncated:
            break

    return {
        "total_reward": float(np.sum(rewards)),
        "completed": float(info["completed"]),
        "cancelled": float(info["cancelled"]),
        "avg_wait_completed": float(info["avg_wait_completed"]),
        "income_gini": float(info["income_gini"]),
        "utilization": float(info["driver_utilization"]),
        "revenue": float(info["total_revenue"]),
    }


if __name__ == "__main__":
    env = TaxiDispatchEnv(n_drivers=80, max_steps=720, seed=42)
    for p in ["nearest", "fair", "random"]:
        print("policy=%s metrics=%s" % (p, run_episode(env, policy=p, seed=42)))
