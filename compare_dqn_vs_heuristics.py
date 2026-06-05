from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from stable_baselines3 import DQN

from gymnasium_env_day1_4 import (
    TaxiDispatchEnv,
    TripDriverLogAdapter,
    resolve_trip_driver_log_glob,
    run_episode,
    trip_driver_log_available,
)
from linego_group1_demand_prediction.demand_predictor import DemandPredictor


def summarize(results: List[Dict[str, float]]) -> Dict[str, float]:
    keys = results[0].keys()
    return {k: float(np.mean([r[k] for r in results])) for k in keys}


def load_predictor_and_state(root: Path):
    predictor = None
    predictor_state = None
    g1_dir = root / "linego_group1_demand_prediction"
    state_path = g1_dir / "grid_demand_dataset.csv"
    if state_path.exists():
        try:
            predictor = DemandPredictor.from_dir(g1_dir)
            predictor_state = pd.read_csv(state_path)
            print("Loaded demand predictor and predictor state.")
        except Exception as exc:
            print(f"Warning: failed to load demand predictor/state: {exc}")
    return predictor, predictor_state


def make_env(seed: int, use_real_data: bool, max_steps: int = 720):
    data_glob = resolve_trip_driver_log_glob()
    adapter = None
    if use_real_data and trip_driver_log_available(data_glob):
        adapter = TripDriverLogAdapter(parquet_glob_path=data_glob, sample_rows=120000)

    root = Path(__file__).resolve().parent
    predictor, predictor_state = load_predictor_and_state(root)
    env = TaxiDispatchEnv(
        n_drivers=80,
        max_steps=max_steps,
        seed=seed,
        data_adapter=adapter,
        demand_predictor=predictor,
        demand_predictor_state=predictor_state,
    )
    return env


def run_dqn_episode(model: DQN, env: TaxiDispatchEnv, seed: Optional[int] = None) -> Dict[str, float]:
    obs, _ = env.reset(seed=seed)
    rewards: List[float] = []

    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(int(action))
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


def compare_policies(model_path: str, episodes: int = 5, use_real_data: bool = False):
    model = DQN.load(model_path)
    policies = ["nearest", "fair", "random"]
    results: Dict[str, List[Dict[str, float]]] = {policy: [] for policy in policies}
    results["dqn"] = []

    for i in range(episodes):
        seed = 42 + i
        # compare heuristic policies
        for policy in policies:
            env = make_env(seed=seed, use_real_data=use_real_data)
            results[policy].append(run_episode(env, policy=policy, seed=seed))
            env.close()

        # compare DQN
        dqn_env = make_env(seed=seed, use_real_data=use_real_data)
        results["dqn"].append(run_dqn_episode(model, dqn_env, seed=seed))
        dqn_env.close()

    print("\nComparison results (averaged over %d episodes):" % episodes)
    print("=" * 80)
    for policy, records in results.items():
        avg = summarize(records)
        print(f"Policy: {policy}")
        for key, value in avg.items():
            print(f"  {key:20s} {value:.4f}")
        print("-" * 80)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Compare DQN with nearest/fair/random policies.")
    parser.add_argument("--model-path", type=str, default="models/dqn_linego", help="Path to the saved DQN model")
    parser.add_argument("--episodes", type=int, default=6, help="Number of episodes to average")
    parser.add_argument("--use-real-data", action="store_true", help="Use real trip_driver_log distribution if available")
    args = parser.parse_args()

    compare_policies(args.model_path, episodes=args.episodes, use_real_data=args.use_real_data)
