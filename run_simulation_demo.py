from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np

from gymnasium_env_day1_4 import TaxiDispatchEnv, TripDriverLogAdapter, run_episode


def summarize(results: List[Dict[str, float]]) -> Dict[str, float]:
    keys = results[0].keys()
    return {k: float(np.mean([r[k] for r in results])) for k in keys}


def main() -> None:
    project_root = Path(__file__).resolve().parent
    data_glob = str(project_root / "5.Taxi 派遣邏輯優化" / "trip_driver_log" / "*.parquet")
    adapter = TripDriverLogAdapter(parquet_glob_path=data_glob, sample_rows=120000)

    policies = ["nearest", "fair", "random"]
    episodes = 6

    for policy in policies:
        env = TaxiDispatchEnv(
            n_drivers=80,
            max_steps=720,
            seed=42,
            data_adapter=adapter,
        )
        episode_results = []
        for e in range(episodes):
            episode_results.append(run_episode(env, policy=policy, seed=42 + e))

        avg = summarize(episode_results)
        print("=" * 60)
        print("Policy:", policy)
        for k, v in avg.items():
            print("%-20s %.4f" % (k, v))


if __name__ == "__main__":
    main()
