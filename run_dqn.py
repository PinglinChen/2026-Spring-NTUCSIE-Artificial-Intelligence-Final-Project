"""run_dqn.py

Train a DQN agent on the TaxiDispatchEnv and save the trained model.

Usage:
    python3 run_dqn.py --timesteps 100000 --save-path models/dqn_linego.zip

This script will:
- create the environment (optionally using trip_driver_log and the demand predictor)
- wrap Gymnasium-style env into a Gym-compatible adapter
- train a DQN agent (stable-baselines3)
- save the trained model and run a short evaluation

"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch as th
import torch.nn as nn
import torch.nn.functional as F
import gymnasium as gym
import matplotlib.pyplot as plt

from stable_baselines3.common.policies import BasePolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor, create_mlp
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.dqn.dqn import DQN as SB3DQN
from stable_baselines3.dqn.policies import DQNPolicy, QNetwork

from gymnasium_env_day1_4 import (
    TaxiDispatchEnv,
    TripDriverLogAdapter,
    resolve_trip_driver_log_glob,
    trip_driver_log_available,
)
from linego_group1_demand_prediction.demand_predictor import DemandPredictor


class DuelingQNetwork(BasePolicy):
    """Dueling Q-network for discrete DQN policies."""

    def __init__(
        self,
        observation_space: gym.spaces.Space,
        action_space: gym.spaces.Discrete,
        features_extractor: BaseFeaturesExtractor | None,
        features_dim: int,
        net_arch: list[int] | None = None,
        activation_fn: type[nn.Module] = nn.ReLU,
        normalize_images: bool = True,
    ):
        super().__init__(
            observation_space,
            action_space,
            features_extractor=features_extractor,
            normalize_images=normalize_images,
        )

        if net_arch is None:
            net_arch = [64, 64]

        self.net_arch = net_arch
        self.activation_fn = activation_fn
        self.features_dim = features_dim

        action_dim = int(self.action_space.n)
        last_layer_dim = self.net_arch[-1] if len(self.net_arch) > 0 else self.features_dim

        if len(self.net_arch) > 1:
            self.feature_net = nn.Sequential(
                *create_mlp(self.features_dim, last_layer_dim, self.net_arch[:-1], self.activation_fn)
            )
        elif len(self.net_arch) == 1:
            self.feature_net = nn.Sequential(
                *create_mlp(self.features_dim, last_layer_dim, [], self.activation_fn)
            )
        else:
            self.feature_net = nn.Identity()

        self.advantage_net = nn.Sequential(*create_mlp(last_layer_dim, action_dim, [], self.activation_fn))
        self.value_net = nn.Sequential(*create_mlp(last_layer_dim, 1, [], self.activation_fn))

    def forward(self, obs: th.Tensor) -> th.Tensor:
        features = self.extract_features(obs, self.features_extractor)
        x = self.feature_net(features)
        advantage = self.advantage_net(x)
        value = self.value_net(x)
        return value + advantage - advantage.mean(dim=1, keepdim=True)

    def _predict(self, observation: th.Tensor, deterministic: bool = True) -> th.Tensor:
        q_values = self(observation)
        action = q_values.argmax(dim=1).reshape(-1)
        return action

    def _get_constructor_parameters(self) -> dict[str, Any]:
        data = super()._get_constructor_parameters()
        data.update(
            {
                "net_arch": self.net_arch,
                "activation_fn": self.activation_fn,
                "features_dim": self.features_dim,
            }
        )
        return data


class DuelingDQNPolicy(DQNPolicy):
    def make_q_net(self) -> QNetwork:
        net_args = self._update_features_extractor(self.net_args, features_extractor=None)
        return DuelingQNetwork(**net_args).to(self.device)


class MetricsCallback(BaseCallback):
    """Callback to collect reward and loss metrics during training."""
    def __init__(self):
        super().__init__()
        self.rewards = []
        self.losses = []
        self.timesteps_list = []

    def _on_step(self) -> bool:
        # Collect metrics every log_interval
        if self.num_timesteps % 5000 == 0:
            ep_rew_mean = np.nan
            if hasattr(self.model, "ep_info_buffer") and len(self.model.ep_info_buffer) > 0:
                ep_rew_mean = np.mean([info["r"] for info in self.model.ep_info_buffer if "r" in info])
            if np.isnan(ep_rew_mean) and hasattr(self.model.logger, "name_to_value"):
                ep_rew_mean = self.model.logger.name_to_value.get("rollout/ep_rew_mean", np.nan)

            loss = np.nan
            if hasattr(self.model.logger, "name_to_value"):
                loss = self.model.logger.name_to_value.get("train/loss", np.nan)

            self.rewards.append(float(ep_rew_mean) if not np.isnan(ep_rew_mean) else 0.0)
            self.losses.append(float(loss) if not np.isnan(loss) else 0.0)
            self.timesteps_list.append(self.num_timesteps)
        return True


class DoubleDQN(SB3DQN):
    def train(self, gradient_steps: int, batch_size: int = 100) -> None:
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)

        losses = []
        for _ in range(gradient_steps):
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)  # type: ignore[union-attr]
            discounts = replay_data.discounts if replay_data.discounts is not None else self.gamma

            with th.no_grad():
                next_q_values_online = self.q_net(replay_data.next_observations)
                next_actions = next_q_values_online.argmax(dim=1).unsqueeze(1)
                next_q_values_target = self.q_net_target(replay_data.next_observations)
                next_q_values = next_q_values_target.gather(dim=1, index=next_actions)
                target_q_values = replay_data.rewards + (1 - replay_data.dones) * discounts * next_q_values

            current_q_values = self.q_net(replay_data.observations)
            current_q_values = th.gather(current_q_values, dim=1, index=replay_data.actions.long())

            loss = F.smooth_l1_loss(current_q_values, target_q_values)
            losses.append(loss.item())

            self.policy.optimizer.zero_grad()
            loss.backward()
            th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()

        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/loss", float(np.mean(losses)))



class GymnasiumToGymAdapter(gym.Env):
    """Wrap TaxiDispatchEnv (Gymnasium-style) to Gym-style reset/step return signatures.

    - env.reset() -> observation, info
    - env.step() -> observation, reward, terminated, truncated, info

    This adapter exposes Gym-like methods expected by stable-baselines3.
    """

    metadata = {"render.modes": ["human"]}

    def __init__(self, env: Any):
        super().__init__()
        self.env = env
        self.action_space = env.action_space
        self.observation_space = env.observation_space

    def reset(self, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(int(action))
        return obs, float(reward), terminated, truncated, info

    def render(self, mode="human"):
        return self.env.render()

    def close(self):
        try:
            return self.env.close()
        except Exception:
            return None


def make_env_fn(n_steps: int, seed: int, use_real_data: bool, grid_bins: int):
    data_glob = resolve_trip_driver_log_glob()
    adapter = None
    if use_real_data and trip_driver_log_available(data_glob):
        adapter = TripDriverLogAdapter(data_glob, sample_rows=120000)

    # Try loading demand predictor and state if available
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

    def _init():
        env = TaxiDispatchEnv(
            n_drivers=80,
            #max_steps=n_steps,
            max_steps=720,
            seed=seed,
            data_adapter=adapter,
            demand_predictor=predictor,
            demand_predictor_state=predictor_state,
            grid_bins=grid_bins,
        )
        #return GymnasiumToGymAdapter(env)
        adapted_env = GymnasiumToGymAdapter(env)
        return Monitor(adapted_env)

    return _init


def train(args: argparse.Namespace) -> None:
    env_fn = make_env_fn(args.timesteps, args.seed, args.use_real_data, args.grid_bins)
    vec_env = DummyVecEnv([env_fn])

    model = DoubleDQN(
        DuelingDQNPolicy,
        vec_env,
        #learning_rate=1e-3,
        learning_rate=5e-4,
        buffer_size=50_000,
        batch_size=64,
        gamma=0.98,
        train_freq=4,
        target_update_interval=1000,
        verbose=1,
        tensorboard_log=str(Path(args.save_path).parent / "tb_logs") if args.save_path else None,
        #policy_kwargs={"net_arch": [64, 64]},
        policy_kwargs={"net_arch": [128, 128]},
        exploration_initial_eps=1.0,
        exploration_fraction=0.4,
        exploration_final_eps=0.10,
    )

    # Setup metrics callback
    metrics_callback = MetricsCallback()

    print(f"Training Double DQN + dueling for {args.timesteps} timesteps...")
    model.learn(total_timesteps=int(args.timesteps), callback=metrics_callback)

    if args.save_path:
        Path(args.save_path).parent.mkdir(parents=True, exist_ok=True)
        model.save(args.save_path)
        print(f"Saved model to {args.save_path}")

    # Plot training metrics
    if metrics_callback.timesteps_list:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4))
        
        ax1.plot(metrics_callback.timesteps_list, metrics_callback.rewards, 'b-', linewidth=2)
        ax1.set_xlabel('Timesteps')
        ax1.set_ylabel('Episode Reward Mean')
        ax1.set_title('Training Reward Over Time')
        ax1.grid(True, alpha=0.3)
        
        ax2.plot(metrics_callback.timesteps_list, metrics_callback.losses, 'r-', linewidth=2)
        ax2.set_xlabel('Timesteps')
        ax2.set_ylabel('Loss')
        ax2.set_title('Training Loss Over Time')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plot_path = Path(args.save_path).parent / "training_metrics.png"
        plt.savefig(plot_path, dpi=100)
        print(f"Saved training metrics plot to {plot_path}")
        plt.close()

    # quick evaluation
    eval_env = env_fn()
    n_eval = 5
    rewards = []
    for i in range(n_eval):
        obs, _ = eval_env.reset()
        done = False
        ep_rew = 0.0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = eval_env.step(action)
            done = terminated or truncated
            ep_rew += float(reward)
        rewards.append(ep_rew)
    print(f"Average eval reward over {n_eval} episodes: {np.mean(rewards):.4f}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--timesteps", type=int, default=100000)
    p.add_argument("--save-path", type=str, default="models/dqn_linego")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--use-real-data", dest="use_real_data", action="store_true")
    p.add_argument("--grid-bins", type=int, default=16)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
