"""
DQN training for the multi-agent IoT environment by wrapping it as a single-agent Gym env
with MultiDiscrete actions (one discrete action per drone) and concatenated observations.
"""

import os
import sys
import numpy as np
import argparse
import pandas as pd
import matplotlib.pyplot as plt
from typing import Tuple, Dict, List

import gymnasium as gym
from gymnasium import spaces

# Add project root to path for absolute imports when running as a script
project_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.rl.environment import MultiAgentIoTEnvironment3D


class MultiAgentIoTGymEnv(gym.Env):
    """
    Gym wrapper that exposes MultiAgentIoTEnvironment as a single-agent env:
    - Observation: concatenation of all drone observations
    - Action: MultiDiscrete, each sub-action corresponds to one drone's action
    - Reward: sum of per-drone rewards (can be changed to mean if desired)
    - Done: same as underlying env
    """

    metadata = {"render_modes": []}

    def __init__(self, n_drones: int = 3, n_nodes: int = 8, env_width: int = 1000, env_height: int = 1000, max_steps: int = 300, **env_kwargs):
        super().__init__()
        self.env = MultiAgentIoTEnvironment3D(
            n_drones=n_drones,
            n_nodes=n_nodes,
            env_width=env_width,
            env_height=env_height,
            max_steps=max_steps,
            **env_kwargs,
        )

        self.n_drones = n_drones
        self.action_dim_per_drone = self.env.action_dim_per_drone
        self.state_dim_per_drone = self.env.state_dim_per_drone

        # Define action/observation spaces
        self.action_space = spaces.MultiDiscrete([self.action_dim_per_drone] * self.n_drones)
        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.state_dim_per_drone * self.n_drones,),
            dtype=np.float32,
        )

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            np.random.seed(seed)
        states = self.env.reset()  # List of per-drone observations
        obs = self._concat_states(states)
        return obs, {}

    def step(self, action: np.ndarray):
        # Expect action shape (n_drones,)
        if isinstance(action, (list, tuple)):
            actions = list(action)
        else:
            actions = action.tolist()

        next_states, rewards, done, info = self.env.step(actions)
        obs = self._concat_states(next_states)
        # Sum rewards across drones
        reward = float(np.sum(rewards))
        terminated = done
        truncated = False
        return obs, reward, terminated, truncated, info

    def _concat_states(self, states: List[np.ndarray]) -> np.ndarray:
        return np.concatenate(states, axis=0).astype(np.float32)


class DQNMultiDiscreteWrapper(gym.ActionWrapper):
    """
    Wrapper to convert MultiDiscrete action space to Discrete for DQN.
    DQN in stable-baselines3 doesn't directly support MultiDiscrete, so we flatten it.
    """
    def __init__(self, env):
        super().__init__(env)
        # Calculate total number of action combinations
        self.n_drones = env.n_drones
        self.action_dim_per_drone = env.action_dim_per_drone
        self.total_actions = self.action_dim_per_drone ** self.n_drones
        self.action_space = spaces.Discrete(self.total_actions)

    def action(self, action: int) -> np.ndarray:
        """Convert single discrete action to MultiDiscrete vector."""
        # Convert flat action index to MultiDiscrete
        actions = []
        remaining = action
        for i in range(self.n_drones):
            actions.append(remaining % self.action_dim_per_drone)
            remaining //= self.action_dim_per_drone
        return np.array(actions)


def train_dqn(
    total_timesteps: int = 100_000,
    n_drones: int = 3,
    n_nodes: int = 8,
    save_path: str = "models",
    log_dir: str = "models/tb_logs",
    max_steps: int = 300,
):
    from stable_baselines3 import DQN
    from stable_baselines3.common.callbacks import EvalCallback
    from stable_baselines3.common.monitor import Monitor

    os.makedirs(save_path, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    # Monitoring
    monitor_dir = os.path.join(log_dir, f"monitor_dqn_{n_drones}x{n_nodes}")
    os.makedirs(monitor_dir, exist_ok=True)

    # Heuristic scaling
    env_kwargs = {}
    dqn_kwargs = dict(
        learning_rate=1e-4,
        buffer_size=100000,
        learning_starts=1000,
        batch_size=32,
        gamma=0.99,
        target_update_interval=1000,
        exploration_fraction=0.1,
        exploration_final_eps=0.05,
    )
    scaled_timesteps = total_timesteps
    scaled_max_steps = max_steps

    if n_drones >= 5 and n_nodes >= 100:
        env_kwargs.update(
            dict(
                node_rate=0.02,
                node_capacity=20,
                drone_buffer_max=200,
                drone_comm_range=300.0,
                drone_max_energy=1800.0,
                overflow_penalty=-1.0,
                expiry_penalty=-3.0,
                delivery_reward_scale=12.0,
                collection_reward_scale=2.0,
                packet_ttl=300,
                loss_ratio_penalty_weight=8.0,
                delivery_ratio_bonus_weight=4.0,
            )
        )
        scaled_max_steps = max(max_steps, 600)
        dqn_kwargs.update(
            dict(
                learning_rate=3e-4,
                buffer_size=300000,
                batch_size=256,
                gamma=0.995,
                exploration_fraction=0.2,
                exploration_final_eps=0.02,
            )
        )
        scaled_timesteps = max(total_timesteps, 1_000_000)
    
    base_env = MultiAgentIoTGymEnv(n_drones=n_drones, n_nodes=n_nodes, max_steps=scaled_max_steps, **env_kwargs)
    env = DQNMultiDiscreteWrapper(base_env)
    env = Monitor(env, filename=os.path.join(monitor_dir, "train_monitor"))

    eval_env = DQNMultiDiscreteWrapper(
        MultiAgentIoTGymEnv(n_drones=n_drones, n_nodes=n_nodes, max_steps=scaled_max_steps, **env_kwargs)
    )
    eval_env = Monitor(eval_env, filename=os.path.join(monitor_dir, "eval_monitor"))

    model = DQN(
        policy="MlpPolicy",
        env=env,
        verbose=1,
        **dqn_kwargs,
        tensorboard_log=log_dir,
    )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=save_path,
        log_path=log_dir,
        eval_freq=10_000,
        deterministic=True,
        render=False,
    )

    model.learn(total_timesteps=scaled_timesteps, callback=eval_callback)

    model_path = os.path.join(save_path, f"dqn_multi_agent_{n_drones}x{n_nodes}.zip")
    model.save(model_path)
    print(f"Saved DQN model to: {model_path}")

    # Plot episode rewards from Monitor logs
    plots_dir = os.path.join(save_path, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    csv_path = os.path.join(monitor_dir, "train_monitor.monitor.csv")
    if os.path.exists(csv_path):
        try:
            df = pd.read_csv(csv_path, comment="#")
            if "r" in df.columns:
                plt.figure(figsize=(10, 6))
                plt.plot(df["r"].rolling(10).mean(), label="Episode reward (10-ep MA)")
                plt.plot(df["r"], alpha=0.3, label="Episode reward")
                plt.xlabel("Episode")
                plt.ylabel("Reward")
                plt.title(f"DQN Rewards {n_drones} drones x {n_nodes} nodes")
                plt.legend()
                out_png = os.path.join(plots_dir, f"dqn_rewards_{n_drones}x{n_nodes}.png")
                plt.savefig(out_png, dpi=200, bbox_inches="tight")
                plt.close()
                print(f"Saved DQN reward plot to: {out_png}")
        except Exception as e:
            print(f"Failed to plot DQN rewards: {e}")

    return model


def evaluate_dqn(model_path: str, n_episodes: int = 10, n_drones: int = 3, n_nodes: int = 8, max_steps: int = 300):
    from stable_baselines3 import DQN

    base_env = MultiAgentIoTGymEnv(n_drones=n_drones, n_nodes=n_nodes, max_steps=max_steps)
    env = DQNMultiDiscreteWrapper(base_env)
    model = DQN.load(model_path)

    rewards = []
    for _ in range(n_episodes):
        obs, _ = env.reset()
        done = False
        ep_reward = 0.0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            done = terminated or truncated
        rewards.append(ep_reward)

    print(f"Evaluation over {n_episodes} episodes: mean={np.mean(rewards):.2f} ± {np.std(rewards):.2f}")


def main():
    parser = argparse.ArgumentParser(description="Train DQN on Multi-Agent IoT Environment")
    parser.add_argument("--timesteps", type=int, default=50_000, help="Total training timesteps")
    parser.add_argument("--drones", type=int, default=3, help="Number of drones")
    parser.add_argument("--nodes", type=int, default=8, help="Number of IoT nodes")
    parser.add_argument("--save-path", type=str, default="models", help="Path to save models")
    parser.add_argument("--log-dir", type=str, default="models/tb_logs", help="TensorBoard log dir")
    parser.add_argument("--max-steps", type=int, default=300, help="Max steps per episode")
    parser.add_argument("--eval", action="store_true", help="Run evaluation only")
    parser.add_argument("--model-path", type=str, default="", help="Path to saved DQN model for eval")

    args = parser.parse_args()

    if args.eval:
        if not args.model_path:
            raise ValueError("--model-path must be provided for --eval")
        evaluate_dqn(args.model_path, n_episodes=10, n_drones=args.drones, n_nodes=args.nodes, max_steps=args.max_steps)
    else:
        model = train_dqn(
            total_timesteps=args.timesteps,
            n_drones=args.drones,
            n_nodes=args.nodes,
            save_path=args.save_path,
            log_dir=args.log_dir,
            max_steps=args.max_steps,
        )


if __name__ == "__main__":
    main()

