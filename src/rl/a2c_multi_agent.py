"""
A2C training for the multi-agent IoT environment using the same Gym wrapper
and plotting setup as PPO. Chosen instead of SAC because SAC requires
continuous (Box) actions, while our env uses MultiDiscrete actions.
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import gymnasium as gym
from gymnasium import spaces

# Add project root to path for absolute imports when running as a script
project_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.rl.environment import MultiAgentIoTEnvironment3D


class MultiAgentIoTGymEnv(gym.Env):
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
        states = self.env.reset()
        return np.concatenate(states, axis=0).astype(np.float32), {}

    def step(self, action: np.ndarray):
        actions = action.tolist() if not isinstance(action, list) else action
        next_states, rewards, done, info = self.env.step(actions)
        obs = np.concatenate(next_states, axis=0).astype(np.float32)
        reward = float(np.sum(rewards))
        terminated = done
        truncated = False
        return obs, reward, terminated, truncated, info


def train_a2c(
    total_timesteps: int = 100_000,
    n_drones: int = 3,
    n_nodes: int = 8,
    save_path: str = "models",
    log_dir: str = "models/tb_logs",
    max_steps: int = 300,
):
    from stable_baselines3 import A2C
    from stable_baselines3.common.monitor import Monitor

    os.makedirs(save_path, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    monitor_dir = os.path.join(log_dir, f"monitor_a2c_{n_drones}x{n_nodes}")
    os.makedirs(monitor_dir, exist_ok=True)

    # Heuristic scaling for large problem sizes (e.g., 5x100)
    env_kwargs = {}
    a2c_kwargs = dict(
        learning_rate=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        n_steps=5,
    )
    scaled_timesteps = total_timesteps
    scaled_max_steps = max_steps

    if n_drones >= 5 and n_nodes >= 100:
        # Environment scaling to prevent immediate saturation and improve comms
        env_kwargs.update(
            dict(
                node_rate=0.02,                # lower per-node generation to control global load
                node_capacity=20,              # increase node buffer
                drone_buffer_max=200,          # larger drone buffers
                drone_comm_range=300.0,        # easier forwarding/collection
                drone_max_energy=1800.0,       # longer endurance
                overflow_penalty=-1.0,         # soften penalties to avoid dominating reward
                expiry_penalty=-3.0,
                delivery_reward_scale=12.0,    # slightly higher positive signal
                collection_reward_scale=2.0,
                packet_ttl=300,                # a bit more time before expiry at scale
                loss_ratio_penalty_weight=8.0,  # emphasize minimizing information loss
                delivery_ratio_bonus_weight=4.0,
            )
        )
        # Longer episodes for larger areas/queues
        scaled_max_steps = max(max_steps, 600)
        # A2C hyperparameters more stable on large joint spaces
        a2c_kwargs.update(
            dict(
                learning_rate=7e-4,
                gamma=0.995,
                gae_lambda=0.95,
                n_steps=128,
                ent_coef=0.01,
                vf_coef=0.5,
                max_grad_norm=0.5,
            )
        )
        # Train longer to cover huge state/action spaces
        scaled_timesteps = max(total_timesteps, 1_000_000)

    env = Monitor(MultiAgentIoTGymEnv(n_drones=n_drones, n_nodes=n_nodes, max_steps=scaled_max_steps, **env_kwargs),
                  filename=os.path.join(monitor_dir, "train_monitor"))

    model = A2C(
        policy="MlpPolicy",
        env=env,
        verbose=1,
        **a2c_kwargs,
        tensorboard_log=log_dir,
        device="cpu",
    )

    model.learn(total_timesteps=scaled_timesteps)

    model_path = os.path.join(save_path, f"a2c_multi_agent_{n_drones}x{n_nodes}.zip")
    model.save(model_path)
    print(f"Saved A2C model to: {model_path}")

    # Plot episode rewards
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
                plt.title(f"A2C Rewards {n_drones} drones x {n_nodes} nodes")
                plt.legend()
                out_png = os.path.join(plots_dir, f"a2c_rewards_{n_drones}x{n_nodes}.png")
                plt.savefig(out_png, dpi=200, bbox_inches="tight")
                plt.close()
                print(f"Saved A2C reward plot to: {out_png}")
        except Exception as e:
            print(f"Failed to plot A2C rewards: {e}")

    return model


def main():
    parser = argparse.ArgumentParser(description="Train A2C on Multi-Agent IoT Environment")
    parser.add_argument("--timesteps", type=int, default=50_000, help="Total training timesteps")
    parser.add_argument("--drones", type=int, default=3, help="Number of drones")
    parser.add_argument("--nodes", type=int, default=8, help="Number of IoT nodes")
    parser.add_argument("--save-path", type=str, default="models", help="Path to save models")
    parser.add_argument("--log-dir", type=str, default="models/tb_logs", help="TensorBoard log dir")
    parser.add_argument("--max-steps", type=int, default=300, help="Max steps per episode")

    args = parser.parse_args()

    train_a2c(
        total_timesteps=args.timesteps,
        n_drones=args.drones,
        n_nodes=args.nodes,
        save_path=args.save_path,
        log_dir=args.log_dir,
        max_steps=args.max_steps,
    )


if __name__ == "__main__":
    main()


