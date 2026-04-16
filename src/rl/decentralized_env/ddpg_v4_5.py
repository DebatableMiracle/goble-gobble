"""
Multi-Agent DDPG Training for V4.5 (Baseline Comparison)

Algorithm: Deep Deterministic Policy Gradient
Environment: V4.5 with realistic energy model (200 kJ, 1200 steps)

USAGE:
------
# Basic training (baseline)
python src/rl/decentralized_env/ddpg_v4_5.py

# Fast logging
python src/rl/decentralized_env/ddpg_v4_5.py --log-freq 1000

TENSORBOARD:
-----------
tensorboard --logdir models/ddpg_v4_5/tb_logs

NOTE:
DDPG is included as a baseline to compare with TD3's improvements:
- TD3 uses twin critics (DDPG uses single)
- TD3 uses delayed policy updates (DDPG doesn't)
- TD3 uses target smoothing (DDPG doesn't)
"""

import argparse
import os
import sys
import time
import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import DDPG
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

# Ensure we can import from src
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.rl.decentralized_env.decentralized_env_v4_5 import NetworkAwareIoTEnv
from src.rl.decentralized_env.enhanced_metrics_callback import EnhancedMetricsCallback


class VectorizedMarlAdapter(gym.Env):
    """Adapter for DDPG - Baseline comparison with TD3"""
    def __init__(self, env_kwargs):
        super().__init__()
        self.core_env = NetworkAwareIoTEnv(**env_kwargs)
        self.num_envs = self.core_env.n_drones
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(115,), dtype=np.float32
        )
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(3,), dtype=np.float32
        )
        
        self.episode_rewards = [0.0] * self.num_envs
        self.episode_lengths = [0] * self.num_envs
        self.episode_count = 0
        self.metadata = {"render_modes": []}

    def reset(self, seed=None, options=None):
        if seed is not None:
            np.random.seed(seed)
        obs_list = self.core_env.reset()
        self.episode_rewards = [0.0] * self.num_envs
        self.episode_lengths = [0] * self.num_envs
        return obs_list[0], {}

    def step(self, actions):
        if len(actions.shape) == 1:
            actions_list = [actions for _ in range(self.num_envs)]
        else:
            actions_list = actions
            
        obs_list, rewards, done, info = self.core_env.step(actions_list)
        total_reward = sum(rewards)
        
        for i in range(self.num_envs):
            self.episode_rewards[i] += rewards[i]
            self.episode_lengths[i] += 1
        
        step_info = {'agent_id': 0, **info}
        
        if done:
            step_info['episode'] = {
                'r': sum(self.episode_rewards) / self.num_envs,
                'l': self.episode_lengths[0],
                't': time.time()
            }
            step_info['is_success'] = info.get('collection_rate', 0) > 0.5
            step_info['terminal_observation'] = obs_list[0]
            
            new_obs_list = self.core_env.reset()
            self.episode_rewards = [0.0] * self.num_envs
            self.episode_lengths = [0] * self.num_envs
            self.episode_count += 1
            return new_obs_list[0], total_reward, done, False, step_info
        
        return obs_list[0], total_reward, done, False, step_info

    def close(self):
        pass


def parse_args():
    parser = argparse.ArgumentParser(
        description="Multi-Agent DDPG for V4.5 (Baseline Comparison)",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--drones", type=int, default=5)
    parser.add_argument("--nodes", type=int, default=30)
    parser.add_argument("--timesteps", type=int, default=2_000_000)
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--buffer-size", type=int, default=100_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--exploration-noise", type=float, default=0.1)
    parser.add_argument("--log-dir", type=str, default="models/ddpg_v4_5")
    parser.add_argument("--log-freq", type=int, default=2000, help="Log every N steps")
    parser.add_argument("--save-freq", type=int, default=50_000, help="Save checkpoint every N steps")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.log_dir, exist_ok=True)
    
    print("="*70)
    print("Multi-Agent DDPG - V4.5 (Baseline Comparison)")
    print("="*70)
    print(f"Drones: {args.drones}")
    print(f"Nodes: {args.nodes}")
    print(f"Episode Length: {args.max_steps} steps (20 minutes)")
    print(f"Total Timesteps: {args.timesteps:,}")
    print(f"Log Directory: {args.log_dir}")
    print("="*70)
    
    env = VectorizedMarlAdapter(
        env_kwargs={
            'n_drones': args.drones,
            'n_nodes': args.nodes,
            'max_steps': args.max_steps,
            'seed': args.seed,
            'enable_realistic_energy': True,
            'enable_communication_failures': True,
        }
    )
    
    # Wrap in DummyVecEnv and add reward normalization
    env = DummyVecEnv([lambda: env])
    env = VecNormalize(env, norm_obs=False, norm_reward=True, clip_reward=10.0, gamma=0.99)
    
    print(f"\n✓ Environment initialized (V4.5)")
    print(f"  Agents: {env.num_envs}")
    print(f"  Observation: {env.observation_space.shape}")
    print(f"  Action: {env.action_space.shape}")
    
    # Action noise
    n_actions = env.action_space.shape[0]
    action_noise = NormalActionNoise(
        mean=np.zeros(n_actions), 
        sigma=args.exploration_noise * np.ones(n_actions)
    )
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"  Device: {device}")
    
    # DDPG - Baseline (no twin Critics, no delayed updates)
    model = DDPG(
        "MlpPolicy",
        env,
        action_noise=action_noise,
        learning_rate=args.learning_rate,
        buffer_size=args.buffer_size,
        learning_starts=10000,
        batch_size=args.batch_size,
        tau=0.005,
        gamma=0.99,
        policy_kwargs=dict(
            net_arch=[256, 256, 128],
            activation_fn=torch.nn.ReLU,
        ),
        verbose=1,
        tensorboard_log=os.path.join(args.log_dir, "tb_logs"),
        device=device,
    )
    
    checkpoint_callback = CheckpointCallback(
        save_freq=args.save_freq,
        save_path=args.log_dir,
        name_prefix=f"ddpg_v4_5_{args.drones}x{args.nodes}",
        save_replay_buffer=True,
    )
    
    metrics_callback = EnhancedMetricsCallback(env=env, verbose=1)
    
    print("\n✓ DDPG Model initialized (Baseline)")
    print(f"  Architecture: [256, 256, 128]")
    print(f"  Single Q-Network (vs TD3's twin)")
    print(f"  No policy delay (vs TD3)")
    print(f"  Purpose: Baseline to show TD3 improvements")
    
    print("\n" + "="*70)
    print("Starting DDPG Training...")
    print("="*70 + "\n")
    
    try:
        model.learn(
            total_timesteps=args.timesteps,
            callback=[checkpoint_callback, metrics_callback],
            log_interval=1,  # Log every episode
            progress_bar=True
        )
    except KeyboardInterrupt:
        print("\n⚠ Training interrupted by user.")
    
    final_path = os.path.join(args.log_dir, f"ddpg_v4_5_final_{args.drones}x{args.nodes}")
    model.save(final_path)
    print(f"\n✓ Model saved: {final_path}")
    
    print("\n" + "="*70)
    print("Training Summary")
    print("="*70)
    print(f"Total timesteps: {model.num_timesteps:,}")
    print(f"Episodes: {env.episode_count}")
    print(f"\nView logs: tensorboard --logdir {args.log_dir}/tb_logs")
    print(f"Compare: python -m tensorboard.main --logdir models/")
    print("="*70)


if __name__ == "__main__":
    main()
