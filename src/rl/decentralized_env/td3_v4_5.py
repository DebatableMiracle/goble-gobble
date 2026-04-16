"""
Multi-Agent TD3 Training for V4.5 (Realistic 20-min UAV Missions)

Algorithm: Twin Delayed DDPG (TD3)
Environment: V4.5 with realistic energy model (200 kJ, 1200 steps)

USAGE:
------
python src/rl/decentralized_env/td3_v4_5.py --drones 5 --nodes 30 --timesteps 100000 --log-freq 1000 --log-dir models/v4.5run1
# Basic training (5 UAVs, 30 nodes, 2M timesteps)
python src/rl/decentralized_env/td3_v4_5.py

# Custom configuration
python src/rl/decentralized_env/td3_v4_5.py --drones 3 --nodes 20 --timesteps 5000000

# Fast logging for monitoring (every 1000 steps)
python src/rl/decentralized_env/td3_v4_5.py --log-freq 1000 --save-freq 25000

# With custom TensorBoard directory
python src/rl/decentralized_env/td3_v4_5.py --log-dir models/my_experiment

TENSORBOARD:
-----------
# View training metrics (energy, collection rate, AoI, etc.)
tensorboard --logdir models/td3_v4_5/tb_logs

METRICS LOGGED:
- Collection Rate, Information Loss (overflow + expired)
- Average Age of Information (AoI)
- Energy: Total consumed, Average remaining, Drones alive
- Communication success rate
- Episode rewards and lengths
"""

import argparse
import os
import sys
import time
import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import TD3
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
    """
    Adapter for TD3 - Single-agent wrapper for multi-agent environment.
    Tricks SB3 into training a shared policy by broadcasting actions.
    """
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
        # Broadcast single action to all drones (parameter sharing)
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
        description="Multi-Agent TD3 for V4.5 (Realistic 20-min UAV Missions)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Example: python td3_v4_5.py --drones 5 --nodes 30 --log-freq 1000"
    )
    # Environment
    parser.add_argument("--drones", type=int, default=5, help="Number of UAVs")
    parser.add_argument("--nodes", type=int, default=30, help="Number of IoT nodes")
    parser.add_argument("--max-steps", type=int, default=600, help="Episode length (600 = 10 min)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    
    # Training
    parser.add_argument("--timesteps", type=int, default=2_000_000, help="Total training timesteps")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--buffer-size", type=int, default=100_000, help="Replay buffer size")
    parser.add_argument("--batch-size", type=int, default=256, help="Batch size")
    parser.add_argument("--exploration-noise", type=float, default=0.1, help="Exploration noise std")
    
    # Logging & Checkpointing
    parser.add_argument("--log-dir", type=str, default="models/td3_v4_5", help="Directory for logs and checkpoints")
    parser.add_argument("--log-freq", type=int, default=2000, help="Log metrics every N steps to TensorBoard")
    parser.add_argument("--save-freq", type=int, default=50_000, help="Save checkpoint every N steps")
    
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.log_dir, exist_ok=True)
    
    print("="*70)
    print("Multi-Agent TD3 - V4.5 (Realistic Energy Model)")
    print("="*70)
    print(f"Drones: {args.drones}")
    print(f"Nodes: {args.nodes}")
    print(f"Episode Length: {args.max_steps} steps (10 minutes)")
    print(f"Total Timesteps: {args.timesteps:,}")
    print(f"Log Directory: {args.log_dir}")
    print(f"Learning Rate: {args.learning_rate}")
    print(f"Buffer Size: {args.buffer_size:,}")
    print(f"Batch Size: {args.batch_size}")
    print("="*70)
    
    # Create environment
    env = VectorizedMarlAdapter(
        env_kwargs={
            'n_drones': args.drones,
            'n_nodes': args.nodes,
            'max_steps': args.max_steps,
            'seed': args.seed,
            'collection_range': 100.0,
            'enable_realistic_energy': True,  # V4.5: Realistic physics
            'enable_communication_failures': True,  # V4.5: Rayleigh fading
        }
    )
    
    # Wrap in DummyVecEnv first (required for VecNormalize)
    env = DummyVecEnv([lambda: env])
    
    # Add reward normalization (critical for large rewards!)
    env = VecNormalize(
        env,
        norm_obs=False,  # Don't normalize observations
        norm_reward=True,  # Normalize rewards (running mean/std)
        clip_reward=10.0,  # Clip normalized rewards to [-10, 10]
        gamma=0.99,
    )
    
    print(f"\n✓ Environment initialized (V4.5)")
    print(f"  Agents (Parameter Sharing): {env.num_envs}")
    print(f"  Observation Shape: {env.observation_space.shape}")
    print(f"  Action Shape: {env.action_space.shape}")
    print(f"  Battery: 200 kJ (realistic)")
    
    # Action noise for exploration (Ornstein-Uhlenbeck alternative)
    n_actions = env.action_space.shape[0]
    action_noise = NormalActionNoise(
        mean=np.zeros(n_actions), 
        sigma=args.exploration_noise * np.ones(n_actions)
    )
    
    # Auto-detect GPU
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"  Device: {device}")
    
    # TD3 Model with SOTA hyperparameters
    model = TD3(
        "MlpPolicy",
        env,
        action_noise=action_noise,
        learning_rate=args.learning_rate,
        buffer_size=args.buffer_size,
        learning_starts=10000,  # Longer warmup for complex env
        batch_size=args.batch_size,
        tau=0.005,  # Soft target update
        gamma=0.99,  # Discount factor
        policy_delay=2,  # TD3 trick: delayed policy updates
        target_policy_noise=0.2,  # TD3 trick: target smoothing
        target_noise_clip=0.5,  # Clip noise
        policy_kwargs=dict(
            net_arch=[256, 256, 128],  # Deeper network for 115-dim obs
            activation_fn=torch.nn.ReLU,
        ),
        verbose=1,
        tensorboard_log=os.path.join(args.log_dir, "tb_logs"),
        device=device,
    )
    
    # Checkpointing callback
    checkpoint_callback = CheckpointCallback(
        save_freq=args.save_freq,  # Save every N timesteps
        save_path=args.log_dir,
        name_prefix=f"td3_v4_5_{args.drones}x{args.nodes}",
        save_replay_buffer=True,  # Save buffer for resume
        save_vecnormalize=False,
    )
    
    # Enhanced metrics callback
    metrics_callback = EnhancedMetricsCallback(env=env, verbose=1)
    
    print("\n✓ TD3 Model initialized (SOTA)")
    print(f"  Architecture: [256, 256, 128]")
    print(f"  Learning Rate: {args.learning_rate}")
    print(f"  Buffer Size: {args.buffer_size:,}")
    print(f"  Batch Size: {args.batch_size}")
    print(f"  Policy Delay: 2 (TD3)")
    print(f"  Target Smoothing: ✓")
    
    print("\n" + "="*70)
    print("Starting Multi-Agent TD3 Training...")
    print("="*70 + "\n")
    
    try:
        model.learn(
            total_timesteps=args.timesteps,
            callback=[checkpoint_callback, metrics_callback],
            log_interval=1,  # Log every episode for verbose output
            progress_bar=True
        )
    except KeyboardInterrupt:
        print("\n⚠ Training interrupted by user.")
    
    # Save final model
    final_path = os.path.join(args.log_dir, f"td3_v4_5_final_{args.drones}x{args.nodes}")
    model.save(final_path)
    print(f"\n✓ Model saved: {final_path}")
    
    print("\n" + "="*70)
    print("Training Summary")
    print("="*70)
    print(f"Total timesteps: {model.num_timesteps:,}")
    print(f"Episodes: {env.episode_count}")
    print(f"\nView logs: tensorboard --logdir {args.log_dir}/tb_logs")
    print(f"Resume training: python {__file__} --timesteps 5000000")
    print("="*70)


if __name__ == "__main__":
    main()
