
import argparse
import os
import sys
import time
import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import DDPG
from stable_baselines3.common.noise import NormalActionNoise, OrnsteinUhlenbeckActionNoise
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback

# Ensure we can import from src
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.rl.decentralized_env.decentralized_env_v3 import NetworkAwareIoTEnv


class VectorizedMarlAdapter(gym.Env):
    """Adapter for DDPG - inherits from gym.Env"""
    def __init__(self, env_kwargs):
        super().__init__()
        self.core_env = NetworkAwareIoTEnv(**env_kwargs)
        self.num_envs = self.core_env.n_drones
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(115,), dtype=np.float32)
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        
        self.episode_rewards = [0.0] * self.num_envs
        self.episode_lengths = [0] * self.num_envs
        self.episode_count = 0
        
        self.actions = [None] * self.num_envs
        self.metadata = {"render_modes": []}

    def reset(self, seed=None, options=None):
        if seed is not None:
            np.random.seed(seed)
        obs_list = self.core_env.reset()
        self.episode_rewards = [0.0] * self.num_envs
        self.episode_lengths = [0] * self.num_envs
        return obs_list[0], {}

    def step(self, actions):
        # Broadcast single action to all drones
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


class MetricsCallback(BaseCallback):
    """Same metrics callback"""
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_info_buffer = []
        
    def _on_step(self) -> bool:
        for info in self.locals.get('infos', []):
            if 'episode' in info:
                self.episode_info_buffer.append(info)
                
                total_generated = info.get('total_generated', 1)
                total_expired = info.get('total_expired', 0)
                total_overflow = info.get('total_overflow', 0)
                total_collected = info.get('total_collected', 0)
                
                IL_buffer = total_overflow
                IL_relay = total_expired
                IL_total = IL_buffer + IL_relay
                IL_rate = (IL_total / max(1, total_generated)) * 100.0
                
                self.logger.record('paper/IL_buffer_overflow', IL_buffer)
                self.logger.record('paper/IL_ttl_expiration', IL_relay)
                self.logger.record('paper/IL_total', IL_total)
                self.logger.record('paper/IL_rate_percent', IL_rate)
                self.logger.record('paper/episode_steps', info.get('step', 0))
                
                collection_rate = info.get('collection_rate', 0)
                packet_delivery_ratio = (total_collected / max(1, total_generated)) * 100.0
                
                self.logger.record('metrics/collection_rate', collection_rate)
                self.logger.record('metrics/packet_delivery_ratio', packet_delivery_ratio)
                self.logger.record('metrics/avg_aoi', info.get('avg_aoi', 0))
                self.logger.record('metrics/avg_buffer_fill', info.get('avg_buffer_fill', 0))
                self.logger.record('metrics/critical_nodes_count', len(info.get('critical_nodes', [])))
                
                self.logger.record('packets/generated', total_generated)
                self.logger.record('packets/collected', total_collected)
                self.logger.record('packets/expired', total_expired)
                self.logger.record('packets/overflow', total_overflow)
                
                is_success = (collection_rate > 0.8) and (IL_rate < 20.0)
                self.logger.record('summary/success', float(is_success))
                
                if len(self.episode_info_buffer) > 100:
                    self.episode_info_buffer.pop(0)
        
        return True


def parse_args():
    parser = argparse.ArgumentParser(description="DDPG for Decentralized UAV - V3")
    parser.add_argument("--drones", type=int, default=5)
    parser.add_argument("--nodes", type=int, default=30)
    parser.add_argument("--timesteps", type=int, default=2_000_000)
    parser.add_argument("--log-dir", type=str, default="models/ddpg_v3")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=500)
    return parser.parse_args()

def main():
    args = parse_args()
    os.makedirs(args.log_dir, exist_ok=True)
    
    print("="*60)
    print("DDPG V3 - Fixed Environment")
    print("="*60)
    print(f"Drones: {args.drones}")
    print(f"Nodes: {args.nodes}")
    print(f"Max Steps/Episode: {args.max_steps}")
    print(f"Total Timesteps: {args.timesteps:,}")
    print(f"Log Dir: {args.log_dir}")
    print("="*60)
    
    env = VectorizedMarlAdapter(
        env_kwargs={
            'n_drones': args.drones,
            'n_nodes': args.nodes,
            'max_steps': args.max_steps,
            'seed': args.seed,
            'collection_range': 100.0,
        }
    )
    
    print(f"\n✓ Environment initialized")
    print(f"  Agents (Batch Size): {env.num_envs}")
    print(f"  Observation Shape: {env.observation_space.shape}")
    print(f"  Action Shape: {env.action_space.shape}")
    
    # Ornstein-Uhlenbeck noise for DDPG (better for continuous control)
    n_actions = env.action_space.shape[0]
    action_noise = OrnsteinUhlenbeckActionNoise(
        mean=np.zeros(n_actions), 
        sigma=0.1 * np.ones(n_actions)
    )
    
    # Auto-detect GPU
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"  Using device: {device}")
    
    model = DDPG(
        "MlpPolicy",
        env,
        action_noise=action_noise,
        learning_rate=1e-3,
        buffer_size=100_000,
        learning_starts=5000,
        batch_size=256,
        tau=0.005,
        gamma=0.99,
        device=device,
        verbose=1,
        tensorboard_log=os.path.join(args.log_dir, "tb_logs"),
    )
    
    checkpoint_callback = CheckpointCallback(
        save_freq=50_000,
        save_path=args.log_dir,
        name_prefix=f"ddpg_v3_{args.drones}x{args.nodes}",
    )
    
    metrics_callback = MetricsCallback(verbose=1)
    
    print("\n✓ DDPG Model initialized")
    print("  Learning Rate: 1e-3")
    print("  Buffer Size: 200k")
    print("  Batch Size: 128")
    print("  Noise: Ornstein-Uhlenbeck")
    
    print("\n" + "="*60)
    print("Starting DDPG training...")
    print("="*60 + "\n")
    
    try:
        model.learn(
            total_timesteps=args.timesteps,
            callback=[checkpoint_callback, metrics_callback],
            log_interval=10,
            progress_bar=True
        )
    except KeyboardInterrupt:
        print("\n⚠ Training interrupted by user.")
    
    final_path = os.path.join(args.log_dir, f"ddpg_v3_final_{args.drones}x{args.nodes}")
    model.save(final_path)
    print(f"\n✓ Model saved: {final_path}")
    
    print("\n" + "="*60)
    print("Training Summary")
    print("="*60)
    print(f"Total timesteps: {model.num_timesteps:,}")
    print(f"Episodes: {env.episode_count}")
    print(f"\nView logs: tensorboard --logdir {args.log_dir}/tb_logs")
    print("="*60)

if __name__ == "__main__":
    main()
