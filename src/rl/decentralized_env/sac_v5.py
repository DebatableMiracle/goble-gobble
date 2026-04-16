"""
SAC V5 Training Script - Attention-based Multi-Agent Coordination

Usage Examples:
--------------
# Full V5: Attention + Physics
python sac_v5.py --attention true --physics true --comm true --energy true \\
    --drones 5 --nodes 30 --timesteps 5000000

# V4 equivalent: No attention, full physics
python sac_v5.py --attention false --physics true --comm true --energy true \\
    --drones 5 --nodes 30 --timesteps 5000000

# V3 equivalent: No attention, no physics
python sac_v5.py --attention false --physics false \\
    --drones 5 --nodes 30 --timesteps 2000000

# Large scale test
python sac_v5.py --attention true --drones 15 --nodes 100 \\
    --bounds 1000 1000 400 --timesteps 10000000
"""

import argparse
import os
import sys
import time
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback

from decentralized_env_v5 import NetworkAwareIoTEnv
from enhanced_metrics_callback import EnhancedMetricsCallback


def str_to_bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


class VectorizedMarlAdapter(gym.Env):
    """SAC adapter - single-agent interface with shared policy"""
    def __init__(self, env_kwargs):
        super().__init__()
        self.core_env = NetworkAwareIoTEnv(**env_kwargs)
        self.num_envs = self.core_env.n_drones
        
        # Observation space
        if self.core_env.use_attention:
            from gymnasium import spaces
            self.observation_space = spaces.Dict({
                'own_state': spaces.Box(low=-np.inf, high=np.inf, shape=(10,), dtype=np.float32),
                'agents': spaces.Box(low=-np.inf, high=np.inf, shape=(self.core_env.max_agents, 6), dtype=np.float32),
                'nodes':spaces.Box(low=-np.inf, high=np.inf, shape=(self.core_env.max_nodes, 7), dtype=np.float32),
                'agent_mask': spaces.Box(low=0, high=1, shape=(self.core_env.max_agents,), dtype=np.float32),
                'node_mask': spaces.Box(low=0, high=1, shape=(self.core_env.max_nodes,), dtype=np.float32),
                'network_stats': spaces.Box(low=-np.inf, high=np.inf, shape=(5,), dtype=np.float32),
            })
        else:
            obs_dim = 10 + (self.core_env.k_nearest_drones * 6) + (self.core_env.k_nearest_nodes * 7) + 5
            self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)
        
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        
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

    def step(self, action):
        # Broadcast single action to all drones
        actions_list = [action for _ in range(self.num_envs)]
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
                
                IL_total = total_expired + total_overflow
                IL_rate = (IL_total / max(1, total_generated)) * 100.0
                
                self.logger.record('paper/IL_total', IL_total)
                self.logger.record('paper/IL_rate_percent', IL_rate)
                self.logger.record('metrics/collection_rate', info.get('collection_rate', 0))
                self.logger.record('metrics/avg_aoi', info.get('avg_aoi', 0))
                self.logger.record('metrics/avg_energy_remaining', info.get('avg_energy_remaining', 1.0))
                self.logger.record('metrics/comm_success_rate', info.get('comm_success_rate', 1.0))
                
                if len(self.episode_info_buffer) > 100:
                    self.episode_info_buffer.pop(0)
        
        return True


def parse_args():
    parser = argparse.ArgumentParser(description="SAC V5 - Attention-based MARL for FANET")
    
    parser.add_argument('--drones', type=int, default=5)
    parser.add_argument('--nodes', type=int, default=30)
    parser.add_argument('--bounds', nargs=3, type=float, default=None)
    parser.add_argument('--max-steps', type=int, default=500)
    
    parser.add_argument('--physics', type=str_to_bool, default=True)
    parser.add_argument('--comm', type=str_to_bool, default=True)
    parser.add_argument('--energy', type=str_to_bool, default=True)
    
    parser.add_argument('--attention', type=str_to_bool, default=False)
    parser.add_argument('--max-agents', type=int, default=50)
    parser.add_argument('--max-nodes', type=int, default=200)
    
    parser.add_argument('--timesteps', type=int, default=5_000_000)
    parser.add_argument('--log-dir', type=str, default='models/sac_v5')
    parser.add_argument('--seed', type=int, default=42)
    
    # Logging & Checkpoints
    parser.add_argument('--save-freq', type=int, default=50_000, help="Save checkpoint every N steps")
    parser.add_argument('--log-freq', type=int, default=1, help="Log metrics every N episodes")
    parser.add_argument('--tb-log', type=str_to_bool, default=True, help="Enable TensorBoard logging")
    parser.add_argument('--heatmaps', type=str_to_bool, default=True, help="Log spatial heatmaps")
    parser.add_argument('--heatmap-freq', type=int, default=100, help="Log heatmaps every N episodes")
    
    # Advanced Training Options
    parser.add_argument('--tb-name', type=str, default=None, help="Custom TensorBoard experiment name")
    parser.add_argument('--verbose', type=int, default=1, help="Verbosity level (0=silent, 1=info, 2=debug)")
    parser.add_argument('--progress-bar', type=str_to_bool, default=True, help="Show progress bar")
    parser.add_argument('--device', type=str, default='auto', help="Device: 'auto', 'cuda', or 'cpu'")

    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.log_dir, exist_ok=True)
    
    print("="*60)
    print("SAC V5 Training")
    print("="*60)
    print(f"Drones: {args.drones}, Nodes: {args.nodes}")
    print(f"Physics: {args.physics} (Comm: {args.comm}, Energy: {args.energy})")
    print(f"Attention: {args.attention}")
    print("="*60)
    
    env_kwargs = {
        'n_drones': args.drones,
        'n_nodes': args.nodes,
        'max_steps': args.max_steps,
        'seed': args.seed,
        'enable_physics': args.physics,
        'enable_comm_physics': args.comm,
        'enable_energy_physics': args.energy,
        'use_attention': args.attention,
        'max_agents': args.max_agents,
        'max_nodes': args.max_nodes,
    }
    
    if args.bounds:
        env_kwargs['bounds'] = tuple(args.bounds)
    
    env = VectorizedMarlAdapter(env_kwargs=env_kwargs)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n✓ Environment initialized")
    print(f"  Using device: {device}")
    
    
    # SAC network architecture
    policy_kwargs = dict(
        net_arch=dict(
            pi=[512, 512, 256],  # Actor
            qf=[512, 512, 256]   # Critic (Q-functions)
        ),
        activation_fn=nn.ReLU,
    )
    
    if args.attention:
        policy_kwargs['normalize_images'] = False
    
    model = SAC(
        "MultiInputPolicy" if args.attention else "MlpPolicy",
        env,
        policy_kwargs=policy_kwargs,
        learning_rate=3e-4,
        buffer_size=100_000,
        learning_starts=5000,
        batch_size=256,
        tau=0.005,
        gamma=0.99,
        ent_coef='auto',
        verbose=args.verbose,
        tensorboard_log=os.path.join(args.log_dir, "tb_logs",
        args.tb_name) if args.tb_name else os.path.join(args.log_dir, "tb_logs"),
        device=device,
        train_freq=1,
        gradient_steps=1,
    )
    
    checkpoint_callback = CheckpointCallback(
        save_freq=args.save_freq if hasattr(args, "save_freq") else 50_000,
        save_path=args.log_dir,
        name_prefix=f"sac_v5_{args.drones}x{args.nodes}_att{args.attention}",
    )
    
    metrics_callback = EnhancedMetricsCallback(env=env, log_heatmaps=True, heatmap_freq=100, verbose=1)
    
    print("\n✓ SAC Model initialized")
    print(f"  Policy: {'MultiInputPolicy' if args.attention else 'MlpPolicy'}")
    
    print("\n" + "="*60)
    print("Starting training...")
    print("="*60 + "\n")
    
    try:
        model.learn(
            total_timesteps=args.timesteps,
            callback=[checkpoint_callback, metrics_callback],
            log_interval=10,
            progress_bar=args.progress_bar
        )
    except KeyboardInterrupt:
        print("\n⚠ Training interrupted.")
    
    final_path = os.path.join(args.log_dir, f"sac_v5_final_{args.drones}x{args.nodes}")
    model.save(final_path)
    print(f"\n✓ Model saved: {final_path}")
    
    print(f"\nView logs: tensorboard --logdir {args.log_dir}/tb_logs")


if __name__ == "__main__":
    main()
