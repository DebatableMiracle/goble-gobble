"""
SAC V6 Training Script - V4 + Mobile IoT Nodes

Usage:
------
# Static baseline (v4-equivalent)
python sac_v6.py --comms base --energy base --node-mobility false --timesteps 100000 --tb-name static_baseline

# Mobile Gauss-Markov
python sac_v6.py --comms base --energy base --node-mobility true --mobility-model gauss-markov --timesteps 2000000 --tb-name mobile_gm

# Full physics + mobile (hardest)
python sac_v6.py --comms sinr --energy rotary --node-mobility true --timesteps 5000000 --tb-name full_physics_mobile
"""

import argparse
import os
import sys
import time
import json
import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback

# Import v6 environment
sys.path.insert(0, os.path.dirname(__file__) + "/..")
from v6.decentralized_env_v6 import MobileIoTEnv


class VectorizedMarlAdapter(gym.Env):
    """SAC adapter for v6 - single-agent interface with shared policy"""
    def __init__(self, env_kwargs):
        super().__init__()
        self.core_env = MobileIoTEnv(**env_kwargs)
        self.num_envs = self.core_env.n_drones
        
        # Observation space (depends on mobility)
        obs_dim = self.core_env._obs_dim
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
    """V6 metrics callback with mobility tracking"""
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
                
                # Paper metrics
                self.logger.record('paper/IL_total', IL_total)
                self.logger.record('paper/IL_rate_percent', IL_rate)
                
                # Collection metrics
                self.logger.record('metrics/collection_rate', info.get('collection_rate', 0))
                self.logger.record('metrics/avg_aoi', info.get('avg_aoi', 0))
                self.logger.record('metrics/avg_energy_remaining', info.get('avg_energy_remaining', 1.0))
                self.logger.record('metrics/comm_success_rate', info.get('comm_success_rate', 1.0))
                
                # V6 NEW: Mobility metrics
                if 'avg_node_speed' in info:
                    self.logger.record('mobility/avg_node_speed', info['avg_node_speed'])
                    self.logger.record('mobility/mobile_nodes_count', info.get('mobile_nodes_count', 0))
                
                # Packet stats
                self.logger.record('packets/generated', total_generated)
                self.logger.record('packets/collected', total_collected)
                self.logger.record('packets/expired', total_expired)
                self.logger.record('packets/overflow', total_overflow)
                
                if len(self.episode_info_buffer) > 100:
                    self.episode_info_buffer.pop(0)
        
        return True


def str_to_bool(v):
    """Convert string to boolean"""
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected')


def parse_args():
    parser = argparse.ArgumentParser(description="SAC V6 - Mobile IoT Nodes")
    
    # Environment config
    parser.add_argument('--drones', type=int, default=5)
    parser.add_argument('--nodes', type=int, default=30)
    parser.add_argument('--max-steps', type=int, default=500)
    parser.add_argument('--seed', type=int, default=42)
    
    # V6 NEW: Modular physics configuration
    parser.add_argument('--comms', type=str, default='base', choices=['sinr', 'base'],
                        help="Communication model: sinr (Rayleigh fading) or base (deterministic)")
    parser.add_argument('--energy', type=str, default='base', choices=['rotary', 'base'],
                        help="Energy model: rotary (Zeng et al. 2019) or base (simple linear)")
    
    # V6 NEW: Mobility configuration
    parser.add_argument('--node-mobility', type=str_to_bool, default=False,
                        help="Enable mobile IoT nodes")
    parser.add_argument('--mobility-model', type=str, default='gauss-markov',
                        choices=['gauss-markov', 'random-waypoint'],
                        help="Mobility model type")
    parser.add_argument('--node-max-speed', type=float, default=2.0,
                        help="Maximum node velocity (m/s)")
    parser.add_argument('--mobility-alpha', type=float, default=0.75,
                        help="Gauss-Markov memory coefficient (0.75-0.8 recommended)")
    parser.add_argument('--mobility-mean-speed', type=float, default=1.0,
                        help="Gauss-Markov mean speed (m/s)")
    
    # Training config
    parser.add_argument('--timesteps', type=int, default=100_000,
                        help="Total training timesteps (100k for quick validation)")
    parser.add_argument('--log-dir', type=str, default='models/v6_experiments',
                        help="Base directory for saving models and logs")
    parser.add_argument('--tb-name', type=str, default=None,
                        help="Custom TensorBoard experiment name for tracking")
    
    # Advanced
    parser.add_argument('--save-freq', type=int, default=50_000)
    parser.add_argument('--verbose', type=int, default=1)
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Create log directory
    os.makedirs(args.log_dir, exist_ok=True)
    
    # Auto-generate tb_name if not provided
    if args.tb_name is None:
        mobility_str = f"{args.mobility_model}" if args.node_mobility else "static"
        args.tb_name = f"{mobility_str}_{args.comms}_{args.energy}_{args.drones}x{args.nodes}"
    
    print("="*60)
    print("SAC V6 Training - Mobile IoT Nodes")
    print("="*60)
    print(f"Drones: {args.drones}, Nodes: {args.nodes}")
    print(f"Comms: {args.comms}, Energy: {args.energy}")
    print(f"Mobility: {args.node_mobility} ({args.mobility_model if args.node_mobility else 'N/A'})")
    if args.node_mobility:
        print(f"  Max Speed: {args.node_max_speed} m/s, Alpha: {args.mobility_alpha}")
    print(f"Timesteps: {args.timesteps:,}")
    print(f"TensorBoard: {args.tb_name}")
    print("="*60)
    
    # Build mobility params
    mobility_params = {}
    if args.mobility_model == 'gauss-markov':
        mobility_params = {
            'alpha': args.mobility_alpha,
            'mean_speed': args.mobility_mean_speed,
            'sigma': 0.5
        }
    elif args.mobility_model == 'random-waypoint':
        mobility_params = {
            'min_speed': 0.5,
            'pause_time': 0.0
        }
    
    # Create environment
    env_kwargs = {
        'n_drones': args.drones,
        'n_nodes': args.nodes,
        'max_steps': args.max_steps,
        'seed': args.seed,
        'comms_model': args.comms,
        'energy_model': args.energy,
        'enable_mobility': args.node_mobility,
        'mobility_model': args.mobility_model,
        'node_max_speed': args.node_max_speed,
        'mobility_params': mobility_params,
    }
    
    env = VectorizedMarlAdapter(env_kwargs=env_kwargs)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n✓ Environment initialized")
    print(f"  Observation shape: {env.observation_space.shape}")
    print(f"  Device: {device}")
    
    # Save hyperparameters (for future reference)
    hparams = {
        **vars(args),
        'env_kwargs': env_kwargs,
        'device': device,
        'obs_dim': env.observation_space.shape[0],
    }
    hparam_path = os.path.join(args.log_dir, f"hparams_{args.tb_name}.json")
    with open(hparam_path, 'w') as f:
        json.dump(hparams, f, indent=2)
    print(f"✓ Saved hyperparameters: {hparam_path}")
    
    # Create SAC model
    model = SAC(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        buffer_size=100_000,
        learning_starts=5000,
        batch_size=256,
        tau=0.005,
        gamma=0.99,
        ent_coef='auto',
        verbose=args.verbose,
        tensorboard_log=os.path.join(args.log_dir, "tb_logs", args.tb_name),
        device=device,
        train_freq=1,
        gradient_steps=1,
    )
    
    # Callbacks
    checkpoint_callback = CheckpointCallback(
        save_freq=args.save_freq,
        save_path=os.path.join(args.log_dir, args.tb_name),
        name_prefix=f"sac_v6",
    )
    
    metrics_callback = MetricsCallback(verbose=1)
    
    print("\n✓ SAC model initialized")
    print("="*60)
    print("Starting training...")
    print("="*60 + "\n")
    
    try:
        model.learn(
            total_timesteps=args.timesteps,
            callback=[checkpoint_callback, metrics_callback],
            log_interval=10,
            progress_bar=True
        )
    except KeyboardInterrupt:
        print("\n⚠ Training interrupted")
    
    # Save final model
    final_path = os.path.join(args.log_dir, args.tb_name, "sac_v6_final")
    model.save(final_path)
    print(f"\n✓ Model saved: {final_path}")
    
    print("\n" + "="*60)
    print(f"View logs: tensorboard --logdir {args.log_dir}/tb_logs")
    print("="*60)


if __name__ == "__main__":
    main()
