
import argparse
import os
import sys
import time
import gymnasium as gym
import numpy as np
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback
from stable_baselines3.common.monitor import Monitor

# Ensure we can import from src
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Import the FIXED v3 environment
from src.rl.decentralized_env.decentralized_env_v3 import NetworkAwareIoTEnv


class VectorizedMarlAdapter(DummyVecEnv):
    """
    FIXED: Properly handles terminal observations and episode statistics.
    Tricks SB3 into thinking it has N parallel environments, 
    when it actually has 1 environment with N agents.
    """
    def __init__(self, env_kwargs):
        self.core_env = NetworkAwareIoTEnv(**env_kwargs)
        self.num_envs = self.core_env.n_drones
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(115,), dtype=np.float32)
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        
        # Episode tracking for proper logging
        self.episode_rewards = [0.0] * self.num_envs
        self.episode_lengths = [0] * self.num_envs
        self.episode_count = 0
        
        # Buffer for actions
        self.actions = [None] * self.num_envs
        
        # We don't call super().__init__ because we override everything needed.
        # But SB3 expects specific attributes:
        self.keys = []
        self.buf_obs = None
        self.buf_dones = None
        self.buf_rews = None
        self.buf_infos = None
        self.metadata = {"render_modes": []}

    def reset(self):
        obs_list = self.core_env.reset()
        
        # Reset episode tracking
        self.episode_rewards = [0.0] * self.num_envs
        self.episode_lengths = [0] * self.num_envs
        
        return np.stack(obs_list)

    def step_async(self, actions):
        self.actions = actions

    def step_wait(self):
        # Apply all actions at once
        obs_list, rewards, done, info = self.core_env.step(self.actions)
        
        # Update episode tracking
        for i in range(self.num_envs):
            self.episode_rewards[i] += rewards[i]
            self.episode_lengths[i] += 1
        
        # Prepare info dicts for each "environment"
        infos = []
        for i in range(self.num_envs):
            agent_info = {
                'agent_id': i,
                **info  # Include shared environment stats
            }
            
            # If episode done, add episode statistics for logging
            if done:
                agent_info['episode'] = {
                    'r': self.episode_rewards[i],  # SB3 looks for this
                    'l': self.episode_lengths[i],  # SB3 looks for this
                    't': time.time()
                }
                # Also add our custom metrics
                agent_info['is_success'] = info.get('collection_rate', 0) > 0.5
            
            infos.append(agent_info)
        
        # FIXED: Handle terminal observations correctly
        if done:
            # Store terminal observations in info
            terminal_obs = np.stack(obs_list)
            for i, inf in enumerate(infos):
                inf['terminal_observation'] = terminal_obs[i]
            
            # Reset environment and return NEW initial observations
            new_obs_list = self.core_env.reset()
            
            # Reset episode tracking
            self.episode_rewards = [0.0] * self.num_envs
            self.episode_lengths = [0] * self.num_envs
            self.episode_count += 1
            
            return (
                np.stack(new_obs_list), 
                np.array(rewards, dtype=np.float32), 
                np.array([True] * self.num_envs, dtype=bool), 
                infos
            )
        
        return (
            np.stack(obs_list), 
            np.array(rewards, dtype=np.float32), 
            np.array([False] * self.num_envs, dtype=bool), 
            infos
        )

    def close(self):
        pass
    
    def get_attr(self, attr_name, indices=None):
        return [getattr(self.core_env, attr_name) for _ in range(self.num_envs)]


class MetricsCallback(BaseCallback):
    """
    Custom callback to log paper-relevant metrics to TensorBoard.
    Tracks: EC_total (Energy Consumption), IL_total (Information Loss), 
    Collection Rate, AoI, and Packet Delivery Ratio.
    """
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_info_buffer = []
        
    def _on_step(self) -> bool:
        # Collect episode info from all parallel environments
        for info in self.locals.get('infos', []):
            if 'episode' in info:
                self.episode_info_buffer.append(info)
                
                # ========================================
                # PAPER METRICS: Information Loss (IL)
                # ========================================
                # IL_total = IL_buffer_overflow + IL_TTL_expiration
                total_generated = info.get('total_generated', 1)
                total_expired = info.get('total_expired', 0)
                total_overflow = info.get('total_overflow', 0)
                total_collected = info.get('total_collected', 0)
                
                # Information Loss components
                IL_buffer = total_overflow  # Packets lost due to buffer overflow
                IL_relay = total_expired    # Packets lost due to TTL expiration
                IL_total = IL_buffer + IL_relay
                
                # Information Loss Rate (as percentage)
                IL_rate = (IL_total / max(1, total_generated)) * 100.0
                
                self.logger.record('paper/IL_buffer_overflow', IL_buffer)
                self.logger.record('paper/IL_ttl_expiration', IL_relay)
                self.logger.record('paper/IL_total', IL_total)
                self.logger.record('paper/IL_rate_percent', IL_rate)
                
                # ========================================
                # PAPER METRICS: Energy Consumption (EC)
                # ========================================
                # Note: Energy tracking needs to be added to environment
                # For now, we estimate based on episode length and actions
                episode_length = info.get('step', 0)
                
                # Placeholder - TODO: Add actual energy tracking to environment
                # EC_total = EC_movement + EC_hovering + EC_collection
                # For now, just log episode length as proxy
                self.logger.record('paper/episode_steps', episode_length)
                
                # ========================================
                # COLLECTION METRICS
                # ========================================
                collection_rate = info.get('collection_rate', 0)
                packet_delivery_ratio = (total_collected / max(1, total_generated)) * 100.0
                
                self.logger.record('metrics/collection_rate', collection_rate)
                self.logger.record('metrics/packet_delivery_ratio', packet_delivery_ratio)
                
                # ========================================
                # AGE OF INFORMATION (AoI)
                # ========================================
                avg_aoi = info.get('avg_aoi', 0)
                self.logger.record('metrics/avg_aoi', avg_aoi)
                
                # ========================================
                # BUFFER METRICS
                # ========================================
                avg_buffer_fill = info.get('avg_buffer_fill', 0)
                critical_nodes = len(info.get('critical_nodes', []))
                
                self.logger.record('metrics/avg_buffer_fill', avg_buffer_fill)
                self.logger.record('metrics/critical_nodes_count', critical_nodes)
                
                # ========================================
                # PACKET STATISTICS
                # ========================================
                self.logger.record('packets/generated', total_generated)
                self.logger.record('packets/collected', total_collected)
                self.logger.record('packets/expired', total_expired)
                self.logger.record('packets/overflow', total_overflow)
                
                # ========================================
                # SUMMARY STATISTICS
                # ========================================
                # Success is defined as >80% collection rate and <20% IL rate
                is_success = (collection_rate > 0.8) and (IL_rate < 20.0)
                self.logger.record('summary/success', float(is_success))
                
                # Keep only last 100 episodes in buffer
                if len(self.episode_info_buffer) > 100:
                    self.episode_info_buffer.pop(0)
        
        return True


def parse_args():
    parser = argparse.ArgumentParser(description="Independent PPO (Parameter Sharing) for Decentralized UAV - V3 Fixed")
    parser.add_argument("--drones", type=int, default=5, help="Number of drones")
    parser.add_argument("--nodes", type=int, default=30, help="Number of IoT nodes")
    parser.add_argument("--timesteps", type=int, default=2_000_000, help="Total training steps")
    parser.add_argument("--log-dir", type=str, default="models/ippo_v3", help="Log directory")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=500, help="Max steps per episode")
    return parser.parse_args()

def main():
    args = parse_args()
    os.makedirs(args.log_dir, exist_ok=True)
    
    print("="*60)
    print("IPPO V3 - Fixed Environment")
    print("="*60)
    print(f"Drones: {args.drones}")
    print(f"Nodes: {args.nodes}")
    print(f"Max Steps/Episode: {args.max_steps}")
    print(f"Total Timesteps: {args.timesteps:,}")
    print(f"Log Dir: {args.log_dir}")
    print("="*60)
    
    # 1. Create the Vectorized Adapter with FIXED wrapper
    env = VectorizedMarlAdapter(
        env_kwargs={
            'n_drones': args.drones,
            'n_nodes': args.nodes,
            'max_steps': args.max_steps,
            'seed': args.seed,
            'collection_range': 100.0,  # Increased from 50m
        }
    )
    
    print(f"\n✓ Environment initialized")
    print(f"  Core Env: 1 instance")
    print(f"  Agents (Batch Size): {env.num_envs}")
    print(f"  Observation Shape: {env.observation_space.shape}")
    print(f"  Action Shape: {env.action_space.shape}")
    print(f"  Collection Range: 100m")
    
    # 2. Train PPO with better hyperparameters
    model = PPO(
        "MlpPolicy",
        env,
        policy_kwargs=dict(
            net_arch=[256, 256, 128],
            activation_fn=nn.ReLU
        ),
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64 * args.drones,  # Bigger batch since we have N agents
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        clip_range_vf=None,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        verbose=1,
        tensorboard_log=os.path.join(args.log_dir, "tb_logs"),
        device='cpu'  # Avoiding GPU overhead for small MLP
    )
    
    # 3. Callbacks
    checkpoint_callback = CheckpointCallback(
        save_freq=50_000,
        save_path=args.log_dir,
        name_prefix=f"ippo_v3_{args.drones}x{args.nodes}",
        save_vecnormalize=True
    )
    
    metrics_callback = MetricsCallback(verbose=1)
    
    print("\n✓ Model initialized")
    print("  Policy: MlpPolicy [256, 256, 128]")
    print("  Learning Rate: 3e-4")
    print("  Batch Size:", 64 * args.drones)
    
    print("\n" + "="*60)
    print("Starting training...")
    print("="*60 + "\n")
    
    try:
        model.learn(
            total_timesteps=args.timesteps,
            callback=[checkpoint_callback, metrics_callback],
            progress_bar=True,
            log_interval=1  # Log every update for TensorBoard
        )
    except KeyboardInterrupt:
        print("\n⚠ Training interrupted by user.")
    
    # Save final model
    final_path = os.path.join(args.log_dir, f"ippo_v3_final_{args.drones}x{args.nodes}")
    model.save(final_path)
    print(f"\n✓ Model saved: {final_path}")
    
    # Print summary
    print("\n" + "="*60)
    print("Training Summary")
    print("="*60)
    print(f"Total timesteps completed: {model.num_timesteps:,}")
    print(f"Episodes completed: {env.episode_count}")
    print(f"Checkpoints saved to: {args.log_dir}")
    print(f"\nTo view training logs:")
    print(f"  tensorboard --logdir {args.log_dir}/tb_logs")
    print("="*60)

if __name__ == "__main__":
    main()
