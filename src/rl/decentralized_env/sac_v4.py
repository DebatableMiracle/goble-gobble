
import argparse
import os
import sys
import time
import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback
from stable_baselines3.common.vec_env import VecNormalize
import wandb
from wandb.integration.sb3 import WandbCallback

# Ensure we can import from src
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.rl.decentralized_env.decentralized_env_v4 import NetworkAwareIoTEnv
from src.rl.decentralized_env.enhanced_metrics_callback import EnhancedMetricsCallback


class VectorizedMarlAdapter(gym.Env):
    """Same adapter for SAC - inherits from gym.Env"""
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
        # actions is shape (3,), need to make it [(3,), (3,), ..., (3,)] for each drone
        if len(actions.shape) == 1:
            actions_list = [actions for _ in range(self.num_envs)]
        else:
            actions_list = actions
            
        obs_list, rewards, done, info = self.core_env.step(actions_list)
        
        # Aggregate rewards for single-agent view
        total_reward = sum(rewards)
        
        for i in range(self.num_envs):
            self.episode_rewards[i] += rewards[i]
            self.episode_lengths[i] += 1
        
        # Create info dict
        step_info = {'agent_id': 0, **info}
        
        if done:
            # Add episode stats
            step_info['episode'] = {
                'r': sum(self.episode_rewards) / self.num_envs,  # Average across agents
                'l': self.episode_lengths[0],
                't': time.time()
            }
            step_info['is_success'] = info.get('collection_rate', 0) > 0.5
            
            # Store terminal observation
            step_info['terminal_observation'] = obs_list[0]
            
            # Reset and return new obs
            new_obs_list = self.core_env.reset()
            self.episode_rewards = [0.0] * self.num_envs
            self.episode_lengths = [0] * self.num_envs
            self.episode_count += 1
            
            return new_obs_list[0], total_reward, done, False, step_info
        
        return obs_list[0], total_reward, done, False, step_info

    def close(self):
        pass




class StepLevelMetricsCallback(BaseCallback):
    """Logs env metrics every `log_freq` steps for high-frequency TensorBoard updates."""
    def __init__(self, env_adapter, log_freq: int = 1000, verbose: int = 0):
        super().__init__(verbose)
        self.env_adapter = env_adapter
        self.log_freq    = log_freq
        self.aoi_hist = []; self.il_hist = []; self.cr_hist = []; self.energy_hist = []

    def _on_step(self) -> bool:
        if self.num_timesteps % self.log_freq != 0:
            return True
        ns  = self.env_adapter.core_env.network_stats
        gen = max(1, ns.get('total_generated', 1))
        col = max(1, ns.get('total_collected',  0))
        exp = ns.get('total_expired',  0)
        ovf = ns.get('total_overflow', 0)
        il_t = exp + ovf;  il_r = (il_t / gen) * 100.0
        cr    = ns.get('collection_rate', 0.0)
        aoi   = ns.get('avg_aoi',  0.0)
        e_rem = ns.get('avg_energy_remaining',  1.0)
        e_con = ns.get('total_energy_consumed', 0.0)
        buf   = ns.get('avg_buffer_fill',  0.0)
        crit  = len(ns.get('critical_nodes', []))
        comm  = ns.get('comm_success_rate', 1.0)
        self.logger.record('paper/IL_total',             il_t)
        self.logger.record('paper/IL_rate_percent',      il_r)
        self.logger.record('paper/IL_buffer_overflow',   ovf)
        self.logger.record('paper/IL_ttl_expiration',    exp)
        self.logger.record('paper/collection_rate',      cr)
        self.logger.record('paper/packet_delivery_ratio',(col / gen) * 100.0)
        self.logger.record('paper/avg_aoi',              aoi)
        self.logger.record('packets/generated', ns.get('total_generated', 0))
        self.logger.record('packets/collected', col)
        self.logger.record('packets/expired',   exp)
        self.logger.record('packets/overflow',  ovf)
        self.logger.record('packets/lost_total',il_t)
        self.logger.record('buffer/avg_fill_percent',      buf * 100.0)
        self.logger.record('buffer/critical_nodes_count',  crit)
        self.logger.record('buffer/overflow_rate_percent', (ovf / gen) * 100.0)
        self.logger.record('energy/total_consumed_joules',    e_con)
        self.logger.record('energy/avg_remaining_percent',    e_rem * 100.0)
        self.logger.record('energy/drones_alive',             ns.get('drones_alive', 0))
        self.logger.record('energy/energy_per_packet_joules', e_con / max(1, col))
        self.logger.record('communication/success_rate_percent', comm * 100.0)
        self.aoi_hist.append(aoi);    self.aoi_hist    = self.aoi_hist[-1000:]
        self.il_hist.append(il_r);    self.il_hist     = self.il_hist[-1000:]
        self.cr_hist.append(cr);      self.cr_hist     = self.cr_hist[-1000:]
        self.energy_hist.append(e_rem);self.energy_hist = self.energy_hist[-1000:]
        if len(self.aoi_hist) >= 10:
            self.logger.record('trends/aoi_ma100',     np.mean(self.aoi_hist[-100:]))
            self.logger.record('trends/il_rate_ma100', np.mean(self.il_hist[-100:]))
            self.logger.record('trends/cr_ma100',      np.mean(self.cr_hist[-100:]))
            self.logger.record('trends/energy_ma100',  np.mean(self.energy_hist[-100:]))
        self.logger.dump(self.num_timesteps)
        return True


def parse_args():
    parser = argparse.ArgumentParser(description="SAC for Decentralized UAV - V4")
    parser.add_argument("--drones",    type=int,   default=5)
    parser.add_argument("--nodes",     type=int,   default=30)
    parser.add_argument("--timesteps", type=int,   default=2_000_000)
    parser.add_argument("--log-dir",   type=str,   default="models/sac_v4")
    parser.add_argument("--seed",      type=int,   default=42)
    parser.add_argument("--max-steps", type=int,   default=500)
    parser.add_argument("--log-freq",  type=int,   default=1000, help="TensorBoard log every N steps")
    parser.add_argument("--save-freq", type=int,   default=50_000, help="Checkpoint every N steps")
    parser.add_argument("--wandb",      type=str_to_bool, default=False, help="Enable WandB logging")
    parser.add_argument("--wandb-project", type=str, default="MARL-mark-I", help="WandB project name")
    return parser.parse_args()

def main():
    args = parse_args()
    os.makedirs(args.log_dir, exist_ok=True)
    
    print("="*60)
    print("SAC V4 - Physics-Based Environment")
    print("="*60)
    print(f"Drones: {args.drones}")
    print(f"Nodes: {args.nodes}")
    print(f"Max Steps/Episode: {args.max_steps}")
    print(f"Total Timesteps: {args.timesteps:,}")
    print(f"Log Dir: {args.log_dir}")
    print("="*60)
    
    adapter = VectorizedMarlAdapter(
        env_kwargs={
            'n_drones': args.drones,
            'n_nodes': args.nodes,
            'max_steps': args.max_steps,
            'seed': args.seed,
            'collection_range': 100.0,
        }
    )
    
    # KEY FIX: Normalize rewards for butter-smooth publication curves
    env = VecNormalize(
        adapter, 
        norm_obs=False, 
        norm_reward=True, 
        clip_reward=10.0,
        gamma=0.99
    )
    
    print(f"\n✓ Environment initialized")
    print(f"  Agents (Batch Size): {env.num_envs}")
    print(f"  Observation Shape: {env.observation_space.shape}")
    print(f"  Action Shape: {env.action_space.shape}")
    
    # Auto-detect GPU
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"  Using device: {device}")

    # WandB Initialization
    run_name = f"sac_v4_{args.drones}x{args.nodes}_{int(time.time())}"
    if args.wandb:
        wandb.init(
            project=args.wandb_project,
            name=run_name,
            config=vars(args),
            sync_tensorboard=True,
            monitor_gym=True,
            save_code=True,
        )
    
    model = SAC(
        "MlpPolicy",
        env,
        learning_rate=1e-4,         # Lower LR for smoother curves
        buffer_size=300_000,        # Large buffer for 96GB GPU
        learning_starts=5000,
        batch_size=1024,            # Larger batch for smoothness
        tau=0.005,
        gamma=0.99,
        ent_coef='auto',
        verbose=1,
        tensorboard_log=os.path.join(args.log_dir, "tb_logs"),
        device=device,
        train_freq=1,
        gradient_steps=1,
    )
    
    checkpoint_callback = CheckpointCallback(
        save_freq=args.save_freq,
        save_path=args.log_dir,
        name_prefix=f"sac_v4_{args.drones}x{args.nodes}",
    )
    metrics_callback     = EnhancedMetricsCallback(env=env, verbose=1)
    step_metrics_callback = StepLevelMetricsCallback(env_adapter=adapter, log_freq=args.log_freq, verbose=0)
    
    callbacks = [checkpoint_callback, metrics_callback, step_metrics_callback]
    if args.wandb:
        callbacks.append(WandbCallback(verbose=2, gradient_save_freq=1000))

    print(f"  Log frequency : every {args.log_freq} steps (~{args.timesteps // args.log_freq} points total)")
    
    print("\n✓ SAC Model initialized")
    print("  Learning Rate: 3e-4")
    print("  Buffer Size: 200k")
    print("  Batch Size: 256")
    print("  Entropy: Auto-tuned")
    
    print("\n" + "="*60)
    print("Starting SAC training...")
    print("="*60 + "\n")
    
    try:
        model.learn(
            total_timesteps=args.timesteps,
            callback=callbacks,
            log_interval=10,
            progress_bar=True
        )
    except KeyboardInterrupt:
        print("\n⚠ Training interrupted by user.")
    
    final_path = os.path.join(args.log_dir, f"sac_v3_final_{args.drones}x{args.nodes}")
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
