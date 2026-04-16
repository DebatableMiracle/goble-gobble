
import argparse
import os
import sys
import time
import gymnasium as gym
import numpy as np
import torch.nn as nn
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback
from stable_baselines3.common.monitor import Monitor
import wandb
from wandb.integration.sb3 import WandbCallback

# Ensure we can import from src
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Import the FIXED v3 environment
from src.rl.decentralized_env.decentralized_env_v4 import NetworkAwareIoTEnv
from src.rl.decentralized_env.enhanced_metrics_callback import EnhancedMetricsCallback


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




class StepLevelMetricsCallback(BaseCallback):
    """
    Logs environment metrics every `log_freq` timesteps so TensorBoard
    shows ~100 data points per 100k steps instead of ~9 (one per rollout).
    """
    def __init__(self, env_adapter, log_freq: int = 1000, verbose: int = 0):
        super().__init__(verbose)
        self.env_adapter = env_adapter
        self.log_freq = log_freq
        self.aoi_hist = []
        self.il_hist  = []
        self.cr_hist  = []
        self.energy_hist = []

    def _on_step(self) -> bool:
        if self.num_timesteps % self.log_freq != 0:
            return True

        ns  = self.env_adapter.core_env.network_stats
        gen = max(1, ns.get('total_generated', 1))
        col = max(1, ns.get('total_collected',  0))
        exp = ns.get('total_expired',  0)
        ovf = ns.get('total_overflow', 0)
        il_t = exp + ovf
        il_r = (il_t / gen) * 100.0
        cr   = ns.get('collection_rate', 0.0)
        aoi  = ns.get('avg_aoi',         0.0)
        e_rem = ns.get('avg_energy_remaining',  1.0)
        e_con = ns.get('total_energy_consumed', 0.0)
        buf   = ns.get('avg_buffer_fill',  0.0)
        crit  = len(ns.get('critical_nodes', []))
        comm  = ns.get('comm_success_rate', 1.0)

        # Paper metrics
        self.logger.record('paper/IL_total',           il_t)
        self.logger.record('paper/IL_rate_percent',    il_r)
        self.logger.record('paper/IL_buffer_overflow', ovf)
        self.logger.record('paper/IL_ttl_expiration',  exp)
        self.logger.record('paper/collection_rate',    cr)
        self.logger.record('paper/packet_delivery_ratio', (col / gen) * 100.0)
        self.logger.record('paper/avg_aoi',            aoi)

        # Packets
        self.logger.record('packets/generated', ns.get('total_generated', 0))
        self.logger.record('packets/collected', col)
        self.logger.record('packets/expired',   exp)
        self.logger.record('packets/overflow',  ovf)
        self.logger.record('packets/lost_total',il_t)

        # Buffer
        self.logger.record('buffer/avg_fill_percent',     buf * 100.0)
        self.logger.record('buffer/critical_nodes_count', crit)
        self.logger.record('buffer/overflow_rate_percent',(ovf / gen) * 100.0)

        # Energy
        self.logger.record('energy/total_consumed_joules',    e_con)
        self.logger.record('energy/avg_remaining_percent',    e_rem * 100.0)
        self.logger.record('energy/drones_alive',             ns.get('drones_alive', 0))
        self.logger.record('energy/energy_per_packet_joules', e_con / max(1, col))

        # Communication
        self.logger.record('communication/success_rate_percent', comm * 100.0)

        # Trends (rolling 100-ep MA)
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
    parser = argparse.ArgumentParser(description="Independent PPO (Parameter Sharing) for Decentralized UAV - V3 Fixed")
    parser.add_argument("--drones",     type=int,   default=5,           help="Number of drones")
    parser.add_argument("--nodes",      type=int,   default=30,          help="Number of IoT nodes")
    parser.add_argument("--timesteps",  type=int,   default=2_000_000,   help="Total training steps")
    parser.add_argument("--log-dir",    type=str,   default="models/ippo_v3", help="Log directory")
    parser.add_argument("--seed",       type=int,   default=42)
    parser.add_argument("--max-steps",  type=int,   default=500,         help="Max steps per episode")
    parser.add_argument("--log-freq",   type=int,   default=1000,        help="Log to TensorBoard every N steps (default 1000 → ~100 points per 100k steps)")
    parser.add_argument("--save-freq",  type=int,   default=50_000,      help="Save checkpoint every N steps")
    parser.add_argument("--wandb",      type=str_to_bool, default=False, help="Enable WandB logging")
    parser.add_argument("--wandb-project", type=str, default="MARL-mark-I", help="WandB project name")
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
    
    device = 'cuda'
    print(f"\n✓ Environment initialized (V4)")
    print(f"  Agents (Parallel Envs): {env.num_envs}")
    print(f"  Device: {device}")

    # WandB Initialization
    run_name = f"ippo_v4_{args.drones}x{args.nodes}_{int(time.time())}"
    if args.wandb:
        wandb.init(
            project=args.wandb_project,
            name=run_name,
            config=vars(args),
            sync_tensorboard=True,
            monitor_gym=True,
            save_code=True,
        )
    
    # 2. Train PPO with better hyperparameters
    from stable_baselines3 import PPO
    model = PPO(
        "MlpPolicy",
        env,
        policy_kwargs=dict(
            net_arch=[dict(pi=[256, 256, 128], vf=[256, 256, 128])],
            activation_fn=nn.ReLU,
            ortho_init=True
        ),
        learning_rate=1e-4,            # Lower LR for smoother gradients
        n_steps=2048,
        batch_size=2048,               # 96GB GPU -> Large batch for smoothness
        n_epochs=15,                   # More reuse for better convergence
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        clip_range_vf=0.2,             # Regularize value function
        ent_coef=0.02,                 # Maintain exploration
        vf_coef=0.5,
        max_grad_norm=0.5,
        verbose=1,
        tensorboard_log=os.path.join(args.log_dir, "tb_logs"),
        device=device
    )
    
    # 3. Callbacks
    checkpoint_callback = CheckpointCallback(
        save_freq=args.save_freq,
        save_path=args.log_dir,
        name_prefix=f"ippo_v3_{args.drones}x{args.nodes}",
        save_vecnormalize=True
    )
    
    # Episode-level summary (from EnhancedMetricsCallback)
    metrics_callback = EnhancedMetricsCallback(env=env, verbose=1)

    # Step-level high-frequency logging (NEW)
    step_metrics_callback = StepLevelMetricsCallback(
        env_adapter=adapter,
        log_freq=args.log_freq,
        verbose=0,
    )

    callbacks = [checkpoint_callback, metrics_callback, step_metrics_callback]
    if args.wandb:
        callbacks.append(WandbCallback(verbose=2, gradient_save_freq=1000))

    print(f"  Log frequency : every {args.log_freq} steps (~{args.timesteps // args.log_freq} points total)")
    
    print("\n✓ Model initialized")
    print("  Policy: MlpPolicy [256, 256, 128]")
    print("  Learning Rate: 1e-4")
    print("  Batch Size: 2048")
    
    print("\n" + "="*60)
    print("Starting training...")
    print("="*60 + "\n")
    
    try:
        model.learn(
            total_timesteps=args.timesteps,
            callback=callbacks,
            progress_bar=True,
            log_interval=1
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
