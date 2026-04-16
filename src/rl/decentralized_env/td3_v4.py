
import argparse
import os
import sys
import time
import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import TD3
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import wandb
from wandb.integration.sb3 import WandbCallback

# Ensure we can import from src
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.rl.decentralized_env.decentralized_env_v4 import NetworkAwareIoTEnv
from src.rl.decentralized_env.enhanced_metrics_callback import EnhancedMetricsCallback


class VectorizedMarlAdapter(gym.Env):
    """Adapter for TD3 - inherits from gym.Env"""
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


def str_to_bool(value):
    if isinstance(value, bool):
        return value
    if value.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    return False

def parse_args():
    parser = argparse.ArgumentParser(description="TD3 for Decentralized UAV - V4")
    parser.add_argument("--drones",    type=int,   default=5)
    parser.add_argument("--nodes",     type=int,   default=30)
    parser.add_argument("--timesteps", type=int,   default=2_000_000)
    parser.add_argument("--log-dir",   type=str,   default="models/td3_v4")
    parser.add_argument("--seed",      type=int,   default=42)
    parser.add_argument("--max-steps", type=int,   default=1200)
    parser.add_argument("--log-freq",  type=int,   default=1000, help="TensorBoard log every N steps")
    parser.add_argument("--save-freq", type=int,   default=50_000, help="Checkpoint every N steps")
    parser.add_argument("--wandb",      type=str_to_bool, default=False, help="Enable WandB logging")
    parser.add_argument("--wandb-project", type=str, default="MARL-mark-I", help="WandB project name")
    return parser.parse_args()

def main():
    args = parse_args()
    os.makedirs(args.log_dir, exist_ok=True)
    
    print("="*60)
    print("TD3 V4 - Physics-Based Environment (Stable)")
    print("="*60)
    print(f"Drones       : {args.drones}")
    print(f"Nodes        : {args.nodes}")
    print(f"Episode len  : {args.max_steps}")
    print(f"Timesteps    : {args.timesteps:,}")
    print(f"Log Dir      : {args.log_dir}")
    print("Crash fixes  : VecNormalize + LR 3e-4 + 20k warmup + 200k buffer")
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
    
    # --- Reward normalisation (KEY crash fix — raw rewards ~1000+) ---
    env_wrapped = DummyVecEnv([lambda: env])
    env_wrapped = VecNormalize(
        env_wrapped,
        norm_obs=False,
        norm_reward=True,   # clips Q-value scale, prevents collapse
        clip_reward=10.0,
        gamma=0.99,
    )

    # Action noise for exploration
    n_actions = env.action_space.shape[0]
    action_noise = NormalActionNoise(
        mean=np.zeros(n_actions),
        sigma=0.05 * np.ones(n_actions)   # 0.05 (was 0.1) — less noisy with normalised rewards
    )

    # Auto-detect GPU
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"  Using device: {device}")

    # WandB Initialization
    run_name = f"td3_v4_{args.drones}x{args.nodes}_{int(time.time())}"
    if args.wandb:
        wandb.init(
            project=args.wandb_project,
            name=run_name,
            config=vars(args),
            sync_tensorboard=True,
            monitor_gym=True,
            save_code=True,
        )

    model = TD3(
        "MlpPolicy",
        env_wrapped,
        action_noise           = action_noise,
        learning_rate          = 1e-4,       # Lower LR for smoother curves
        buffer_size            = 500_000,    # Large buffer for 96GB GPU
        learning_starts        = 5_000,
        batch_size             = 1024,       # Larger batch for smoothness
        tau                    = 0.005,
        gamma                  = 0.99,
        policy_delay           = 2,
        target_policy_noise    = 0.3,
        target_noise_clip      = 0.6,
        policy_kwargs          = dict(
            net_arch=[256, 256, 128],
            optimizer_kwargs=dict(weight_decay=1e-5),
        ),
        verbose                = 1,
        tensorboard_log        = os.path.join(args.log_dir, "tb_logs"),
        device                 = device,
    )
    
    checkpoint_callback = CheckpointCallback(
        save_freq=args.save_freq,
        save_path=args.log_dir,
        name_prefix=f"td3_v4_{args.drones}x{args.nodes}",
    )
    metrics_callback      = EnhancedMetricsCallback(env=env, verbose=1)
    step_metrics_callback = StepLevelMetricsCallback(env_adapter=env, log_freq=args.log_freq, verbose=0)
    
    callbacks = [checkpoint_callback, metrics_callback, step_metrics_callback]
    if args.wandb:
        callbacks.append(WandbCallback(verbose=2, gradient_save_freq=1000))

    print(f"  Log frequency : every {args.log_freq} steps (~{args.timesteps // args.log_freq} points total)")

    print("\n✓ TD3 Model initialised")
    print("  LR            : 3e-4  (was 1e-3)")
    print("  Buffer        : 200k  (was 100k)")
    print("  Warmup        : 20k steps (was 5k)")
    print("  Target noise  : 0.3   (was 0.2)")
    print("  VecNormalize  : ON    (was OFF)")
    
    print("\n" + "="*60)
    print("Starting TD3 training...")
    print("="*60 + "\n")
    
    try:
        model.learn(
            total_timesteps=args.timesteps,
            callback=callbacks,
            log_interval=10,
            progress_bar=True,
        )
    except KeyboardInterrupt:
        print("\n⚠ Training interrupted by user.")

    final_path = os.path.join(args.log_dir, f"td3_v4_final_{args.drones}x{args.nodes}")
    model.save(final_path)
    env_wrapped.save(os.path.join(args.log_dir, "vecnormalize.pkl"))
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
