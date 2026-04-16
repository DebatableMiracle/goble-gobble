"""
Multi-Agent PPO (MAPPO) Training for V4.5

Algorithm: Proximal Policy Optimization with Multi-Agent adaptations
Environment: V4.5 with realistic energy model (200 kJ, 1200 steps)

USAGE:
------
# Basic training
python src/rl/decentralized_env/mappo_v4_5.py

# Fast logging (every 1000 steps)
python src/rl/decentralized_env/mappo_v4_5.py --log-freq 1000

# Custom rollout length
python src/rl/decentralized_env/mappo_v4_5.py --n-steps 4096

TENSORBOARD:
-----------
tensorboard --logdir models/mappo_v4_5/tb_logs

FEATURES:
- Separate actor-critic networks
- Orthogonal initialization
- GAE advantage estimation
- On-policy learning (more stable)
"""

import argparse
import os
import sys
import time
import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

# Ensure we can import from src
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.rl.decentralized_env.decentralized_env_v4_5 import NetworkAwareIoTEnv
from src.rl.decentralized_env.enhanced_metrics_callback import EnhancedMetricsCallback


class VectorizedMarlAdapter(DummyVecEnv):
    """
    Multi-Agent PPO adapter — treats N agents as N parallel environments.

    NOTE: bypasses DummyVecEnv.__init__ (it calls gym.Env() which has no spaces).
    Manually sets every attribute SB3 expects so VecNormalize works correctly.
    Also tracks episode rewards/lengths so SB3 can log rollout/ep_rew_mean.
    """
    def __init__(self, env_kwargs):
        self.core_env = NetworkAwareIoTEnv(**env_kwargs)
        self.num_envs = self.core_env.n_drones

        # Spaces
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(115,), dtype=np.float32
        )
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(3,), dtype=np.float32
        )

        # DummyVecEnv attrs SB3 needs (no super().__init__)
        self.envs      = [None] * self.num_envs
        self.keys      = []
        self.buf_obs   = np.zeros((self.num_envs, 115), dtype=np.float32)
        self.buf_rews  = np.zeros((self.num_envs,),     dtype=np.float32)
        self.buf_dones = np.full( (self.num_envs,), False, dtype=bool)
        self.buf_infos = [{} for _ in range(self.num_envs)]
        self.metadata  = {}
        self.spec      = None
        self.render_mode = None
        self._is_vecenv_awaiting_step = False

        self.actions = np.zeros((self.num_envs, 3), dtype=np.float32)
        self.episode_count = 0

        # Episode tracking — REQUIRED for rollout/ep_rew_mean in TensorBoard
        self._ep_rewards = [0.0] * self.num_envs
        self._ep_lengths = [0]   * self.num_envs

    def reset(self):
        obs_list = self.core_env.reset()
        self._ep_rewards = [0.0] * self.num_envs
        self._ep_lengths = [0]   * self.num_envs
        return np.array(obs_list, dtype=np.float32)

    def step_async(self, actions):
        self.actions = actions

    def step_wait(self):
        obs_list, rewards, done, info = self.core_env.step(self.actions)

        for i in range(self.num_envs):
            self._ep_rewards[i] += rewards[i]
            self._ep_lengths[i] += 1

        obs      = np.array(obs_list, dtype=np.float32)
        rew_arr  = np.array(rewards,  dtype=np.float32)
        done_arr = np.array([done] * self.num_envs, dtype=bool)

        infos = [{'agent_id': i, **info} for i in range(self.num_envs)]

        if done:
            for i, inf in enumerate(infos):
                # KEY FIX: 'episode' key is what SB3 uses to log ep_rew_mean
                inf['episode'] = {
                    'r': self._ep_rewards[i],
                    'l': self._ep_lengths[i],
                    't': time.time(),
                }
                inf['terminal_observation'] = obs[i]

            new_obs = self.core_env.reset()
            obs = np.array(new_obs, dtype=np.float32)
            self._ep_rewards = [0.0] * self.num_envs
            self._ep_lengths = [0]   * self.num_envs
            self.episode_count += 1

        return obs, rew_arr, done_arr, infos

    def close(self): pass
    def get_attr(self, attr_name, indices=None):
        return [getattr(self.core_env, attr_name) for _ in range(self.num_envs)]


class StepLevelMetricsCallback(BaseCallback):
    """High-frequency step-level TensorBoard logging."""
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
        il_t = exp + ovf; il_r = (il_t / gen) * 100.0
        cr   = ns.get('collection_rate', 0.0)
        aoi  = ns.get('avg_aoi', 0.0)
        e_rem= ns.get('avg_energy_remaining', 1.0)
        e_con= ns.get('total_energy_consumed', 0.0)
        buf  = ns.get('avg_buffer_fill', 0.0)
        crit = len(ns.get('critical_nodes', []))
        comm = ns.get('comm_success_rate', 1.0)
        self.logger.record('paper/IL_total',             il_t)
        self.logger.record('paper/IL_rate_percent',      il_r)
        self.logger.record('paper/IL_buffer_overflow',   ovf)
        self.logger.record('paper/IL_ttl_expiration',    exp)
        self.logger.record('paper/collection_rate',      cr)
        self.logger.record('paper/packet_delivery_ratio',(col/gen)*100.0)
        self.logger.record('paper/avg_aoi',              aoi)
        self.logger.record('packets/generated', ns.get('total_generated', 0))
        self.logger.record('packets/collected', col)
        self.logger.record('packets/expired',   exp)
        self.logger.record('packets/overflow',  ovf)
        self.logger.record('packets/lost_total',il_t)
        self.logger.record('buffer/avg_fill_percent',      buf * 100.0)
        self.logger.record('buffer/critical_nodes_count',  crit)
        self.logger.record('buffer/overflow_rate_percent', (ovf/gen)*100.0)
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
    parser = argparse.ArgumentParser(
        description="Multi-Agent PPO (MAPPO) for V4.5",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--drones",       type=int,   default=5)
    parser.add_argument("--nodes",        type=int,   default=30)
    parser.add_argument("--timesteps",    type=int,   default=2_000_000)
    parser.add_argument("--max-steps",    type=int,   default=600)
    parser.add_argument("--seed",         type=int,   default=42)
    parser.add_argument("--learning-rate",type=float, default=3e-4)
    parser.add_argument("--n-steps",      type=int,   default=2048)
    parser.add_argument("--batch-size",   type=int,   default=64)
    parser.add_argument("--n-epochs",     type=int,   default=10)
    parser.add_argument("--log-dir",      type=str,   default="models/mappo_v4_5")
    parser.add_argument("--log-freq",     type=int,   default=1000, help="TensorBoard step log interval")
    parser.add_argument("--save-freq",    type=int,   default=50_000)
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.log_dir, exist_ok=True)
    
    print("="*70)
    print("Multi-Agent PPO (MAPPO) - V4.5")
    print("="*70)
    print(f"Drones: {args.drones}")
    print(f"Nodes: {args.nodes}")
    print(f"Episode Length: {args.max_steps} steps (20 minutes)")
    print(f"Total Timesteps: {args.timesteps:,}")
    print(f"Rollout Length: {args.n_steps}")
    print(f"Log Directory: {args.log_dir}")
    print("="*70)
    
    # ----------------------------------------------------------------
    # Environment
    # ----------------------------------------------------------------
    env_kwargs = dict(
        n_drones=args.drones,
        n_nodes=args.nodes,
        max_steps=args.max_steps,
        seed=args.seed,
    )

    adapter = VectorizedMarlAdapter(env_kwargs)
    # KEY FIX: Normalize rewards for butter-smooth publication curves
    env = VecNormalize(
        adapter, 
        norm_obs=False, 
        norm_reward=True, 
        clip_reward=10.0,
        gamma=0.99
    )

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"✓ Environment ready (V4.5) | Agents: {adapter.num_envs} | Device: {device}\n")

    # ----------------------------------------------------------------
    # PPO (MAPPO configuration)
    # ----------------------------------------------------------------
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate  = args.learning_rate,
        n_steps        = args.n_steps,
        batch_size     = args.batch_size,
        n_epochs       = args.n_epochs,
        gamma          = 0.99,
        gae_lambda     = 0.95,
        clip_range     = 0.2,
        clip_range_vf  = 0.2,      # KEY FIX: Enabled VF clipping for stability
        ent_coef       = 0.02,     # Higher exploration
        vf_coef        = 0.5,
        max_grad_norm  = 0.5,
        policy_kwargs  = dict(
            net_arch     = [dict(pi=[256, 256, 128], vf=[256, 256, 128])],
            activation_fn= torch.nn.ReLU,
            ortho_init   = True,
        ),
        verbose        = 1,
        tensorboard_log= os.path.join(args.log_dir, "tb_logs"),
        device         = device,
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=args.save_freq,
        save_path=args.log_dir,
        name_prefix=f"mappo_v4_5_{args.drones}x{args.nodes}",
    )
    metrics_callback = EnhancedMetricsCallback(env=adapter, verbose=1)
    step_cb = StepLevelMetricsCallback(
        env_adapter=adapter,
        log_freq=args.log_freq,
        verbose=0,
    )

    print(f"\n✓ MAPPO initialised")
    print(f"  Architecture : Separate π/V [256, 256, 128]  ortho-init")
    print(f"  n_steps×agents: {args.n_steps}×{adapter.num_envs} = {args.n_steps * adapter.num_envs:,} global steps/update")
    print(f"  Log freq     : every {args.log_freq} steps (~{args.timesteps // args.log_freq} TB points)")
    print(f"  Reward graphs: FIXED (episode dict added to infos)")
    
    print("\n" + "="*70)
    print("Starting MAPPO Training...")
    print("="*70 + "\n")
    
    try:
        model.learn(
            total_timesteps=args.timesteps,
            callback=[checkpoint_callback, metrics_callback, step_cb],
            log_interval=1,
            progress_bar=True,
        )
    except KeyboardInterrupt:
        print("\n⚠ Training interrupted by user.")
    
    final_path = os.path.join(args.log_dir, f"mappo_v4_5_final_{args.drones}x{args.nodes}")
    model.save(final_path)
    print(f"\n✓ Model saved: {final_path}")
    
    print("\n" + "="*70)
    print("Training Summary")
    print("="*70)
    print(f"Total timesteps: {model.num_timesteps:,}")
    print(f"Episodes: {env.episode_count}")
    print(f"\nView logs: tensorboard --logdir {args.log_dir}/tb_logs")
    print("="*70)


if __name__ == "__main__":
    main()
