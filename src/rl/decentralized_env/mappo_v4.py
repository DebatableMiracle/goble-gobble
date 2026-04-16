"""
mappo_v4.py  —  Multi-Agent PPO (MAPPO) for V4 Environment
============================================================

WHY THIS BEATS ippo_v4.py
--------------------------
1. VecNormalize     — reward normalization prevents gradient blow-up from the
                      large ~1500/step reward scale that ruined IPPO.
2. n_steps = 512    — 512 × 5 drones = 2560 global steps per update cycle
                      (vs IPPO's 2048 × 5 = 10240). 4× more frequent updates.
3. Linear LR decay  — starts at 3e-4, anneals to 0, keeps training stable.
4. n_epochs = 15    — more passes over each rollout batch.
5. Higher ent_coef  — 0.02 for better exploration (IPPO used 0.01).
6. clip_range_vf    — prevents value-function over-fitting during VecNormalize.
7. StepLevelMetricsCallback — 100+ TensorBoard data points per 100k steps.

USAGE
-----
conda activate marl
python src/rl/decentralized_env/mappo_v4.py \\
    --timesteps 5000000 --drones 5 --nodes 30 \\
    --log-freq 1000 --save-freq 50000 \\
    --log-dir models/paper_mappo_v4

TENSORBOARD
-----------
tensorboard --logdir models/paper_mappo_v4/tb_logs
"""

import argparse
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import gymnasium as gym

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.vec_env import VecNormalize
import wandb
from wandb.integration.sb3 import WandbCallback

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.rl.decentralized_env.decentralized_env_v4 import NetworkAwareIoTEnv
from src.rl.decentralized_env.enhanced_metrics_callback import EnhancedMetricsCallback


# ---------------------------------------------------------------------------
# Vectorized MARL adapter (MAPPO: N agents → N parallel envs for on-policy)
# ---------------------------------------------------------------------------

class VectorizedMarlAdapter:
    """
    Wraps the multi-agent environment and exposes the SB3 DummyVecEnv interface
    without calling DummyVecEnv.__init__ (which tries to instantiate dummy envs).

    N drones are treated as N parallel single-agent environments so PPO
    collects n_steps experiences from all agents per rollout.
    """

    def __init__(self, env_kwargs):
        self.core_env = NetworkAwareIoTEnv(**env_kwargs)
        self.num_envs = self.core_env.n_drones

        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(115,), dtype=np.float32
        )
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(3,), dtype=np.float32
        )

        # DummyVecEnv attributes SB3 expects
        self.envs       = [None] * self.num_envs
        self.keys       = []
        self.buf_obs    = np.zeros((self.num_envs, 115), dtype=np.float32)
        self.buf_rews   = np.zeros((self.num_envs,),     dtype=np.float32)
        self.buf_dones  = np.full( (self.num_envs,), False, dtype=bool)
        self.buf_infos  = [{} for _ in range(self.num_envs)]
        self.metadata   = {}
        self.spec       = None
        self.render_mode = None
        self._is_vecenv_awaiting_step = False

        self.actions       = np.zeros((self.num_envs, 3), dtype=np.float32)
        self.episode_count = 0

        # Episode tracking for episode-level metric reporting
        self._ep_rewards = [0.0] * self.num_envs
        self._ep_lengths = [0]   * self.num_envs

    # --- VecEnv interface ---------------------------------------------------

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

        obs     = np.array(obs_list, dtype=np.float32)
        rew_arr = np.array(rewards,  dtype=np.float32)
        done_arr= np.array([done] * self.num_envs, dtype=bool)

        infos = [{'agent_id': i, **info} for i in range(self.num_envs)]

        if done:
            for i, inf in enumerate(infos):
                inf['episode'] = {
                    'r': self._ep_rewards[i],
                    'l': self._ep_lengths[i],
                    't': time.time(),
                }
                inf['terminal_observation'] = obs[i]

            new_obs = self.core_env.reset()
            obs     = np.array(new_obs, dtype=np.float32)
            self._ep_rewards = [0.0] * self.num_envs
            self._ep_lengths = [0]   * self.num_envs
            self.episode_count += 1

        return obs, rew_arr, done_arr, infos

    # passthrough attrs SB3 needs
    def close(self):      pass
    def get_attr(self, attr_name, indices=None):
        return [getattr(self.core_env, attr_name) for _ in range(self.num_envs)]
    def env_method(self, method_name, *args, indices=None, **kwargs):
        return [getattr(self.core_env, method_name)(*args, **kwargs)
                for _ in range(self.num_envs)]
    def seed(self, seed=None):
        return [seed] * self.num_envs


# ---------------------------------------------------------------------------
# Step-level high-frequency TensorBoard callback
# ---------------------------------------------------------------------------

class StepLevelMetricsCallback(BaseCallback):
    """Logs env metrics every `log_freq` steps → ~100+ points per 100k timesteps."""

    def __init__(self, env_adapter: VectorizedMarlAdapter, log_freq: int = 1000, verbose: int = 0):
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
        il_t = exp + ovf
        il_r  = (il_t / gen) * 100.0
        cr    = ns.get('collection_rate', 0.0)
        aoi   = ns.get('avg_aoi',  0.0)
        e_rem = ns.get('avg_energy_remaining',  1.0)
        e_con = ns.get('total_energy_consumed', 0.0)
        buf   = ns.get('avg_buffer_fill',  0.0)
        crit  = len(ns.get('critical_nodes', []))
        comm  = ns.get('comm_success_rate', 1.0)

        self.logger.record('paper/IL_total',              il_t)
        self.logger.record('paper/IL_rate_percent',       il_r)
        self.logger.record('paper/IL_buffer_overflow',    ovf)
        self.logger.record('paper/IL_ttl_expiration',     exp)
        self.logger.record('paper/collection_rate',       cr)
        self.logger.record('paper/packet_delivery_ratio', (col / gen) * 100.0)
        self.logger.record('paper/avg_aoi',               aoi)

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


# ---------------------------------------------------------------------------
# Linear learning rate schedule
# ---------------------------------------------------------------------------

def linear_schedule(initial_lr: float):
    """Linearly anneal from `initial_lr` to 0 over training."""
    def schedule(progress: float) -> float:
        # progress goes from 1.0 → 0.0
        return initial_lr * progress
    return schedule


# ---------------------------------------------------------------------------
# Arg parser
# ---------------------------------------------------------------------------

def str_to_bool(value):
    if isinstance(value, bool): return value
    if value.lower() in ('yes', 'true', 't', 'y', '1'): return True
    return False

def parse_args():
    p = argparse.ArgumentParser(description="MAPPO V4 — Multi-Agent PPO with VecNormalize")
    p.add_argument("--drones",      type=int,   default=5)
    p.add_argument("--nodes",       type=int,   default=30)
    p.add_argument("--timesteps",   type=int,   default=5_000_000)
    p.add_argument("--max-steps",   type=int,   default=500,   help="Steps per episode")
    p.add_argument("--seed",        type=int,   default=42)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--n-steps",     type=int,   default=512,   help="Rollout length per agent")
    p.add_argument("--batch-size",  type=int,   default=256,   help="Minibatch size")
    p.add_argument("--n-epochs",    type=int,   default=15)
    p.add_argument("--log-dir",     type=str,   default="models/mappo_v4")
    p.add_argument("--log-freq",    type=int,   default=1000,  help="TensorBoard step log interval")
    p.add_argument("--save-freq",   type=int,   default=50_000)
    p.add_argument("--no-lr-decay", action="store_true", help="Disable linear LR decay")
    p.add_argument("--wandb",       type=str_to_bool, default=False, help="Enable WandB logging")
    p.add_argument("--wandb-project", type=str, default="MARL-mark-I", help="WandB project name")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    os.makedirs(args.log_dir, exist_ok=True)

    total_steps_per_update = args.n_steps * args.drones  # global steps per rollout

    print("=" * 68)
    print("MAPPO V4 — Multi-Agent PPO with VecNormalize + Linear LR Decay")
    print("=" * 68)
    print(f"  Drones            : {args.drones}")
    print(f"  Nodes             : {args.nodes}")
    print(f"  Episode length    : {args.max_steps} steps")
    print(f"  Total timesteps   : {args.timesteps:,}")
    print(f"  n_steps × drones  : {args.n_steps} × {args.drones} = {total_steps_per_update:,} global steps/update")
    print(f"  Minibatch size    : {args.batch_size}")
    print(f"  Epochs/rollout    : {args.n_epochs}")
    print(f"  LR schedule       : {'linear decay' if not args.no_lr_decay else 'constant'}")
    print(f"  Log dir           : {args.log_dir}")
    print(f"  Log freq          : every {args.log_freq} steps")
    print("=" * 68)

    print("\n[MAPPO vs IPPO key fixes]")
    print("  + VecNormalize (reward norm)  — prevents gradient blow-up")
    print("  + n_steps=512  (was 2048)     — 4× more frequent policy updates")
    print("  + n_epochs=15  (was 10)       — more passes per rollout batch")
    print("  + Linear LR decay             — improves late-training stability")
    print("  + clip_range_vf=0.2           — value function regularisation")
    print("  + ent_coef=0.02 (was 0.01)    — better early exploration")
    print()

    # ----------------------------------------------------------------
    # Environment
    # ----------------------------------------------------------------
    env_kwargs = dict(
        n_drones=args.drones,
        n_nodes=args.nodes,
        max_steps=args.max_steps,
        seed=args.seed,
        collection_range=100.0,
    )

    adapter = VectorizedMarlAdapter(env_kwargs)
    env = VecNormalize(
        adapter,
        norm_obs=False,       # obs already in reasonable range (-1..1 ish)
        norm_reward=True,     # normalize rewards — KEY fix vs IPPO
        clip_reward=10.0,
        gamma=0.99,
    )

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"✓ Environment ready  |  Agents: {adapter.num_envs}  |  Device: {device}\n")

    # ----------------------------------------------------------------
    # Learning rate schedule
    # ----------------------------------------------------------------
    lr = args.learning_rate if args.no_lr_decay else linear_schedule(args.learning_rate)

    # ----------------------------------------------------------------
    # WandB Initialization (Server-Safe)
    # ----------------------------------------------------------------
    run_name = f"mappo_v4_{args.drones}x{args.nodes}_{int(time.time())}"
    if args.wandb:
        # Check if WANDB_API_KEY is in environment to avoid interactive login
        if "WANDB_API_KEY" not in os.environ:
            print("⚠ Warning: WANDB_API_KEY not found in environment. On a server, please run 'export WANDB_API_KEY=...' first.")
        
        wandb.init(
            project=args.wandb_project,
            name=run_name,
            config=vars(args),
            sync_tensorboard=True,  # Automatically sync all tensorboard records
            monitor_gym=True,
            save_code=True,
        )

    # ----------------------------------------------------------------
    # PPO (MAPPO configuration)
    # ----------------------------------------------------------------
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate       = 1e-4,     # Lower LR for smoother gradients
        n_steps             = args.n_steps,
        batch_size          = 2048,     # 96GB GPU -> Large batch for smoothness
        n_epochs            = 15,       # More reuse for better convergence
        gamma               = 0.99,
        gae_lambda          = 0.95,
        clip_range          = 0.2,
        clip_range_vf       = 0.2,      # regularise value function
        ent_coef            = 0.02,     # exploration
        vf_coef             = 0.5,
        max_grad_norm       = 0.5,
        policy_kwargs       = dict(
            net_arch       = [dict(pi=[256, 256, 128], vf=[256, 256, 128])],
            activation_fn  = nn.ReLU,
            ortho_init     = True,
        ),
        verbose             = 1,
        tensorboard_log     = os.path.join(args.log_dir, "tb_logs"),
        device              = device,
    )

    print(f"✓ MAPPO model ready")
    print(f"  Policy arch  : [256, 256, 128]  (pi + vf, orthogonal init)")
    print(f"  Minibatches  : {(args.n_steps * args.drones) // args.batch_size} per rollout")
    print()

    # ----------------------------------------------------------------
    # Callbacks
    # ----------------------------------------------------------------
    callbacks = [
        CheckpointCallback(
            save_freq=args.save_freq,
            save_path=args.log_dir,
            name_prefix=f"mappo_v4_{args.drones}x{args.nodes}",
            save_vecnormalize=True,
        ),
        EnhancedMetricsCallback(env=adapter, verbose=1),
        StepLevelMetricsCallback(
            env_adapter=adapter,
            log_freq=args.log_freq,
            verbose=0,
        )
    ]

    if args.wandb:
        callbacks.append(WandbCallback(
            verbose=2,
            gradient_save_freq=1000,
            model_save_path=os.path.join(args.log_dir, "wandb_models"),
        ))

    print(f"  Log frequency : every {args.log_freq} steps  (~{args.timesteps // args.log_freq} TensorBoard points)")
    print()
    print("=" * 68)
    print("Training…")
    print("=" * 68 + "\n")

    # ----------------------------------------------------------------
    # Training
    # ----------------------------------------------------------------
    try:
        model.learn(
            total_timesteps = args.timesteps,
            callback        = [checkpoint_cb, episode_cb, step_cb],
            log_interval    = 1,
            progress_bar    = True,
        )
    except KeyboardInterrupt:
        print("\n⚠  Interrupted — saving current model…")

    final = os.path.join(args.log_dir, f"mappo_v4_final_{args.drones}x{args.nodes}")
    model.save(final)
    env.save(os.path.join(args.log_dir, "vecnormalize.pkl"))
    print(f"\n✓ Model saved : {final}.zip")
    print(f"✓ VecNormalize: {args.log_dir}/vecnormalize.pkl")
    print(f"\n  TensorBoard : tensorboard --logdir {args.log_dir}/tb_logs")
    print(f"  Episodes    : {adapter.episode_count}")
    print("=" * 68)


if __name__ == "__main__":
    main()
