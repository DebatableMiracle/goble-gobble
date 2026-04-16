"""
mappo_v4plus.py
Multi-Agent PPO (MAPPO) Training — V4+

Algorithm : Proximal Policy Optimization (on-policy, parameter-sharing)
Environment: V4+ with physics-based energy & Rayleigh fading

USAGE
-----
# Basic
conda activate marl
python src/rl/decentralized_env/mappo_v4plus.py

# Custom run
python src/rl/decentralized_env/mappo_v4plus.py \\
    --drones 5 --nodes 30 --timesteps 3000000 \\
    --log-freq 500 --save-freq 50000 --log-dir models/mappo_v4plus_run1

TENSORBOARD
-----------
tensorboard --logdir models/mappo_v4plus/tb_logs

METRICS LOGGED (high-frequency — every --log-freq steps)
---------------------------------------------------------
paper/*        : IL_total, IL_rate%, IL_min, collection_rate, PDR, AoI
IL/*           : overflow, TTL-expiry, total, rate, IL-min critical packets
buffer/*       : avg_fill%, critical_nodes, overflow_rate%
energy/*       : joules_consumed, remaining%, drones_alive, J/packet
communication/: success_rate%, failed_messages, failed_collections
packets/*      : generated, collected, expired, overflow, lost_total
performance/*  : episode_reward, episode_length, success_rate (CR>0.8)
trends/*       : rolling 100-ep averages of AoI, IL, CR, energy
"""

import argparse
import os
import sys
import time
import numpy as np
import torch
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.rl.decentralized_env.decentralized_env_v4plus import NetworkAwareIoTEnv


# ---------------------------------------------------------------------------
# VecEnv adapter  (MAPPO: N agents = N parallel envs)
# ---------------------------------------------------------------------------

class VectorizedMarlAdapter(DummyVecEnv):
    """
    Treats N agents as N parallel environments for on-policy PPO (MAPPO).

    NOTE: We bypass DummyVecEnv.__init__ because it tries to instantiate
    dummy gym.Env objects and call their reset/step — those don't have
    spaces defined. We manually set everything DummyVecEnv needs.
    """

    def __init__(self, env_kwargs):
        self.core_env = NetworkAwareIoTEnv(**env_kwargs)
        self.num_envs = self.core_env.n_drones

        # --- manually fill DummyVecEnv internal state (skip super().__init__) ---
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(115,), dtype=np.float32
        )
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(3,), dtype=np.float32
        )
        self.envs = [None] * self.num_envs   # DummyVecEnv attr
        self.actions = np.zeros((self.num_envs, 3), dtype=np.float32)
        self.episode_count = 0

        # VecEnv base attrs
        self.buf_obs    = np.zeros((self.num_envs, 115), dtype=np.float32)
        self.buf_rews   = np.zeros((self.num_envs,),     dtype=np.float32)
        self.buf_dones  = np.zeros((self.num_envs,),     dtype=bool)
        self.buf_infos  = [{} for _ in range(self.num_envs)]
        self.metadata   = {}
        self.spec       = None
        self.render_mode= None
        self._is_vecenv_awaiting_step = False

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

        obs     = np.array(obs_list,  dtype=np.float32)
        rew_arr = np.array(rewards,   dtype=np.float32)
        dones   = np.array([done] * self.num_envs, dtype=bool)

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

        return obs, rew_arr, dones, infos

    def close(self):
        pass


# ---------------------------------------------------------------------------
# Comprehensive metrics callback
# ---------------------------------------------------------------------------

class ComprehensiveMetricsCallback(BaseCallback):
    """
    High-frequency TensorBoard logger for V4+ environment.

    Logs step-level metrics every `log_freq` steps AND
    episode-level summaries at episode end.
    """

    def __init__(self, env_adapter: VectorizedMarlAdapter, log_freq: int = 500, verbose: int = 0):
        super().__init__(verbose)
        self.env_adapter = env_adapter
        self.log_freq = log_freq

        # Rolling history for trend metrics
        self.aoi_hist    = []
        self.il_hist     = []
        self.cr_hist     = []
        self.energy_hist = []

        self._episode_rewards = []
        self._episode_lengths = []

    def _on_step(self) -> bool:
        # ---- Step-level metrics (high frequency) ----
        if self.num_timesteps % self.log_freq == 0:
            m = self.env_adapter.core_env.get_metrics()
            for k, v in m.items():
                self.logger.record(k, float(v))
            self.logger.dump(self.num_timesteps)

        # ---- Episode-level metrics ----
        for info in self.locals.get('infos', []):
            if 'episode' not in info:
                continue

            ep_r = info['episode']['r']
            ep_l = info['episode']['l']
            self._episode_rewards.append(ep_r)
            self._episode_lengths.append(ep_l)

            gen  = max(1, info.get('total_generated',  1))
            col  = max(1, info.get('total_collected',  0))
            exp  = info.get('total_expired',   0)
            ovf  = info.get('total_overflow',  0)
            il_t = exp + ovf
            il_r = (il_t / gen) * 100.0
            cr   = info.get('collection_rate',  0.0)
            aoi  = info.get('avg_aoi',          0.0)
            e_rem = info.get('avg_energy_remaining', 1.0)
            e_con = info.get('total_energy_consumed', 0.0)
            n_alive = info.get('drones_alive',  self.env_adapter.num_envs)
            comm_sr  = info.get('comm_success_rate', 1.0)
            buf_fill = info.get('avg_buffer_fill',   0.0)
            crit_n   = len(info.get('critical_nodes', []))
            il_min   = info.get('il_min_count',    0)
            fail_col = info.get('failed_collection_attempts', 0)
            ep_j_pkt = e_con / max(1, col)

            # Paper metrics
            self.logger.record('paper/IL_total',          il_t)
            self.logger.record('paper/IL_rate_percent',   il_r)
            self.logger.record('paper/IL_buffer_overflow',ovf)
            self.logger.record('paper/IL_ttl_expiration', exp)
            self.logger.record('paper/IL_min_critical',   il_min)
            self.logger.record('paper/collection_rate',   cr)
            self.logger.record('paper/packet_delivery_ratio', (col / gen) * 100.0)
            self.logger.record('paper/avg_aoi',           aoi)

            # Packets
            self.logger.record('packets/generated',  info.get('total_generated', 0))
            self.logger.record('packets/collected',  col)
            self.logger.record('packets/expired',    exp)
            self.logger.record('packets/overflow',   ovf)
            self.logger.record('packets/lost_total', il_t)

            # Energy
            self.logger.record('energy/total_consumed_joules',    e_con)
            self.logger.record('energy/avg_remaining_percent',    e_rem * 100.0)
            self.logger.record('energy/drones_alive',             n_alive)
            self.logger.record('energy/energy_per_packet_joules', ep_j_pkt)

            # Communication
            self.logger.record('communication/success_rate_percent', comm_sr * 100.0)
            self.logger.record('communication/failed_collections',   fail_col)
            self.logger.record('communication/comm_fail_count',
                               info.get('comm_failed_count', 0))

            # Buffer
            self.logger.record('buffer/avg_fill_percent',      buf_fill * 100.0)
            self.logger.record('buffer/critical_nodes_count',  crit_n)
            self.logger.record('buffer/overflow_rate_percent', (ovf / gen) * 100.0)

            # Performance
            self.logger.record('performance/episode_reward',    ep_r)
            self.logger.record('performance/episode_length',    ep_l)
            self.logger.record('performance/success',           float(cr > 0.8 and il_r < 20.0))
            self.logger.record('performance/total_episodes',    self.env_adapter.episode_count)

            # Trends (rolling 100-ep MA)
            self.aoi_hist.append(aoi);    self.aoi_hist    = self.aoi_hist[-1000:]
            self.il_hist.append(il_r);    self.il_hist     = self.il_hist[-1000:]
            self.cr_hist.append(cr);      self.cr_hist     = self.cr_hist[-1000:]
            self.energy_hist.append(e_rem);self.energy_hist = self.energy_hist[-1000:]

            if len(self.aoi_hist) >= 10:
                self.logger.record('trends/aoi_ma100',    np.mean(self.aoi_hist[-100:]))
                self.logger.record('trends/il_rate_ma100', np.mean(self.il_hist[-100:]))
                self.logger.record('trends/cr_ma100',     np.mean(self.cr_hist[-100:]))
                self.logger.record('trends/energy_ma100', np.mean(self.energy_hist[-100:]))

            if self.verbose > 0:
                print(f"  [Ep {self.env_adapter.episode_count:4d}]"
                      f"  CR={cr:.2%}  IL={il_r:.1f}%  AoI={aoi:.1f}"
                      f"  E_rem={e_rem:.1%}  R={ep_r:.1f}")

        return True


# ---------------------------------------------------------------------------
# Arg parser
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="MAPPO V4+ Training")
    p.add_argument("--drones",      type=int,   default=5)
    p.add_argument("--nodes",       type=int,   default=30)
    p.add_argument("--timesteps",   type=int,   default=2_000_000)
    p.add_argument("--max-steps",   type=int,   default=600, help="Episode length")
    p.add_argument("--seed",        type=int,   default=42)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--n-steps",     type=int,   default=2048, help="PPO rollout length")
    p.add_argument("--batch-size",  type=int,   default=64)
    p.add_argument("--n-epochs",    type=int,   default=10)
    p.add_argument("--log-dir",     type=str,   default="models/mappo_v4plus")
    p.add_argument("--log-freq",    type=int,   default=500,    help="TensorBoard step-log interval")
    p.add_argument("--save-freq",   type=int,   default=50_000, help="Checkpoint interval")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    os.makedirs(args.log_dir, exist_ok=True)

    print("=" * 70)
    print("Multi-Agent PPO (MAPPO) — V4+")
    print("=" * 70)
    print(f"  Drones      : {args.drones}")
    print(f"  Nodes       : {args.nodes}")
    print(f"  Episode len : {args.max_steps} steps")
    print(f"  Timesteps   : {args.timesteps:,}")
    print(f"  Log freq    : every {args.log_freq} steps")
    print(f"  Log dir     : {args.log_dir}")
    print("=" * 70)

    env_kwargs = dict(
        n_drones=args.drones,
        n_nodes=args.nodes,
        max_steps=args.max_steps,
        seed=args.seed,
        enable_realistic_energy=True,
        enable_communication_failures=True,
    )

    env = VectorizedMarlAdapter(env_kwargs)
    env = VecNormalize(env, norm_obs=False, norm_reward=True, clip_reward=10.0, gamma=0.99)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n✓ Environment ready  | Agents: {env.num_envs} | Device: {device}")

    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=args.learning_rate,
        n_steps=args.n_steps,
        batch_size=args.batch_size * env.num_envs,
        n_epochs=args.n_epochs,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        clip_range_vf=None,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs=dict(
            net_arch=[dict(pi=[256, 256, 128], vf=[256, 256, 128])],
            activation_fn=torch.nn.ReLU,
            ortho_init=True,
        ),
        verbose=1,
        tensorboard_log=os.path.join(args.log_dir, "tb_logs"),
        device=device,
    )

    # Get the underlying adapter for the callback
    inner_adapter = env.venv  # VecNormalize wraps VectorizedMarlAdapter

    checkpoint_cb = CheckpointCallback(
        save_freq=args.save_freq,
        save_path=args.log_dir,
        name_prefix=f"mappo_v4plus_{args.drones}x{args.nodes}",
    )
    metrics_cb = ComprehensiveMetricsCallback(
        env_adapter=inner_adapter,
        log_freq=args.log_freq,
        verbose=1,
    )

    print(f"\n✓ MAPPO ready  |  Arch: [256,256,128]  |  Ortho-init ✓  |  GAE λ=0.95")
    print("\n" + "=" * 70)
    print("Training…")
    print("=" * 70 + "\n")

    try:
        model.learn(
            total_timesteps=args.timesteps,
            callback=[checkpoint_cb, metrics_cb],
            log_interval=1,
            progress_bar=True,
        )
    except KeyboardInterrupt:
        print("\n⚠ Interrupted.")

    final = os.path.join(args.log_dir, f"mappo_v4plus_final_{args.drones}x{args.nodes}")
    model.save(final)
    print(f"\n✓ Saved: {final}")
    print(f"  TensorBoard: tensorboard --logdir {args.log_dir}/tb_logs")


if __name__ == "__main__":
    main()
