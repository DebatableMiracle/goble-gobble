"""
td3_v4plus.py
Multi-Agent TD3 + DDPG Training — V4+

Combined script: run TD3 (better) or DDPG (baseline) in one file.

Algorithm : TD3 (Twin Delayed DDPG) or DDPG (off-policy, deterministic)
Environment: V4+ with physics-based energy & Rayleigh fading

USAGE
-----
conda activate marl

# TD3 (recommended)
python src/rl/decentralized_env/td3_v4plus.py --algo td3 \\
    --drones 5 --nodes 30 --timesteps 3000000 \\
    --log-freq 500 --save-freq 50000 --log-dir models/td3_v4plus_run1

# DDPG (baseline comparison)
python src/rl/decentralized_env/td3_v4plus.py --algo ddpg \\
    --log-dir models/ddpg_v4plus_run1

TENSORBOARD
-----------
tensorboard --logdir models/td3_v4plus/tb_logs

METRICS LOGGED
--------------
Same comprehensive set — paper metrics, IL, AoI, buffer, energy,
communication, trends — at high-frequency step AND episode granularity.
"""

import argparse
import os
import sys
import time
import numpy as np
import torch
import gymnasium as gym
from stable_baselines3 import TD3, DDPG
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.rl.decentralized_env.decentralized_env_v4plus import NetworkAwareIoTEnv


# ---------------------------------------------------------------------------
# VecEnv adapter  (TD3 / DDPG: single-agent wrapper)
# ---------------------------------------------------------------------------

class VectorizedMarlAdapter(gym.Env):
    """Single-agent gym.Env wrapper for off-policy algorithms."""

    metadata = {"render_modes": []}

    def __init__(self, env_kwargs):
        super().__init__()
        self.core_env  = NetworkAwareIoTEnv(**env_kwargs)
        self.num_envs  = self.core_env.n_drones

        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(115,), dtype=np.float32
        )
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(3,), dtype=np.float32
        )

        self.episode_rewards = [0.0] * self.num_envs
        self.episode_lengths = [0]   * self.num_envs
        self.episode_count   = 0

    def reset(self, seed=None, options=None):
        if seed is not None:
            np.random.seed(seed)
        obs_list = self.core_env.reset()
        self.episode_rewards = [0.0] * self.num_envs
        self.episode_lengths = [0]   * self.num_envs
        return obs_list[0], {}

    def step(self, actions):
        if actions.ndim == 1:
            actions_list = [actions] * self.num_envs
        else:
            actions_list = list(actions)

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
            step_info['is_success']          = info.get('collection_rate', 0) > 0.5
            step_info['terminal_observation'] = obs_list[0]

            new_obs = self.core_env.reset()
            self.episode_rewards = [0.0] * self.num_envs
            self.episode_lengths = [0]   * self.num_envs
            self.episode_count   += 1
            return new_obs[0], total_reward, True, False, step_info

        return obs_list[0], total_reward, False, False, step_info

    def close(self):
        pass


# ---------------------------------------------------------------------------
# Comprehensive metrics callback
# ---------------------------------------------------------------------------

class ComprehensiveMetricsCallback(BaseCallback):
    """High-frequency TensorBoard logger for V4+ TD3/DDPG."""

    def __init__(self, env_adapter: VectorizedMarlAdapter, log_freq: int = 500, verbose: int = 0):
        super().__init__(verbose)
        self.env_adapter = env_adapter
        self.log_freq    = log_freq

        self.aoi_hist    = []
        self.il_hist     = []
        self.cr_hist     = []
        self.energy_hist = []

    def _on_step(self) -> bool:
        # High-frequency step-level metrics
        if self.num_timesteps % self.log_freq == 0:
            m = self.env_adapter.core_env.get_metrics()
            for k, v in m.items():
                self.logger.record(k, float(v))
            self.logger.dump(self.num_timesteps)

        # Episode-level metrics
        for info in self.locals.get('infos', []):
            if 'episode' not in info:
                continue

            ep_r  = info['episode']['r']
            ep_l  = info['episode']['l']
            gen   = max(1, info.get('total_generated',  1))
            col   = max(1, info.get('total_collected',  0))
            exp   = info.get('total_expired',   0)
            ovf   = info.get('total_overflow',  0)
            il_t  = exp + ovf
            il_r  = (il_t / gen) * 100.0
            cr    = info.get('collection_rate',  0.0)
            aoi   = info.get('avg_aoi',          0.0)
            e_rem = info.get('avg_energy_remaining',   1.0)
            e_con = info.get('total_energy_consumed',  0.0)
            n_alive  = info.get('drones_alive',   self.env_adapter.num_envs)
            comm_sr  = info.get('comm_success_rate',   1.0)
            buf_fill = info.get('avg_buffer_fill', 0.0)
            crit_n   = len(info.get('critical_nodes', []))
            il_min   = info.get('il_min_count',   0)
            fail_col = info.get('failed_collection_attempts', 0)

            # Paper metrics
            self.logger.record('paper/IL_total',           il_t)
            self.logger.record('paper/IL_rate_percent',    il_r)
            self.logger.record('paper/IL_buffer_overflow', ovf)
            self.logger.record('paper/IL_ttl_expiration',  exp)
            self.logger.record('paper/IL_min_critical',    il_min)
            self.logger.record('paper/collection_rate',    cr)
            self.logger.record('paper/packet_delivery_ratio', (col / gen) * 100.0)
            self.logger.record('paper/avg_aoi',            aoi)

            # Packets
            self.logger.record('packets/generated', info.get('total_generated', 0))
            self.logger.record('packets/collected', col)
            self.logger.record('packets/expired',   exp)
            self.logger.record('packets/overflow',  ovf)
            self.logger.record('packets/lost_total',il_t)

            # Energy
            self.logger.record('energy/total_consumed_joules',    e_con)
            self.logger.record('energy/avg_remaining_percent',    e_rem * 100.0)
            self.logger.record('energy/drones_alive',             n_alive)
            self.logger.record('energy/energy_per_packet_joules', e_con / max(1, col))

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
            self.logger.record('performance/episode_reward',  ep_r)
            self.logger.record('performance/episode_length',  ep_l)
            self.logger.record('performance/success',         float(cr > 0.8 and il_r < 20.0))
            self.logger.record('performance/total_episodes',  self.env_adapter.episode_count)

            # Trends
            self.aoi_hist.append(aoi);    self.aoi_hist    = self.aoi_hist[-1000:]
            self.il_hist.append(il_r);    self.il_hist     = self.il_hist[-1000:]
            self.cr_hist.append(cr);      self.cr_hist     = self.cr_hist[-1000:]
            self.energy_hist.append(e_rem);self.energy_hist = self.energy_hist[-1000:]

            if len(self.aoi_hist) >= 10:
                self.logger.record('trends/aoi_ma100',     np.mean(self.aoi_hist[-100:]))
                self.logger.record('trends/il_rate_ma100', np.mean(self.il_hist[-100:]))
                self.logger.record('trends/cr_ma100',      np.mean(self.cr_hist[-100:]))
                self.logger.record('trends/energy_ma100',  np.mean(self.energy_hist[-100:]))

            if self.verbose > 0:
                print(f"  [Ep {self.env_adapter.episode_count:4d}]"
                      f"  CR={cr:.2%}  IL={il_r:.1f}%  AoI={aoi:.1f}"
                      f"  E_rem={e_rem:.1%}  R={ep_r:.1f}")

        return True


# ---------------------------------------------------------------------------
# Arg parser
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="TD3 / DDPG V4+ Training")
    p.add_argument("--algo",        type=str,   default="td3",  choices=["td3", "ddpg"],
                   help="td3 (default, better) or ddpg (baseline)")
    p.add_argument("--drones",      type=int,   default=5)
    p.add_argument("--nodes",       type=int,   default=30)
    p.add_argument("--timesteps",   type=int,   default=2_000_000)
    p.add_argument("--max-steps",   type=int,   default=600)
    p.add_argument("--seed",        type=int,   default=42)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--buffer-size", type=int,   default=100_000)
    p.add_argument("--batch-size",  type=int,   default=256)
    p.add_argument("--exploration-noise", type=float, default=0.1)
    p.add_argument("--log-dir",     type=str,   default=None,
                   help="Defaults to models/<algo>_v4plus")
    p.add_argument("--log-freq",    type=int,   default=500)
    p.add_argument("--save-freq",   type=int,   default=50_000)
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    if args.log_dir is None:
        args.log_dir = f"models/{args.algo}_v4plus"
    os.makedirs(args.log_dir, exist_ok=True)

    algo_label = "TD3 (Twin Delayed DDPG)" if args.algo == "td3" else "DDPG (Baseline)"
    print("=" * 70)
    print(f"Multi-Agent {algo_label} — V4+")
    print("=" * 70)
    print(f"  Algorithm   : {args.algo.upper()}")
    print(f"  Drones      : {args.drones}")
    print(f"  Nodes       : {args.nodes}")
    print(f"  Episode len : {args.max_steps} steps")
    print(f"  Timesteps   : {args.timesteps:,}")
    print(f"  Buffer size : {args.buffer_size:,}")
    print(f"  Log freq    : every {args.log_freq} steps")
    print(f"  Log dir     : {args.log_dir}")
    print("=" * 70)

    raw_env = VectorizedMarlAdapter(env_kwargs=dict(
        n_drones=args.drones,
        n_nodes=args.nodes,
        max_steps=args.max_steps,
        seed=args.seed,
        enable_realistic_energy=True,
        enable_communication_failures=True,
    ))

    env = DummyVecEnv([lambda: raw_env])
    env = VecNormalize(env, norm_obs=False, norm_reward=True, clip_reward=10.0, gamma=0.99)

    n_actions = raw_env.action_space.shape[0]
    action_noise = NormalActionNoise(
        mean=np.zeros(n_actions),
        sigma=args.exploration_noise * np.ones(n_actions)
    )

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n✓ Environment ready  | Agents: {raw_env.num_envs} | Device: {device}")

    policy_kwargs = dict(
        net_arch=[256, 256, 128],
        activation_fn=torch.nn.ReLU,
    )

    common_kwargs = dict(
        policy="MlpPolicy",
        env=env,
        action_noise=action_noise,
        learning_rate=args.learning_rate,
        buffer_size=args.buffer_size,
        learning_starts=10_000,
        batch_size=args.batch_size,
        tau=0.005,
        gamma=0.99,
        policy_kwargs=policy_kwargs,
        verbose=1,
        tensorboard_log=os.path.join(args.log_dir, "tb_logs"),
        device=device,
    )

    if args.algo == "td3":
        model = TD3(
            **common_kwargs,
            policy_delay=2,
            target_policy_noise=0.2,
            target_noise_clip=0.5,
        )
        print(f"\n✓ TD3 ready  |  Policy delay=2  |  Target smoothing ✓")
    else:
        model = DDPG(**common_kwargs)
        print(f"\n✓ DDPG ready  |  Single Q-network  |  Baseline mode")

    checkpoint_cb = CheckpointCallback(
        save_freq=args.save_freq,
        save_path=args.log_dir,
        name_prefix=f"{args.algo}_v4plus_{args.drones}x{args.nodes}",
        save_replay_buffer=True,
    )
    metrics_cb = ComprehensiveMetricsCallback(
        env_adapter=raw_env,
        log_freq=args.log_freq,
        verbose=1,
    )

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

    final = os.path.join(args.log_dir, f"{args.algo}_v4plus_final_{args.drones}x{args.nodes}")
    model.save(final)
    print(f"\n✓ Saved: {final}")
    print(f"  TensorBoard: tensorboard --logdir {args.log_dir}/tb_logs")


if __name__ == "__main__":
    main()
