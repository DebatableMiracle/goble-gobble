"""
MAPPO V5 Training Script - Publication Quality (Extreme Performance Edition)
==========================================================================

Optimized for: 96GB GPU / Multi-core CPU
Features: 
- SubprocVecEnv core-level parallelism
- MARL Flattening (treats N drones in M envs as N*M agents)
- VecNormalize for publication-smooth curves
- High-throughput hyperparameter tuning
"""

import argparse
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import gymnasium as gym
import wandb
from wandb.integration.sb3 import WandbCallback
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize, VecEnvWrapper
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback

# Ensure we can import from src
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.rl.decentralized_env.decentralized_env_v5 import NetworkAwareIoTEnv
from src.rl.decentralized_env.enhanced_metrics_callback import EnhancedMetricsCallback

def str_to_bool(v):
    if isinstance(v, bool): return v
    return v.lower() in ('yes', 'true', 't', 'y', '1')

# ---------------------------------------------------------------------------
# MARL Adapter: One Drone per Environment View
# ---------------------------------------------------------------------------

class DecentralizedDroneEnv(gym.Env):
    """
    A single-agent view of a multi-agent environment.
    One core env is wrapped, but this env only represents ONE drone at a time?
    No, better: One env handles N drones, and the Wrapper flattens them.
    """
    def __init__(self, env_kwargs):
        super().__init__()
        self.core_env = NetworkAwareIoTEnv(**env_kwargs)
        self.n_agents = self.core_env.n_drones
        
        # Define spaces for a SINGLE drone
        if self.core_env.use_attention:
            from gymnasium import spaces
            self.observation_space = spaces.Dict({
                'own_state': spaces.Box(low=-np.inf, high=np.inf, shape=(10,), dtype=np.float32),
                'agents': spaces.Box(low=-np.inf, high=np.inf, shape=(self.core_env.max_agents, 6), dtype=np.float32),
                'nodes': spaces.Box(low=-np.inf, high=np.inf, shape=(self.core_env.max_nodes, 7), dtype=np.float32),
                'agent_mask': spaces.Box(low=0, high=1, shape=(self.core_env.max_agents,), dtype=np.float32),
                'node_mask': spaces.Box(low=0, high=1, shape=(self.core_env.max_nodes,), dtype=np.float32),
                'network_stats': spaces.Box(low=-np.inf, high=np.inf, shape=(5,), dtype=np.float32),
            })
        else:
            from gymnasium import spaces
            obs_dim = 10 + (self.core_env.k_nearest_drones * 6) + (self.core_env.k_nearest_nodes * 7) + 5
            self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)
            
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        
    def reset(self, seed=None, options=None):
        obs_list = self.core_env.reset()
        # Return as a list of observations (Special MARL batching)
        return obs_list, {}

    def step(self, actions):
        # In this MARL mode, 'actions' is actually [n_agents, 3]
        obs, rews, done, info = self.core_env.step(actions)
        # Note: SB3 VecEnv expects one obs, one rew. 
        # But we will use a Wrapper to flatten this.
        return obs, rews, done, False, info

# ---------------------------------------------------------------------------
# MARL Flattening Wrapper: The Secret to Speed
# ---------------------------------------------------------------------------

class MarlFlatteningWrapper(VecEnvWrapper):
    """
    Takes a VecEnv that returns [NAgents, ObsDim] and flattens it 
    so SB3 thinks there are NumEnvs * NAgents parallel environments.
    """
    def __init__(self, venv):
        self.n_agents = venv.get_attr("n_agents")[0]
        super().__init__(venv)
        self.num_envs = venv.num_envs * self.n_agents

    def reset(self):
        obs = self.venv.reset() # [NumEnvs, NAgents, ObsDim]
        return self._flatten(obs)

    def step_async(self, actions):
        # Actions come in as [NumEnvs * NAgents, ActionDim]
        # Unflatten to [NumEnvs, NAgents, ActionDim]
        actions = actions.reshape(self.venv.num_envs, self.n_agents, -1)
        self.venv.step_async(actions)

    def step_wait(self):
        obs, rews, dones, infos = self.venv.step_wait()
        
        # infos is [NumEnvs] list of dicts. We need to expand it to [NumEnvs * NAgents]
        new_infos = []
        for i in range(self.venv.num_envs):
            for j in range(self.n_agents):
                agent_info = infos[i].copy()
                agent_info['agent_id'] = j
                # If done, add episode stats for each agent
                if dones[i] and 'episode' in infos[i]:
                    # distribute episode stats
                    pass
                new_infos.append(agent_info)

        return self._flatten(obs), rews.flatten(), dones.repeat(self.n_agents), new_infos

    def _flatten(self, obs):
        if isinstance(obs, dict):
            return {k: v.reshape(self.num_envs, *v.shape[2:]) for k, v in obs.items()}
        return obs.reshape(self.num_envs, -1)

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="MAPPO V5 Butter Edition")
    parser.add_argument('--drones', type=int, default=5)
    parser.add_argument('--nodes', type=int, default=30)
    parser.add_argument('--parallel-envs', type=int, default=16, help="Parallel CPU instances")
    parser.add_argument('--timesteps', type=int, default=10_000_000)
    parser.add_argument('--log-dir', type=str, default='models/mappo_v5_butter')
    parser.add_argument('--attention', type=str_to_bool, default=False)
    parser.add_argument('--wandb', type=str_to_bool, default=False, help="Enable WandB logging")
    parser.add_argument('--wandb-project', type=str, default="MARL-mark-I", help="WandB project name")
    args = parser.parse_args()

    os.makedirs(args.log_dir, exist_ok=True)

    env_kwargs = {
        'n_drones': args.drones,
        'n_nodes': args.nodes,
        'use_attention': args.attention,
    }

    def make_env():
        return DecentralizedDroneEnv(env_kwargs)

    print(f"🚀 Initializing {args.parallel_envs} parallel core environments...")
    # Parallel CPU stepping
    venv = SubprocVecEnv([make_env for _ in range(args.parallel_envs)])
    
    # Flatten N drones into M envs -> Total M*N parallel agents
    env = MarlFlatteningWrapper(venv)
    
    # Butter curves: Critical Reward Normalization
    env = VecNormalize(env, norm_obs=False, norm_reward=True, clip_reward=10.0)

    # WandB Initialization
    run_name = f"mappo_v5_{int(time.time())}"
    if args.wandb:
        wandb.init(
            project=args.wandb_project,
            name=run_name,
            config=vars(args),
            sync_tensorboard=True,
            monitor_gym=True,
            save_code=True,
        )

    print(f"✓ Total parallel agents: {env.num_envs}")
    
    # 96GB GPU Optimized PPO
    model = PPO(
        "MultiInputPolicy" if args.attention else "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=1024,                  # Frequent updates per agent
        batch_size=4096,               # LARGE batch size for butter-smooth gradients
        n_epochs=15,                   # Higher data reuse
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        clip_range_vf=0.2,             # Essential for stabilized Value Function
        ent_coef=0.015,                # Sustained exploration
        policy_kwargs=dict(
            net_arch=dict(pi=[512, 512, 256], vf=[512, 512, 256]),
            ortho_init=True
        ),
        verbose=1,
        tensorboard_log=os.path.join(args.log_dir, "tb_logs"),
        device='cuda'
    )

    checkpoint_cb = CheckpointCallback(save_freq=100_000, save_path=args.log_dir, name_prefix="v5_butter")
    metrics_cb = EnhancedMetricsCallback(env=env, verbose=1)
    
    callbacks = [checkpoint_cb, metrics_cb]
    if args.wandb:
        callbacks.append(WandbCallback(verbose=2, gradient_save_freq=1000))

    print("\nStarting Training (Extreme Performance Mode)...")
    model.learn(total_timesteps=args.timesteps, callback=callbacks, progress_bar=True)
    
    model.save(os.path.join(args.log_dir, "mappo_v5_butter_final"))
    env.save(os.path.join(args.log_dir, "vecnormalize.pkl"))

if __name__ == "__main__":
    main()
