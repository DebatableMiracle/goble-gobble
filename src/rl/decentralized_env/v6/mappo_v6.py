"""MAPPO V6 Training - Multi-Agent PPO with parameter sharing for mobile IoT"""
import argparse, os, sys, time, json
import gymnasium as gym
import numpy as np
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback

sys.path.insert(0, os.path.dirname(__file__) + "/..")
from v6.decentralized_env_v6 import MobileIoTEnv

class VectorizedMarlAdapter(DummyVecEnv):
    """MAPPO adapter - tricks SB3 into N parallel envs"""
    def __init__(self, env_kwargs):
        self.core_env = MobileIoTEnv(**env_kwargs)
        self.num_envs = self.core_env.n_drones
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(self.core_env._obs_dim,), dtype=np.float32)
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        self.episode_rewards = [0.0] * self.num_envs
        self.episode_lengths = [0] * self.num_envs
        self.episode_count = 0
        self.actions = [None] * self.num_envs
        self.keys, self.buf_obs, self.buf_dones, self.buf_rews, self.buf_infos = [], None, None, None, None
        self.metadata = {"render_modes": []}

    def reset(self):
        obs_list = self.core_env.reset()
        self.episode_rewards = [0.0] * self.num_envs
        self.episode_lengths = [0] * self.num_envs
        return np.stack(obs_list)

    def step_async(self, actions):
        self.actions = actions

    def step_wait(self):
        obs_list, rewards, done, info = self.core_env.step(self.actions)
        for i in range(self.num_envs):
            self.episode_rewards[i] += rewards[i]
            self.episode_lengths[i] += 1
        
        infos = [{agent_id: i, **info} for i in range(self.num_envs)]
        if done:
            terminal_obs = np.stack(obs_list)
            for i, inf in enumerate(infos):
                inf[episode] = {r: self.episode_rewards[i], l: self.episode_lengths[i], t: time.time()}
                inf[is_success] = info.get(collection_rate, 0) > 0.5
                inf[terminal_observation] = terminal_obs[i]
            new_obs_list = self.core_env.reset()
            self.episode_rewards = [0.0] * self.num_envs
            self.episode_lengths = [0] * self.num_envs
            self.episode_count += 1
            return np.stack(new_obs_list), np.array(rewards, dtype=np.float32), np.array([True] * self.num_envs, dtype=bool), infos
        return np.stack(obs_list), np.array(rewards, dtype=np.float32), np.array([False] * self.num_envs, dtype=bool), infos

    def close(self):
        pass

class MetricsCallback(BaseCallback):
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_info_buffer = []    
    def _on_step(self):
        for info in self.locals.get(infos, []):
            if episode in info:
                self.episode_info_buffer.append(info)
                tg, te, to, tc = info.get(total_generated,1), info.get(total_expired,0), info.get(total_overflow,0), info.get(total_collected,0)
                IL_total = te + to
                IL_rate = (IL_total / max(1, tg)) * 100.0
                self.logger.record(paper/IL_total, IL_total)
                self.logger.record(paper/IL_rate_percent, IL_rate)
                self.logger.record(metrics/collection_rate, info.get(collection_rate, 0))
                self.logger.record(metrics/avg_aoi, info.get(avg_aoi, 0))
                if avg_node_speed in info:
                    self.logger.record(mobility/avg_node_speed, info[avg_node_speed])
                if len(self.episode_info_buffer) > 100:
                    self.episode_info_buffer.pop(0)
        return True

def str_to_bool(v):
    if isinstance(v, bool): return v
    if v.lower() in (yes,true,t,1): return True
    elif v.lower() in (no,false,f,0): return False
    else: raise argparse.ArgumentTypeError(Boolean
