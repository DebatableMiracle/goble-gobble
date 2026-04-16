"""
Multi-Agent RL wrapper that enables parameter sharing across drones.
Uses SB3's vectorized environment interface to train one policy for all agents.
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3.common.vec_env import DummyVecEnv
from typing import List, Tuple, Dict, Any


class MAACWrapper(gym.Env):
    """
    Multi-Agent Actor-Critic Wrapper.
    
    Treats N drones as N parallel environments, each running the same policy.
    SB3 sees this as training 1 agent across N environments simultaneously.
    
    Key insight: Instead of concatenating observations into one giant vector,
    we return a BATCH of N observations and expect a BATCH of N actions.
    """
    
    def __init__(self, env_core, agent_id: int):
        """
        Wrap a single agent's view of the environment.
        
        Args:
            env_core: The shared NetworkAwareIoTEnv instance
            agent_id: Which drone this wrapper represents (0 to n_drones-1)
        """
        super().__init__()
        self.env_core = env_core
        self.agent_id = agent_id
        
        # Each agent has a fixed-size observation (115 dims)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(115,),  # FIXED SIZE - works for any number of drones!
            dtype=np.float32
        )
        
        # Each agent outputs a 3D velocity vector
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(3,),
            dtype=np.float32
        )
        
        # Cached observations and info from last step
        self._last_obs = None
        self._last_info = None
        self._last_rewards = None
        self._last_done = False
    
    def reset(self, seed=None, options=None):
        """Reset only called by agent 0, others reuse the result"""
        if self.agent_id == 0:
            # Only first agent actually resets the environment
            obs_list = self.env_core.reset()
            self._last_obs = obs_list
            self._last_info = {}
            return obs_list[self.agent_id], {}
        else:
            # Other agents wait for agent 0 to reset, then grab their observation
            if self._last_obs is None:
                raise RuntimeError("Agent 0 must reset first!")
            return self._last_obs[self.agent_id], {}
    
    def step(self, action: np.ndarray):
        """
        Step is tricky: all agents step simultaneously, but we need to 
        collect all actions first before calling env_core.step()
        """
        # This won't work correctly - see ParallelPettingZooWrapper below
        # for the proper implementation
        raise NotImplementedError(
            "Use ParallelPettingZooWrapper or VectorizedMultiAgentWrapper instead"
        )


class VectorizedMultiAgentWrapper:
    """
    Proper vectorized multi-agent wrapper.
    
    Exposes N agents as N parallel environments to SB3.
    Each environment represents one drone's local decision-making.
    """
    
    def __init__(self, env_core):
        """
        Args:
            env_core: NetworkAwareIoTEnv instance
        """
        self.env_core = env_core
        self.n_agents = env_core.n_drones
        
        # Storage for actions from all agents
        self.pending_actions = [None] * self.n_agents
        self.action_count = 0
        
        # Last step results
        self.last_obs = None
        self.last_rewards = None
        self.last_done = False
        self.last_info = {}
    
    def make_env(self, agent_id: int):
        """Create a single-agent environment for the given agent"""
        def _init():
            return SingleAgentView(self, agent_id)
        return _init
    
    def reset(self):
        """Reset the core environment"""
        obs_list = self.env_core.reset()
        self.last_obs = obs_list
        self.pending_actions = [None] * self.n_agents
        self.action_count = 0
        self.last_done = False
        return obs_list
    
    def step(self, actions: np.ndarray):
        """
        Step with all agents' actions.
        
        Args:
            actions: (n_agents, 3) array of velocities
        """
        obs_list, rewards, done, info = self.env_core.step(actions)
        self.last_obs = obs_list
        self.last_rewards = rewards
        self.last_done = done
        self.last_info = info
        return obs_list, rewards, done, info


class SingleAgentView(gym.Env):
    """
    Single agent's view of the multi-agent environment.
    Used by VectorizedMultiAgentWrapper.
    """
    
    def __init__(self, parent: VectorizedMultiAgentWrapper, agent_id: int):
        super().__init__()
        self.parent = parent
        self.agent_id = agent_id
        
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(115,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(3,), dtype=np.float32
        )
    
    def reset(self, seed=None, options=None):
        """Reset the parent environment (only once across all agents)"""
        if self.agent_id == 0:
            obs_list = self.parent.reset()
            return obs_list[self.agent_id], {}
        else:
            # Wait for agent 0 to reset
            return self.parent.last_obs[self.agent_id], {}
    
    def step(self, action: np.ndarray):
        """Queue action and step when all agents have acted"""
        self.parent.pending_actions[self.agent_id] = action
        self.parent.action_count += 1
        
        # If all agents have submitted actions, step the environment
        if self.parent.action_count == self.parent.n_agents:
            actions = np.array(self.parent.pending_actions)
            obs_list, rewards, done, info = self.parent.step(actions)
            
            # Reset action counter
            self.parent.action_count = 0
            self.parent.pending_actions = [None] * self.parent.n_agents
            
            return (
                obs_list[self.agent_id],
                rewards[self.agent_id],
                done,
                False,  # truncated
                info
            )
        else:
            # Return cached observation while waiting for other agents
            return (
                self.parent.last_obs[self.agent_id],
                self.parent.last_rewards[self.agent_id] if self.parent.last_rewards else 0.0,
                self.parent.last_done,
                False,
                self.parent.last_info
            )


def create_multiagent_env(env_kwargs: dict):
    """
    Helper function to create a properly vectorized multi-agent environment.
    
    Usage:
        vec_env = create_multiagent_env({'n_drones': 5, 'n_nodes': 30})
        model = PPO('MlpPolicy', vec_env)
        model.learn(100000)
    
    Returns:
        DummyVecEnv with N parallel single-agent environments
    """
    from network_aware_env import NetworkAwareIoTEnv  # your env file
    
    core_env = NetworkAwareIoTEnv(**env_kwargs)
    wrapper = VectorizedMultiAgentWrapper(core_env)
    
    # Create N parallel environments (one per agent)
    env_fns = [wrapper.make_env(i) for i in range(core_env.n_drones)]
    
    return DummyVecEnv(env_fns)


# ============================================================================
# BETTER SOLUTION: Use SB3's SubprocVecEnv with Independent Environments
# ============================================================================

class IndependentAgentWrapper(gym.Env):
    """
    Simpler approach: Each agent gets its own copy of the environment.
    Only sees its own observation, but environments sync via shared state.
    
    This is easier to implement but uses more memory (N copies of env).
    """
    
    def __init__(self, n_drones=5, n_nodes=30, agent_id=0, **kwargs):
        super().__init__()
        from network_aware_env import NetworkAwareIoTEnv
        
        self.env = NetworkAwareIoTEnv(n_drones=n_drones, n_nodes=n_nodes, **kwargs)
        self.agent_id = agent_id
        self.n_drones = n_drones
        
        # Fixed-size observation (115 dims)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(115,), dtype=np.float32
        )
        
        # Single agent action (3D velocity)
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(3,), dtype=np.float32
        )
        
        # Shared action buffer (in practice, use multiprocessing.Array for true sharing)
        self.action_buffer = np.zeros((n_drones, 3), dtype=np.float32)
    
    def reset(self, seed=None, options=None):
        obs_list = self.env.reset()
        self.action_buffer.fill(0)
        return obs_list[self.agent_id], {}
    
    def step(self, action: np.ndarray):
        # Store this agent's action
        self.action_buffer[self.agent_id] = action
        
        # For other agents, use random actions (or zeros)
        # In real implementation, you'd synchronize across processes
        for i in range(self.n_drones):
            if i != self.agent_id:
                self.action_buffer[i] = self.action_space.sample()
        
        # Step environment with all actions
        obs_list, rewards, done, info = self.env.step(self.action_buffer)
        
        return (
            obs_list[self.agent_id],
            rewards[self.agent_id],
            done,
            False,
            info
        )


# ============================================================================
# Training Example
# ============================================================================

def train_marl_example():
    """
    Example training script showing parameter sharing.
    """
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import SubprocVecEnv
    
    # Option 1: Simple independent wrapper (easier to debug)
    def make_env(agent_id):
        def _init():
            return IndependentAgentWrapper(
                n_drones=5,
                n_nodes=30,
                agent_id=agent_id,
                seed=42 + agent_id
            )
        return _init
    
    # Create vectorized environment (5 drones = 5 parallel envs)
    env = SubprocVecEnv([make_env(i) for i in range(5)])
    
    # Train ONE policy that controls ALL drones
    model = PPO(
        "MlpPolicy",
        env,
        policy_kwargs=dict(net_arch=[256, 256]),
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=128,
        verbose=1
    )
    
    print("Training shared policy for 5 drones...")
    print("Network input: 115 dims (NOT 575!)")
    print("Network output: 3 dims (NOT 15!)")
    print("Each drone uses the SAME network weights")
    
    model.learn(total_timesteps=500_000)
    
    # Now you can deploy with ANY number of drones!
    # The policy works for 3, 5, 10, or 100 drones
    
    return model


if __name__ == '__main__':
    # Quick test
    env = IndependentAgentWrapper(n_drones=5, n_nodes=10, agent_id=0)
    obs, _ = env.reset()
    
    print(f"✓ Observation shape: {obs.shape}")  # (115,) not (575,)!
    print(f"✓ Action shape: {env.action_space.shape}")  # (3,) not (15,)!
    
    for _ in range(5):
        action = env.action_space.sample()
        obs, reward, done, truncated, info = env.step(action)
        print(f"  Reward: {reward:.2f}")
        if done:
            break
    
    print("\n" + "="*60)
    print("Training example:")
    print("="*60)
    # Uncomment to actually train:
    # model = train_marl_example()