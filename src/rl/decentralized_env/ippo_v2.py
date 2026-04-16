
import argparse
import os
import sys
import time
import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.callbacks import CheckpointCallback

# Ensure we can import from src
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Import the core physics environment (NOT the Wrapper!)
from src.rl.decentralized_env.decentralized_env_v1 import NetworkAwareIoTEnv

class SingleAgentAdapter(gym.Env):
    """
    Adapts the Multi-Agent Environment to look like a Single-Agent Environment 
    for one specific drone.
    
    This allows us to spawn N copies of this adapter (one per drone) and 
    train them in parallel using standard vectors.
    """
    def __init__(self, core_env_kwargs, agent_id):
        self.env = NetworkAwareIoTEnv(**core_env_kwargs)
        self.agent_id = agent_id
        
        # Hardcoded for now based on v1 env
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(115,), dtype=np.float32
        )
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(3,), dtype=np.float32
        )
        
        # Shared sync buffer (simulating shared memory for simple sync)
        # In a real SubprocVecEnv, we'd need a Manager or just accept async lag.
        # For DummyVecEnv (sequential), we can cheat a bit or just use the Independent Algo.
        
    def reset(self, seed=None, options=None):
        # We need a way to sync resets if they share the physics.
        # simplified approach: Independent Episodes.
        # Each "Agent View" runs its OWN full simulation, but only controls ONE drone.
        # The other drones are NPCs (Non-Player Characters).
        # To make this fully cooperative MARL, we usually use a shared controller.
        
        # But wait! The user wants Parameter Sharing.
        # The Easiest way to do Parameter Sharing with SB3 is:
        # 1. Step the Main Env with N actions.
        # 2. Get N observations.
        # 3. Store them as a Batch of N.
        # 4. Return to PPO.
        
        # This implementation below is the "Batch Wrapper" approach (VectorizedMultiAgentWrapper)
        # It is much more efficient than N separate simulations.
        return self.env.reset()[self.agent_id], {}

    def step(self, action):
        raise NotImplementedError("Do not use SingleAgentAdapter with standard step(). Use the Vectorized Wrapper.")


class VectorizedMarlAdapter(DummyVecEnv):
    """
    Tricks SB3 into thinking it has N parallel environments, 
    when it actually has 1 environment with N agents.
    """
    def __init__(self, env_kwargs):
        self.core_env = NetworkAwareIoTEnv(**env_kwargs)
        self.num_envs = self.core_env.n_drones
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(115,), dtype=np.float32)
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        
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
        return np.stack(obs_list)

    def step_async(self, actions):
        self.actions = actions

    def step_wait(self):
        # Apply all actions at once
        obs_list, rewards, done, info = self.core_env.step(self.actions)
        
        # If done, auto-reset (Gym VectorEnv standard)
        if done:
            new_obs_list = self.core_env.reset()
            # In a real scenario, we might want terminal observation in info
            # but for now we just return the new observations
            return np.stack(new_obs_list), np.array(rewards), np.array([True] * self.num_envs), [info] * self.num_envs
        
        return np.stack(obs_list), np.array(rewards), np.array([False] * self.num_envs), [info] * self.num_envs

    def close(self):
        pass
    
    def get_attr(self, attr_name, indices=None):
        return [getattr(self.core_env, attr_name) for _ in range(self.num_envs)]


def parse_args():
    parser = argparse.ArgumentParser(description="Independent PPO (Parameter Sharing) for Decentralized UAV")
    parser.add_argument("--drones", type=int, default=5, help="Number of drones")
    parser.add_argument("--nodes", type=int, default=30, help="Number of IoT nodes")
    parser.add_argument("--timesteps", type=int, default=2_000_000, help="Total training steps")
    parser.add_argument("--log-dir", type=str, default="models/ippo_v1", help="Log directory")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()

def main():
    args = parse_args()
    os.makedirs(args.log_dir, exist_ok=True)
    
    # 1. Create the Vectorized Adapter
    # This creates ONE physics world, but exposes it as N generic agents.
    env = VectorizedMarlAdapter(
        env_kwargs={
            'n_drones': args.drones,
            'n_nodes': args.nodes,
            'seed': args.seed
        }
    )
    
    print(f"initialized IPPO with Parameter Sharing.")
    print(f"Core Env: 1 instance")
    print(f"Agents (Batch Size): {env.num_envs}")
    print(f"Input Shape: {env.observation_space.shape}")
    print(f"Output Shape: {env.action_space.shape}")
    
    # 2. Train PPO
    model = PPO(
        "MlpPolicy",
        env,
        policy_kwargs=dict(net_arch=[256, 256, 128]),
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=128 * args.drones, # Bigger batch since we have N agents
        ent_coef=0.01,
        gamma=0.99,
        verbose=1,
        tensorboard_log=os.path.join(args.log_dir, "tb_logs"),
        device='cpu' # Avoiding GPU overhead for small MLP
    )
    
    checkpoint_callback = CheckpointCallback(
        save_freq=50_000,
        save_path=args.log_dir,
        name_prefix=f"ippo_{args.drones}x{args.nodes}"
    )
    
    print("Starting training...")
    try:
        model.learn(
            total_timesteps=args.timesteps,
            callback=[checkpoint_callback],
            progress_bar=True
        )
    except KeyboardInterrupt:
        print("Training interrupted.")
        
    model.save(os.path.join(args.log_dir, f"ippo_final_{args.drones}x{args.nodes}"))
    print("Derived policy saved.")

if __name__ == "__main__":
    main()
