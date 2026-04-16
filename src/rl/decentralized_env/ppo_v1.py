
import argparse
import os
import sys
import time
import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback

# Ensure we can import from src
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.rl.decentralized_env.decentralized_env_v1 import GymWrapper

def parse_args():
    parser = argparse.ArgumentParser(description="PPO Training for Decentralized UAV Network")
    parser.add_argument("--drones", type=int, default=5, help="Number of drones")
    parser.add_argument("--nodes", type=int, default=30, help="Number of IoT nodes")
    parser.add_argument("--timesteps", type=int, default=2_000_000, help="Total training timesteps")
    parser.add_argument("--comm-range", type=float, default=300.0, help="Communication range in meters")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--log-dir", type=str, default="models/decentralized_v1", help="Directory for logs and models")
    return parser.parse_args()

def main():
    args = parse_args()
    
    # Create directories
    log_dir = args.log_dir
    os.makedirs(log_dir, exist_ok=True)
    tb_log = os.path.join(log_dir, "tb_logs")
    
    # Initialize Environment
    # Note: We use the GymWrapper directly. For vectorized envs, we might need a make_env helper, 
    # but since this is multi-agent inside one env, a single instance is often enough.
    env = GymWrapper(
        n_drones=args.drones, 
        n_nodes=args.nodes, 
        comm_range=args.comm_range,
        seed=args.seed
    )
    
    print(f"Environment initialized: {args.drones} Drones, {args.nodes} Nodes")
    print(f"Observation Space: {env.observation_space.shape}")
    print(f"Action Space: {env.action_space.shape}")

    # PPO Configuration
    model = PPO(
        "MlpPolicy",
        env,
        policy_kwargs=dict(
            net_arch=[256, 256, 128], # Larger network for complex input
            activation_fn=os.sys.modules['torch.nn'].ReLU
        ),
        learning_rate=3e-4,
        n_steps=4096,       # Longer rollouts
        batch_size=128,
        ent_coef=0.01,      # Exploration
        gamma=0.99,
        verbose=1,
        tensorboard_log=tb_log,
        seed=args.seed,
        device='cpu'
    )
    
    # Callbacks
    checkpoint_callback = CheckpointCallback(
        save_freq=100_000,
        save_path=log_dir,
        name_prefix=f"ppo_decentralized_{args.drones}x{args.nodes}"
    )
    
    print(f"Starting training for {args.timesteps} timesteps...")
    start_time = time.time()
    
    try:
        model.learn(
            total_timesteps=args.timesteps,
            callback=[checkpoint_callback],
            progress_bar=True
        )
    except KeyboardInterrupt:
        print("\nTraining interrupted by user. Saving current model...")
    
    # Save Final Model
    final_path = os.path.join(log_dir, f"ppo_final_{args.drones}x{args.nodes}")
    model.save(final_path)
    print(f"Training finished in {time.time() - start_time:.2f}s")
    print(f"Model saved to {final_path}")

if __name__ == "__main__":
    main()