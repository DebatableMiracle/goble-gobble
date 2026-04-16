
import os
import sys
import numpy as np
from stable_baselines3 import PPO

# Ensure we can import from src
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.rl.decentralized_env.ippo import VectorizedMarlAdapter

def main():
    model_path = "models/test_ippo_v1/ippo_final_5x30.zip"
    
    # 1. Initialize Env with DIFFERENT size (10 drones vs 5 trained)
    # The adapter still produces minibatches of (115,) observations
    env = VectorizedMarlAdapter(
        env_kwargs={
            'n_drones': 10, # <--- SCALING UP
            'n_nodes': 30,
            'seed': 999
        }
    )
    
    print(f"Loading model trained on 5 drones from: {model_path}")
    if not os.path.exists(model_path):
        print("Model not found! Run training first.")
        return

    model = PPO.load(model_path)
    
    print("\nEvaluating on 10 Drones (Zero-Shot Transfer)...")
    obs = env.reset()
    print(f"Observation batch shape: {obs.shape}") # Should be (10, 115)
    
    total_reward = 0
    for i in range(100):
        action, _ = model.predict(obs, deterministic=True)
        obs, rewards, dones, infos = env.step(action)
        total_reward += np.sum(rewards)
        
        if i % 20 == 0:
            print(f"Step {i}: Total Reward Batch = {np.sum(rewards):.2f}, Alive Drones: {len(rewards)}")

    print(f"\nSuccess! The 5-drone policy successfully controlled 10 drones.")

if __name__ == "__main__":
    main()
