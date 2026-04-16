import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import sys

def tensorboard_smoothing(scalars, weight=0.95):
    last = 0
    debias_weight = 0
    smoothed = []
    for point in scalars:
        last = last * weight + point
        debias_weight = debias_weight * weight + 1
        smoothed.append(last / debias_weight)
    return np.array(smoothed)

def plot_all_runs(log_dirs, output_dir="final_graphs", smooth_weight=0.85):
    os.makedirs(output_dir, exist_ok=True)
    
    plt.figure(figsize=(12, 8))
    
    # Colors for different algorithms
    colors = {
        'TD3': 'blue',
        'DDPG': 'red',
        'PPO': 'green',
        'A2C': 'orange'
    }
    
    for alg, path in log_dirs.items():
        if not os.path.exists(path):
            print(f"Warning: Path {path} not found for {alg}")
            continue
            
        try:
            df = pd.read_csv(path)
            
            # Check for user-provided CSV format: Wall time,Step,Value
            if 'Step' in df.columns and 'Value' in df.columns:
                timesteps = df['Step'].values
                rewards = df['Value'].values
                
                smoothed = tensorboard_smoothing(rewards, weight=smooth_weight)
                
                plt.plot(timesteps, smoothed, label=f"{alg}", color=colors.get(alg, 'black'), linewidth=2)
            
            # Fallback to monitor.csv format (r, l, t)
            elif 'r' in df.columns and 'l' in df.columns:
                rewards = df['r'].values
                lengths = df['l'].values
                timesteps = np.cumsum(lengths)
                
                smoothed = tensorboard_smoothing(rewards, weight=smooth_weight)
                
                plt.plot(timesteps, smoothed, label=f"{alg}", color=colors.get(alg, 'black'), linewidth=2)
            else:
                 print(f"Compatible columns not found in {path}")

        except Exception as e:
            print(f"Error reading {alg}: {e}")

    plt.xlabel("Total Timesteps")
    plt.ylabel("Average Episode Reward")
    plt.title("Comparative Training Performance")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    out_path = os.path.join(output_dir, "comparative_training_rewards.png")
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    print(f"Saved comparative plot to {out_path}")

    # Generate individual plots
    for alg, path in log_dirs.items():
        if not os.path.exists(path): continue
        try:
            df = pd.read_csv(path) # Re-read to be safe
            
            if 'Step' in df.columns and 'Value' in df.columns:
                timesteps = df['Step'].values
                rewards = df['Value'].values
                smoothed = tensorboard_smoothing(rewards, weight=smooth_weight)
                
                plt.figure(figsize=(10, 6))
                plt.plot(timesteps, smoothed, label="Smoothed Reward", color=colors.get(alg, 'blue'), linewidth=2)
                plt.xlabel("Total Timesteps")
                plt.ylabel("Episode Reward")
                plt.title(f"{alg} Training Performance")
                plt.legend()
                plt.grid(True, alpha=0.3)
                plt.savefig(os.path.join(output_dir, f"{alg}_training_plot.png"), dpi=200)
                plt.close()
                
            elif 'r' in df.columns and 'l' in df.columns:
                rewards = df['r'].values
                lengths = df['l'].values
                timesteps = np.cumsum(lengths)
                smoothed = tensorboard_smoothing(rewards, weight=smooth_weight)
                
                plt.figure(figsize=(10, 6))
                plt.plot(timesteps, smoothed, label="Smoothed Reward", color=colors.get(alg, 'blue'), linewidth=2)
                plt.xlabel("Total Timesteps")
                plt.ylabel("Episode Reward")
                plt.title(f"{alg} Training Performance")
                plt.legend()
                plt.grid(True, alpha=0.3)
                plt.savefig(os.path.join(output_dir, f"{alg}_training_plot.png"), dpi=200)
                plt.close()
        except:
             pass

if __name__ == "__main__":
    # Define paths to user CSVs
    base_dir = "/home/anubhav/development/MARL-mark-I/results/3x10"
    
    logs = {
        "TD3": os.path.join(base_dir, "TD3_1.csv"),
        "DDPG": os.path.join(base_dir, "DDPG_1.csv"),
        "PPO": os.path.join(base_dir, "PPO_1.csv") 
    }
    
    plot_all_runs(logs)
