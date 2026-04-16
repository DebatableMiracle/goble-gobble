"""
Evaluate trained policies on different environment configurations.
Tests transfer learning: e.g., train on 5x30, test on 8x50.
"""

import argparse
import os
import sys
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from stable_baselines3 import PPO, SAC, TD3, DDPG
from src.rl.decentralized_env.decentralized_env_v3 import NetworkAwareIoTEnv


class PolicyEvaluator:
    """Evaluate trained policies on various environment configurations"""
    
    def __init__(self, model_path, algorithm='PPO'):
        self.model_path = model_path
        self.algorithm = algorithm
        
        # Load model
        print(f"Loading {algorithm} model from {model_path}")
        if algorithm == 'PPO':
            self.model = PPO.load(model_path)
        elif algorithm == 'SAC':
            self.model = SAC.load(model_path)
        elif algorithm == 'TD3':
            self.model = TD3.load(model_path)
        elif algorithm == 'DDPG':
            self.model = DDPG.load(model_path)
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")
    
    def evaluate_on_config(self, n_drones, n_nodes, n_episodes=10, max_steps=500):
        """
        Evaluate policy on specific environment configuration
        """
        print(f"\n{'='*60}")
        print(f"Evaluating on {n_drones} drones × {n_nodes} nodes")
        print(f"{'='*60}")
        
        # Create environment
        env = NetworkAwareIoTEnv(
            n_drones=n_drones,
            n_nodes=n_nodes,
            max_steps=max_steps,
            seed=42,
            collection_range=100.0
        )
        
        episode_results = []
        
        for ep in range(n_episodes):
            obs_list = env.reset()
            done = False
            episode_reward = 0
            step_count = 0
            
            while not done:
                # Get actions for all drones
                actions = []
                for obs in obs_list:
                    action, _ = self.model.predict(obs, deterministic=True)
                    actions.append(action)
                
                obs_list, rewards, done, info = env.step(actions)
                episode_reward += sum(rewards)
                step_count += 1
            
            # Collect episode metrics
            result = {
                'episode': ep + 1,
                'total_reward': episode_reward,
                'steps': step_count,
                'collection_rate': info.get('collection_rate', 0),
                'total_collected': info.get('total_collected', 0),
                'total_generated': info.get('total_generated', 0),
                'total_expired': info.get('total_expired', 0),
                'total_overflow': info.get('total_overflow', 0),
                'avg_aoi': info.get('avg_aoi', 0),
                'avg_buffer_fill': info.get('avg_buffer_fill', 0),
                'IL_total': info.get('total_expired', 0) + info.get('total_overflow', 0),
            }
            
            # Calculate derived metrics
            if result['total_generated'] > 0:
                result['IL_rate'] = (result['IL_total'] / result['total_generated']) * 100
                result['PDR'] = (result['total_collected'] / result['total_generated']) * 100
            else:
                result['IL_rate'] = 0
                result['PDR'] = 0
            
            episode_results.append(result)
            
            print(f"  Episode {ep+1}/{n_episodes}: "
                  f"Reward={episode_reward:.0f}, "
                  f"CR={result['collection_rate']:.2%}, "
                  f"IL={result['IL_rate']:.1f}%, "
                  f"AoI={result['avg_aoi']:.2f}")
        
        # Aggregate statistics
        stats = self._aggregate_results(episode_results)
        stats['config'] = f"{n_drones}x{n_nodes}"
        
        return stats, episode_results
    
    def _aggregate_results(self, results):
        """Compute mean and std across episodes"""
        keys = ['total_reward', 'collection_rate', 'IL_rate', 'avg_aoi', 
                'avg_buffer_fill', 'PDR', 'steps']
        
        stats = {}
        for key in keys:
            values = [r[key] for r in results]
            stats[f'{key}_mean'] = np.mean(values)
            stats[f'{key}_std'] = np.std(values)
        
        return stats
    
    def save_results(self, all_stats, output_path):
        """Save evaluation results to JSON"""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(all_stats, f, indent=2)
        
        print(f"\n✓ Results saved to {output_path}")
    
    def plot_transfer_performance(self, all_stats, output_path):
        """Create visualization comparing performance across configs"""
        configs = [s['config'] for s in all_stats]
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle(f'{self.algorithm} - Transfer Learning Performance', fontsize=16)
        
        metrics = [
            ('total_reward_mean', 'Episode Reward', 'Reward'),
            ('collection_rate_mean', 'Collection Rate', 'Rate (%)'),
            ('IL_rate_mean', 'Information Loss Rate', 'IL (%)'),
            ('avg_aoi_mean', 'Average AoI', 'Timesteps'),
            ('avg_buffer_fill_mean', 'Average Buffer Fill', 'Fill Ratio'),
            ('PDR_mean', 'Packet Delivery Ratio', 'PDR (%)')
        ]
        
        for idx, (metric, title, ylabel) in enumerate(metrics):
            ax = axes[idx // 3, idx % 3]
            
            means = [s[metric] for s in all_stats]
            stds = [s[metric.replace('_mean', '_std')] for s in all_stats]
            
            x = np.arange(len(configs))
            ax.bar(x, means, yerr=stds, capsize=5, alpha=0.7)
            ax.set_xticks(x)
            ax.set_xticklabels(configs, rotation=45, ha='right')
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        
        output_path = Path(output_path).with_suffix('.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"✓ Plot saved to {output_path}")
        plt.close()


def main():
    parser = argparse.ArgumentParser(description="Evaluate policy transfer")
    parser.add_argument('--model', type=str, required=True, help='Path to saved model (.zip)')
    parser.add_argument('--algorithm', type=str, required=True, choices=['PPO', 'SAC', 'TD3', 'DDPG'])
    parser.add_argument('--episodes', type=int, default=10, help='Episodes per config')
    parser.add_argument('--output', type=str, default='eval_results', help='Output directory')
    args = parser.parse_args()
    
    # Initialize evaluator
    evaluator = PolicyEvaluator(args.model, args.algorithm)
    
    # Test configurations (train → test)
    # Assuming trained on 5x30
    configs = [
        (5, 30),   # Same as training (baseline)
        (3, 20),   # Smaller (easier)
        (5, 40),   # More nodes
        (8, 30),   # More drones
        (8, 50),   # Larger overall (hardest)
    ]
    
    all_stats = []
    
    print(f"\n{'='*60}")
    print(f"Transfer Learning Evaluation: {args.algorithm}")
    print(f"Model: {args.model}")
    print(f"{'='*60}")
    
    for n_drones, n_nodes in configs:
        stats, _ = evaluator.evaluate_on_config(
            n_drones=n_drones,
            n_nodes=n_nodes,
            n_episodes=args.episodes
        )
        all_stats.append(stats)
    
    # Save results
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    results_path = output_dir / f'{args.algorithm}_transfer_results.json'
    evaluator.save_results(all_stats, results_path)
    
    # Create visualization
    plot_path = output_dir / f'{args.algorithm}_transfer_plot'
    evaluator.plot_transfer_performance(all_stats, plot_path)
    
    # Print summary table
    print(f"\n{'='*60}")
    print("TRANSFER LEARNING SUMMARY")
    print(f"{'='*60}")
    print(f"{'Config':<10} {'Reward':<12} {'CR (%)':<10} {'IL (%)':<10} {'AoI':<8}")
    print('-' * 60)
    
    for stats in all_stats:
        print(f"{stats['config']:<10} "
              f"{stats['total_reward_mean']:>8.0f}±{stats['total_reward_std']:<5.0f} "
              f"{stats['collection_rate_mean']*100:>5.1f}±{stats['collection_rate_std']*100:<4.1f} "
              f"{stats['IL_rate_mean']:>5.1f}±{stats['IL_rate_std']:<4.1f} "
              f"{stats['avg_aoi_mean']:>5.2f}±{stats['avg_aoi_std']:<5.2f}")
    
    print('=' * 60)
    print(f"\n✓ Evaluation complete! Results in {output_dir}")


if __name__ == '__main__':
    main()
