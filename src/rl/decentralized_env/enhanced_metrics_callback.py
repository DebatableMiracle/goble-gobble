"""
Enhanced Metrics Callback for V5 - Comprehensive TensorBoard Logging + Spatial Heatmaps

Features:
- All paper metrics (IL, CR, AoI, PDR, Energy)
- Spatial heatmaps (AoI and buffer fill across network)
- Temporal tracking (metrics over time)
- Physics-specific metrics (comm success, energy consumption)
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for TensorBoard
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from stable_baselines3.common.callbacks import BaseCallback
import io
from PIL import Image


class EnhancedMetricsCallback(BaseCallback):
    """
    Comprehensive metrics logging with spatial visualization.
    
    Logs to TensorBoard:
    - Paper metrics: IL, CR, AoI, PDR
    - Energy metrics: consumption, remaining battery
    - Communication metrics: success rate, message passing
    - Spatial heatmaps: AoI distribution, buffer fill across nodes
    - Temporal trends: metrics evolution over episodes
    """
    
    def __init__(self, env, log_heatmaps=True, heatmap_freq=100, verbose=0):
        """
        Args:
            env: The environment instance (for accessing node positions)
            log_heatmaps: Whether to log spatial heatmaps
            heatmap_freq: Log heatmaps every N episodes
            verbose: Verbosity level
        """
        super().__init__(verbose)
        self.env = env
        self.log_heatmaps = log_heatmaps
        self.heatmap_freq = heatmap_freq
        self.episode_info_buffer = []
        self.episode_counter = 0
        
        # Track metrics over time for trend analysis
        self.aoi_history = []
        self.il_history = []
        self.cr_history = []
        self.energy_history = []
        
    def _on_step(self) -> bool:
        for info in self.locals.get('infos', []):
            if 'episode' in info:
                self.episode_info_buffer.append(info)
                self.episode_counter += 1
                
                # ============================================
                # PAPER METRICS
                # ============================================
                total_generated = info.get('total_generated', 1)
                total_expired = info.get('total_expired', 0)
                total_overflow = info.get('total_overflow', 0)
                total_collected = info.get('total_collected', 0)
                
                # Information Loss
                IL_buffer = total_overflow
                IL_relay = total_expired
                IL_total = IL_buffer + IL_relay
                IL_rate = (IL_total / max(1, total_generated)) * 100.0
                
                self.logger.record('paper/IL_buffer_overflow', IL_buffer)
                self.logger.record('paper/IL_ttl_expiration', IL_relay)
                self.logger.record('paper/IL_total', IL_total)
                self.logger.record('paper/IL_rate_percent', IL_rate)
                
                # Collection Rate
                collection_rate = info.get('collection_rate', 0)
                self.logger.record('paper/collection_rate', collection_rate)
                
                # Packet Delivery Ratio
                pdr = (total_collected / max(1, total_generated)) * 100.0
                self.logger.record('paper/packet_delivery_ratio', pdr)
                
                # Age of Information
                avg_aoi = info.get('avg_aoi', 0)
                self.logger.record('paper/avg_aoi', avg_aoi)
                
                # Episode length (proxy for energy consumption pre-V5)
                episode_steps = info.get('step', 0)
                self.logger.record('paper/episode_steps', episode_steps)
                
                # ============================================
                # ENERGY METRICS (V5 Physics)
                # ============================================
                total_energy_consumed = info.get('total_energy_consumed', 0)
                avg_energy_remaining = info.get('avg_energy_remaining', 1.0)
                drones_alive = info.get('drones_alive', 0)
                
                self.logger.record('energy/total_consumed_joules', total_energy_consumed)
                self.logger.record('energy/avg_remaining_percent', avg_energy_remaining * 100)
                self.logger.record('energy/drones_alive', drones_alive)
                self.logger.record('energy/energy_efficiency_j_per_packet', 
                                   total_energy_consumed / max(1, total_collected))
                
                # ============================================
                # COMMUNICATION METRICS (V5 Physics)
                # ============================================
                comm_success_rate = info.get('comm_success_rate', 1.0)
                self.logger.record('communication/success_rate_percent', comm_success_rate * 100)
                
                # ============================================
                # BUFFER METRICS
                # ============================================
                avg_buffer_fill = info.get('avg_buffer_fill', 0)
                critical_nodes = len(info.get('critical_nodes', []))
                
                self.logger.record('buffer/avg_fill_percent', avg_buffer_fill * 100)
                self.logger.record('buffer/critical_nodes_count', critical_nodes)
                self.logger.record('buffer/overflow_rate_percent', 
                                   (total_overflow / max(1, total_generated)) * 100)
                
                # ============================================
                # PACKET STATISTICS
                # ============================================
                self.logger.record('packets/generated', total_generated)
                self.logger.record('packets/collected', total_collected)
                self.logger.record('packets/expired', total_expired)
                self.logger.record('packets/overflow', total_overflow)
                self.logger.record('packets/lost_total', total_expired + total_overflow)
                
                # ============================================
                # PERFORMANCE METRICS
                # ============================================
                # Success metric: >80% CR and <20% IL
                is_success = (collection_rate > 0.8) and (IL_rate < 20.0)
                self.logger.record('performance/success', float(is_success))
                self.logger.record('performance/reward_mean', info['episode']['r'])
                
                # Fairness: Gini coefficient would go here if we track per-node collections
                
                # ============================================
                # TEMPORAL TRENDS
                # ============================================
                self.aoi_history.append(avg_aoi)
                self.il_history.append(IL_rate)
                self.cr_history.append(collection_rate)
                self.energy_history.append(avg_energy_remaining)
                
                # Keep last 1000 episodes
                for hist in [self.aoi_history, self.il_history, self.cr_history, self.energy_history]:
                    if len(hist) > 1000:
                        hist.pop(0)
                
                # Log trends (rolling average over last 100 episodes)
                if len(self.aoi_history) >= 10:
                    self.logger.record('trends/aoi_ma100', np.mean(self.aoi_history[-100:]))
                    self.logger.record('trends/il_ma100', np.mean(self.il_history[-100:]))
                    self.logger.record('trends/cr_ma100', np.mean(self.cr_history[-100:]))
                    self.logger.record('trends/energy_ma100', np.mean(self.energy_history[-100:]))
                
                # ============================================
                # SPATIAL HEATMAPS (Every N episodes)
                # ============================================
                if self.log_heatmaps and (self.episode_counter % self.heatmap_freq == 0):
                    try:
                        # Get environment state
                        env_core = self.env.core_env if hasattr(self.env, 'core_env') else self.env
                        
                        if hasattr(env_core, 'nodes') and len(env_core.nodes) > 0:
                            # Create AoI heatmap
                            aoi_fig = self._create_aoi_heatmap(env_core)
                            if aoi_fig is not None:
                                self.logger.record('heatmaps/aoi_spatial', 
                                                   self._fig_to_image(aoi_fig), 
                                                   exclude="stdout")
                                plt.close(aoi_fig)
                            
                            # Create buffer fill heatmap
                            buffer_fig = self._create_buffer_heatmap(env_core)
                            if buffer_fig is not None:
                                self.logger.record('heatmaps/buffer_fill_spatial', 
                                                   self._fig_to_image(buffer_fig),
                                                   exclude="stdout")
                                plt.close(buffer_fig)
                    except Exception as e:
                        if self.verbose > 0:
                            print(f"Warning: Could not create heatmap: {e}")
                
                # Maintain buffer
                if len(self.episode_info_buffer) > 100:
                    self.episode_info_buffer.pop(0)
        
        return True
    
    def _create_aoi_heatmap(self, env):
        """Create 2D heatmap of Age of Information across the network"""
        try:
            # Extract node positions and AoI values
            positions = np.array([node.pos[:2] for node in env.nodes])  # X, Y only
            aoi_values = []
            
            for node in env.nodes:
                if len(node.buffer) > 0:
                    # AoI = age of oldest packet
                    oldest_age = env.step_count - node.buffer[0]
                    aoi_values.append(oldest_age)
                else:
                    aoi_values.append(0)  # No data = no AoI
            
            aoi_values = np.array(aoi_values)
            
            # Create figure
            fig, ax = plt.subplots(figsize=(10, 8))
            
            # Create scatter plot with color based on AoI
            scatter = ax.scatter(positions[:, 0], positions[:, 1], 
                                c=aoi_values, 
                                s=200,  # Size of markers
                                cmap='YlOrRd',  # Yellow to Red
                                alpha=0.8,
                                edgecolors='black',
                                linewidths=1.5)
            
            # Add colorbar
            cbar = plt.colorbar(scatter, ax=ax)
            cbar.set_label('Age of Information (timesteps)', fontsize=12)
            
            # Add drone positions
            if hasattr(env, 'drones'):
                drone_positions = np.array([d.pos[:2] for d in env.drones if d.alive])
                if len(drone_positions) > 0:
                    ax.scatter(drone_positions[:, 0], drone_positions[:, 1],
                              marker='^', s=300, c='blue', 
                              edgecolors='white', linewidths=2,
                              label='UAVs', alpha=0.9)
            
            ax.set_xlabel('X Position (m)', fontsize=12)
            ax.set_ylabel('Y Position (m)', fontsize=12)
            ax.set_title(f'Age of Information Heatmap - Episode {self.episode_counter}', 
                        fontsize=14, fontweight='bold')
            ax.legend(loc='upper right')
            ax.grid(True, alpha=0.3)
            ax.set_xlim(0, env.bounds[0])
            ax.set_ylim(0, env.bounds[1])
            
            plt.tight_layout()
            return fig
            
        except Exception as e:
            if self.verbose > 0:
                print(f"Error creating AoI heatmap: {e}")
            return None
    
    def _create_buffer_heatmap(self, env):
        """Create 2D heatmap of buffer fill levels across the network"""
        try:
            positions = np.array([node.pos[:2] for node in env.nodes])
            buffer_fills = np.array([node.urgency for node in env.nodes])  # 0-1
            
            fig, ax = plt.subplots(figsize=(10, 8))
            
            # Color: green (empty) → yellow → red (full)
            scatter = ax.scatter(positions[:, 0], positions[:, 1],
                                c=buffer_fills * 100,  # Convert to percentage
                                s=200,
                                cmap='RdYlGn_r',  # Reverse: Green=good, Red=bad
                                alpha=0.8,
                                vmin=0, vmax=100,
                                edgecolors='black',
                                linewidths=1.5)
            
            cbar = plt.colorbar(scatter, ax=ax)
            cbar.set_label('Buffer Fill (%)', fontsize=12)
            
            # Mark critical nodes (>80% full)
            critical_mask = buffer_fills > 0.8
            if np.any(critical_mask):
                ax.scatter(positions[critical_mask, 0], positions[critical_mask, 1],
                          marker='x', s=400, c='red', linewidths=3,
                          label='Critical (>80%)', zorder=10)
            
            # Add drones
            if hasattr(env, 'drones'):
                drone_positions = np.array([d.pos[:2] for d in env.drones if d.alive])
                if len(drone_positions) > 0:
                    ax.scatter(drone_positions[:, 0], drone_positions[:, 1],
                              marker='^', s=300, c='blue',
                              edgecolors='white', linewidths=2,
                              label='UAVs', alpha=0.9)
            
            ax.set_xlabel('X Position (m)', fontsize=12)
            ax.set_ylabel('Y Position (m)', fontsize=12)
            ax.set_title(f'Buffer Fill Heatmap - Episode {self.episode_counter}',
                        fontsize=14, fontweight='bold')
            ax.legend(loc='upper right')
            ax.grid(True, alpha=0.3)
            ax.set_xlim(0, env.bounds[0])
            ax.set_ylim(0, env.bounds[1])
            
            plt.tight_layout()
            return fig
            
        except Exception as e:
            if self.verbose > 0:
                print(f"Error creating buffer heatmap: {e}")
            return None
    
    def _fig_to_image(self, fig):
        """Convert matplotlib figure to image tensor for TensorBoard"""
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=100, bbox_inches='tight')
        buf.seek(0)
        img = Image.open(buf)
        img_array = np.array(img)
        buf.close()
        
        # Convert to format expected by TensorBoard (H, W, C)
        if len(img_array.shape) == 2:  # Grayscale
            img_array = np.expand_dims(img_array, axis=-1)
        
        # TensorBoard expects (H, W, C) format, transpose if needed
        if img_array.shape[0] == 3 or img_array.shape[0] == 4:
            img_array = np.transpose(img_array, (1, 2, 0))
        
        return img_array


# Quick usage example
if __name__ == "__main__":
    print("""
Enhanced Metrics Callback Usage:
---------------------------------

from enhanced_metrics_callback import EnhancedMetricsCallback

# In your training script:
env = VectorizedMarlAdapter(env_kwargs)

# Create callback with heatmap logging
metrics_callback = EnhancedMetricsCallback(
    env=env,
    log_heatmaps=True,  # Enable spatial heatmaps
    heatmap_freq=100,   # Log every 100 episodes
    verbose=1
)

# Use in training
model.learn(
    total_timesteps=5_000_000,
    callback=[checkpoint_callback, metrics_callback],
    progress_bar=True
)

# View in TensorBoard:
# tensorboard --logdir models/your_log_dir/tb_logs

# You'll see:
# - paper/* : IL, CR, AoI, PDR
# - energy/* : Consumption, efficiency
# - communication/* : Success rates
# - heatmaps/* : Spatial visualizations (images)
# - trends/* : Moving averages
""")
