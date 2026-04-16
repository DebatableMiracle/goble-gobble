# V5 Training Quick Start Guide

## 🎯 Overview

V5 training scripts with comprehensive logging and spatial visualization:
- **MAPPO** (Multi-Agent PPO) - Best for coordination
- **SAC** (Soft Actor-Critic) - Sample efficient
- **TD3** (Twin Delayed DDPG) - Stable off-policy
- **DDPG** (Deep Deterministic Policy Gradient) - Classic off-policy

## 📊 TensorBoard Metrics Logged

### Paper Metrics
- `paper/IL_total` - Total information loss
- `paper/IL_rate_percent` - IL as percentage  
- `paper/collection_rate` - Packet collection rate
- `paper/packet_delivery_ratio` - PDR percentage
- `paper/avg_aoi` - Average Age of Information
- `paper/episode_steps` - Episode length

### Energy Metrics (V5 Physics)
- `energy/total_consumed_joules` - Total energy used
- `energy/avg_remaining_percent` - Battery level
- `energy/drones_alive` - Drones still operational
- `energy/energy_efficiency_j_per_packet` - J per collected packet

### Communication Metrics (V5 Physics)
- `communication/success_rate_percent` - Message delivery rate

### Buffer Metrics
- `buffer/avg_fill_percent` - Average buffer occupancy
- `buffer/critical_nodes_count` - Nodes >80% full
- `buffer/overflow_rate_percent` - Overflow percentage

### Spatial Heatmaps (Images in TensorBoard)
- `heatmaps/aoi_spatial` - 2D AoI distribution across network
- `heatmaps/buffer_fill_spatial` - 2D buffer fill levels

### Temporal Trends (Rolling Averages)
- `trends/aoi_ma100` - AoI moving average (100 episodes)
- `trends/il_ma100` - IL moving average
- `trends/cr_ma100` - CR moving average
- `trends/energy_ma100` - Energy moving average

## 🚀 Quick Start Commands

###Full V5 (Attention + Physics)
```bash
python sac_v5.py --attention true --physics true --comm true --energy true \\
    --drones 5 --nodes 30 --timesteps 500000 \\
    --heatmaps true --heatmap-freq 100
```

### V4 Mode (k-NN + Physics)
```bash
python mappo_v5.py --attention false --physics true --comm true --energy true \\
    --drones 5 --nodes 30 --timesteps 5000000
```

### V3 Mode (k-NN, No Physics)
```bash
python mappo_v5.py --attention false --physics false \\
    --drones 5 --nodes 30 --timesteps 2000000
```

### Scalability Test
```bash
python mappo_v5.py --attention true --physics true \\
    --drones 15 --nodes 100 --bounds 1000 1000 400 \\
    --timesteps 10000000
```

### Ablation Studies

**Attention Only** (no physics):
```bash
python mappo_v5.py --attention true --physics false \\
    --drones 5 --nodes 30 --timesteps 3000000 \\
    --log-dir models/ablation/attention_only
```

**Physics Only** (no attention):
```bash
python mappo_v5.py --attention false --physics true --comm true --energy true \\
    --drones 5 --nodes 30 --timesteps 5000000 \\
    --log-dir models/ablation/physics_only
```

**Communication Only**:
```bash
python mappo_v5.py --attention false --physics true --comm true --energy false \\
    --drones 5 --nodes 30 --timesteps 5000000 \\
    --log-dir models/ablation/comm_only
```

**Energy Only**:
```bash
python mappo_v5.py --attention false --physics true --comm false --energy true \\
    --drones 5 --nodes 30 --timesteps 5000000 \\
    --log-dir models/ablation/energy_only
```

## 📈 Viewing Results in TensorBoard

```bash
# View all experiments
tensorboard --logdir models/

# View specific experiment
tensorboard --logdir models/mappo_v5/tb_logs

# Compare ablations
tensorboard --logdir models/ablation
```

**Navigate to**: http://localhost:6006

**Key Views**:
1. **SCALARS** → `paper/*` for main metrics
2. **SCALARS** → `trends/*` for smoothed curves
3. **IMAGES** → `heatmaps/*` for spatial visualization

## 🔍 Understanding Heatmaps

### AoI Heatmap (`heatmaps/aoi_spatial`)
- **Yellow**: Fresh data (low AoI)
- **Red**: Stale data (high AoI)
- **Blue triangles**: UAV positions
- Shows which IoT nodes need urgent attention

### Buffer Fill Heatmap (`heatmaps/buffer_fill_spatial`)
- **Green**: Empty buffers (< 30%)
- **Yellow**: Moderate (30-70%)
- **Red**: Critical (>70%)
- **Red X**: Overflow risk (>80%)
- **Blue triangles**: UAV positions

## 🎛️ All Arguments

```bash
python mappo_v5.py \\
    # Environment
    --drones 5 --nodes 30 \\
    --bounds 500 500 200 \\
    --max-steps 500 \\
    
    # Physics
    --physics true \\
    --comm true \\
    --energy true \\
    
    # Attention
    --attention true \\
    --max-agents 50 \\
    --max-nodes 200 \\
    
    # Training
    --timesteps 5000000 \\
    --seed 42 \\
   
    # Logging
    --log-dir models/mappo_v5 \\
    --save-freq 50000 \\
    --log-freq 1 \\
    --tb-log true \\
    --heatmaps true \\
    --heatmap-freq 100
```

## 📋 Experiment Matrix for Paper

| Config | Attention | Physics | Comm | Energy | Purpose |
|--------|-----------|---------|------|--------|---------|
| **V3** | false | false | false | false | Baseline |
| **V4** | false | true | true | true | Physics only |
| **V5-Full** | true | true | true | true | **Complete** |
| Abl-Att | true | false | false | false | Attention-only |
| Abl-Phy | false | true | true | true | Physics-only |
| Abl-Comm | false | true | true | false | Comm-only |
| Abl-Energy | false | true | false | true | Energy-only |

## 🔧 Tips

1. **Heatmap frequency**: Set `--heatmap-freq 50` for more frequent updates (more images, slower)
2. **Checkpoint frequency**: Adjust `--save-freq 25000` to save more often
3. **Disable heatmaps**: Use `--heatmaps false` if training is slow
4. **GPU usage**: Automatically detected for SAC, TD3, DDPG

## 📝 Next Steps

1. Run full experiment matrix
2. Monitor TensorBoard for convergence
3. Export heatmap images for paper figures
4. Analyze scalability (5 → 15 → 25 drones)
