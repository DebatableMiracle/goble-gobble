# V5 Training - Complete Argument Reference

## 🎯 All Available Arguments

### Core Environment Arguments
```bash
--drones 5              # Number of UAVs
--nodes 30              # Number of IoT nodes
--bounds 500 500 200    # Environment size (W H D)
--max-steps 500         # Max steps per episode
--seed 42               # Random seed
```

### Physics Control (V5)
```bash
--physics true          # Master physics switch
--comm true             # Communication physics (Rayleigh fading)
--energy true           # Energy physics (rotary-wing UAV model)
```

### Attention Mechanism (V5)
```bash
--attention true        # Use attention (dict obs) vs k-NN (flat obs)
--max-agents 50         # Max agents for padding (if attention)
--max-nodes 200         # Max nodes for padding (if attention)
```

### Training Configuration
```bash
--timesteps 5000000     # Total training timesteps
--log-dir models/my_exp # Where to save models
```

### Logging & Monitoring
```bash
--tb-log true           # Enable TensorBoard logging
--tb-name "exp1"        # Custom TensorBoard experiment name
--save-freq 50000       # Save checkpoint every N steps
--log-freq 1            # Log metrics every N episodes
--verbose 1             # Verbosity: 0=silent, 1=info, 2=debug
--progress-bar true     # Show training progress bar
```

### Spatial Visualization
```bash
--heatmaps true         # Enable spatial heatmap logging
--heatmap-freq 100      # Log heatmaps every N episodes
```

### Advanced
```bash
--device auto           # Device: 'auto', 'cuda', or 'cpu'
```

## 📋 Complete Example Commands

### Maximum Logging (for analysis)
```bash
python mappo_v5.py \
  --attention true --physics true --comm true --energy true \
  --drones 5 --nodes 30 --timesteps 500000 \
  --log-dir models/full_analysis \
  --tb-name "v5_full_physics_attention" \
  --heatmaps true --heatmap-freq 50 \
  --save-freq 25000 \
  --verbose 2
```

### Minimal Logging (for speed)
```bash
python mappo_v5.py \
  --attention true --physics true \
  --drones 5 --nodes 30 --timesteps 500000 \
  --log-dir models/quick_run \
  --heatmaps false \
  --save-freq 100000 \
  --verbose 0 \
  --progress-bar false
```

### Production Paper Run
```bash
python mappo_v5.py \
  --attention true --physics true --comm true --energy true \
  --drones 5 --nodes 30 --timesteps 5000000 \
  --log-dir models/paper/mappo_v5_full \
  --tb-name "MAPPO_V5_Full_5M" \
  --heatmaps true --heatmap-freq 100 \
  --save-freq 50000 \
  --seed 42
```

### Ablation With Custom Names
```bash
# Each gets unique TensorBoard name
python mappo_v5.py --attention true --physics false --timesteps 3000000 \
  --log-dir models/ablation --tb-name "Attention_Only"

python mappo_v5.py --attention false --physics true --timesteps 5000000 \
  --log-dir models/ablation --tb-name "Physics_Only"

python mappo_v5.py --attention true --physics true --timesteps 5000000 \
  --log-dir models/ablation --tb-name "Full_V5"

# Then view all in one TensorBoard:
tensorboard --logdir models/ablation
```

### Algorithm Comparison (Same Config)
```bash
COMMON="--attention true --physics true --drones 5 --nodes 30 --timesteps 5000000 --tb-name"

python mappo_v5.py $COMMON "MAPPO_Full" --log-dir models/comparison
python sac_v5.py   $COMMON "SAC_Full"   --log-dir models/comparison
python td3_v5.py   $COMMON "TD3_Full"   --log-dir models/comparison
python ddpg_v5.py  $COMMON "DDPG_Full"  --log-dir models/comparison

# Compare:
tensorboard --logdir models/comparison
```

### Scalability Study With Organized Names
```bash
python mappo_v5.py --attention true --physics true \
  --drones 3 --nodes 10 --timesteps 3000000 \
  --tb-name "Scale_3x10" --log-dir models/scalability

python mappo_v5.py --attention true --physics true \
  --drones 10 --nodes 50 --timesteps 7000000 \
  --tb-name "Scale_10x50" --log-dir models/scalability

python mappo_v5.py --attention true --physics true \
  --drones 15 --nodes 100 --timesteps 10000000 \
  --tb-name "Scale_15x100" --log-dir models/scalability

tensorboard --logdir models/scalability
```

### Debug Mode (Very Verbose)
```bash
python mappo_v5.py \
  --attention true --physics false \
  --drones 3 --nodes 10 --timesteps 10000 \
  --verbose 2 \
  --log-dir models/debug \
  --save-freq 1000 \
  --heatmap-freq 10
```

### CPU Only (No GPU)
```bash
python mappo_v5.py \
  --attention true --physics true \
  --drones 5 --nodes 30 --timesteps 100000 \
  --device cpu \
  --log-dir models/cpu_test
```

### Background Run (No Progress Bar)
```bash
nohup python mappo_v5.py \
  --attention true --physics true \
  --drones 5 --nodes 30 --timesteps 5000000 \
  --progress-bar false \
  --verbose 0 \
  --log-dir models/background \
  > training.log 2>&1 &

# Monitor:
tail -f training.log
```

## 🎨 TensorBoard Organization Best Practices

### By Feature (Ablation)
```bash
# All experiments in one directory, differentiated by tb-name
LOGDIR="models/ablation"

python mappo_v5.py --attention false --physics false --tb-name "V3_Baseline" --log-dir $LOGDIR --timesteps 2000000
python mappo_v5.py --attention false --physics true --tb-name "V4_Physics" --log-dir $LOGDIR --timesteps 5000000
python mappo_v5.py --attention true --physics true --tb-name "V5_Full" --log-dir $LOGDIR --timesteps 5000000

tensorboard --logdir $LOGDIR
```

### By Algorithm
```bash
# Separate directories per algorithm
python mappo_v5.py --attention true --timesteps 5000000 --log-dir models/mappo --tb-name "Exp1"
python sac_v5.py --attention true --timesteps 5000000 --log-dir models/sac --tb-name "Exp1"

# Compare specific experiments
tensorboard --logdir models/
```

### By Date/Version
```bash
DATE=$(date +%Y%m%d)
python mappo_v5.py --attention true --physics true --timesteps 5000000 \
  --tb-name "Run_${DATE}_v1" --log-dir models/experiments
```

## 📊 Argument Impact on Performance

| Argument | Impact | Recommendation |
|----------|--------|----------------|
| `--heatmaps true` | +5-10% training time | Use for analysis, disable for speed |
| `--heatmap-freq 50` | +10-15% overhead | Use 100+ for production |
| `--save-freq 25000` | Minimal | Lower for important runs |
| `--verbose 2` | +2-5% overhead | Use for debugging only |
| `--progress-bar false` | -1% time (cleaner logs) | Good for background jobs |
| `--device cuda` | 5-10x faster | Always use if available |

## 🔍 Finding Your Logs

### TensorBoard Structure
```
models/
└── mappo_v5/
    ├── tb_logs/
    │   ├── PPO_1/           # Default (no --tb-name)
    │   ├── my_experiment/   # Custom (--tb-name "my_experiment")
    │   └── ...
    ├── mappo_v5_*.zip       # Checkpoints
    └── mappo_v5_final_*.zip # Final model
```

### View Specific Experiment
```bash
tensorboard --logdir models/mappo_v5/tb_logs/my_experiment
```

### Compare Multiple
```bash
tensorboard --logdir models/  # All experiments
```

## ✅ Recommended Configurations

### For Paper Results (High Quality)
```bash
--timesteps 5000000 \
--save-freq 50000 \
--heatmaps true \
--heatmap-freq 100 \
--verbose 1 \
--seed 42
```

### For Quick Testing
```bash
--timesteps 100000 \
--save-freq 100000 \
--heatmaps false \
--verbose 0 \
--progress-bar true
```

### For Overnight Runs
```bash
--timesteps 10000000 \
--save-freq 50000 \
--heatmaps true \
--heatmap-freq 200 \
--verbose 1 \
--progress-bar false
```
