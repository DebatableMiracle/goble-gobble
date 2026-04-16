# Overnight Experiment Runner - Usage Guide

## 🚀 Quick Start

### Run All Experiments (Overnight)
```bash
cd src/rl/decentralized_env

# Option 1: Run in terminal (keeps terminal open)
./run_overnight_experiments.sh

# Option 2: Run in background (terminal-free)
nohup ./run_overnight_experiments.sh > overnight_run.log 2>&1 &

# Option 3: Run in tmux/screen (recommended for SSH)
tmux new -s experiments
./run_overnight_experiments.sh
# Press Ctrl+B then D to detach
# Reattach with: tmux attach -t experiments
```

### Monitor Progress
```bash
# Watch master log in real-time
tail -f experiment_logs/master_*.log

# Check summary
cat experiment_logs/summary_*.txt

# Monitor specific experiment
tail -f experiment_logs/v5_full_*.log

# Check GPU usage
watch -n 1 nvidia-smi
```

## 📋 What Gets Run

### Set 1: Core Ablation (MAPPO, ~30 hours)
| Experiment | Attention | Physics | Timesteps | Purpose |
|------------|-----------|---------|-----------|---------|
| v3_baseline | ❌ | ❌ | 2M | Baseline |
| v4_physics_only | ❌ | ✅ | 5M | Physics contribution |
| **v5_full** | ✅ | ✅ | 5M | **Full V5** |
| abl_attention_only | ✅ | ❌ | 3M | Attention contribution |
| abl_comm_only | ❌ | Comm only | 4M | Communication physics |
| abl_energy_only | ❌ | Energy only | 4M | Energy physics |

### Set 2: Algorithm Comparison (~18 hours)
- SAC with full V5 (5M steps)
- TD3 with full V5 (5M steps)
- DDPG with full V5 (5M steps)

### Set 3: Scalability (~24 hours)
- Small: 3 drones, 10 nodes (3M steps)
- Medium: 10 drones, 50 nodes (7M steps)
- Large: 15 drones, 100 nodes (10M steps)

**Total: ~72 hours (3 days)** on GPU

## 🛠️ Customization

### Edit Experiment List
```bash
nano run_overnight_experiments.sh

# Add your own experiment:
run_experiment "my_exp" "mappo" "true" "true" "true" "true" 5000000 5 30
#               ^name    ^algo   ^att   ^phy   ^comm  ^ener  ^steps  ^drones ^nodes
```

### Quick Test (Single Experiment)
```bash
# Test with shorter run
./run_overnight_experiments.sh

# Or manually run one:
python mappo_v5.py --attention true --physics true --timesteps 100000 --log-dir models/test
```

### Run Only Specific Sets

Edit the script and comment out unwanted sections:
```bash
# Comment out Set 2 if you only want ablations
# log_section "SET 2: Algorithm Comparison..."
# run_experiment "sac_v5_full" ...
# ...
```

## 📊 Output Organization

```
src/rl/decentralized_env/
├── experiment_logs/
│   ├── master_20260124_163000.log       # Main log
│   ├── summary_20260124_163000.txt      # Success/failure summary
│   ├── checkpoints_20260124_163000.txt  # Model save locations
│   ├── v3_baseline_20260124_163000.log  # Per-experiment logs
│   ├── v5_full_20260124_163000.log
│   └── ...
└── models/
    ├── mappo_v5/
    │   ├── v3_baseline/
    │   │   ├── tb_logs/                 # TensorBoard
    │   │   ├── mappo_v5_*.zip           # Checkpoints
    │   │   └── mappo_v5_final_*.zip     # Final model
    │   ├── v5_full/
    │   └── ...
    ├── sac_v5/
    ├── td3_v5/
    └── ddpg_v5/
```

## 🔍 Monitoring & Debugging

### Real-time Monitoring
```bash
# Terminal 1: Watch progress
tail -f experiment_logs/master_*.log

# Terminal 2: Monitor GPU
watch -n 2 nvidia-smi

# Terminal 3: Check TensorBoard
tensorboard --logdir models/
```

### Check If Running
```bash
# Find process
ps aux | grep run_overnight_experiments

# Or
ps aux | grep python.*mappo_v5

# Kill if needed
pkill -f run_overnight_experiments
```

### Resume After Failure
The script continues running even if one experiment fails. Check the summary:
```bash
cat experiment_logs/summary_*.txt
```

Manually re-run failed experiments:
```bash
python mappo_v5.py --attention true --physics true \\
    --timesteps 5000000 --log-dir models/mappo_v5/v5_full_retry
```

## ⚡ Performance Tips

### 1. GPU Optimization
```bash
# Check GPU is being used
nvidia-smi

# Set GPU visibility (if multiple GPUs)
CUDA_VISIBLE_DEVICES=0 ./run_overnight_experiments.sh
```

### 2. Speed Up Testing
Reduce timesteps for quick validation:
```bash
# Edit script, change:
5000000 → 500000  # 10x faster for testing
```

### 3. Reduce Heatmap Overhead
```bash
# In script, add to run_experiment:
--heatmaps false  # Disable spatial heatmaps (5-10% faster)
--heatmap-freq 500  # Less frequent heatmaps
```

### 4. Parallel Experiments (if multi-GPU)
```bash
# Terminal 1 (GPU 0)
CUDA_VISIBLE_DEVICES=0 python mappo_v5.py --attention true --physics true --timesteps 5000000

# Terminal 2 (GPU 1)
CUDA_VISIBLE_DEVICES=1 python sac_v5.py --attention true --physics true --timesteps 5000000
```

## 📧 Notifications (Optional)

### Email When Done
Uncomment in script:
```bash
# At end of run_overnight_experiments.sh
echo "Experiments complete!" | mail -s "V5 Done" your@email.com
```

### Desktop Notification
```bash
# Install notify-send
sudo apt install libnotify-bin

# Add to script:
notify-send "V5 Experiments" "All done! Check results."
```

## 🎯 Expected Results

### Training Times (RTX 3050 4GB)
- MAPPO (5M steps): ~6 hours
- SAC (5M steps): ~5 hours
- TD3 (5M steps): ~5 hours
- DDPG (5M steps): ~5 hours

### Performance Expectations
| Config | Collection Rate | IL Rate | Notes |
|--------|----------------|---------|-------|
| V3 Baseline | 75-80% | 10-15% | Fast to train |
| V4 Physics | 80-85% | 8-12% | More realistic |
| **V5 Full** | **85-90%** | **5-8%** | Best performance |
| Attention Only | 78-83% | 9-13% | Sample efficient |

## 🐛 Troubleshooting

### "Command not found"
```bash
chmod +x run_overnight_experiments.sh
```

### "Module not found"
```bash
# Ensure in correct directory
cd src/rl/decentralized_env
pwd  # Should end in .../MARL-mark-I/src/rl/decentralized_env
```

### Out of Memory
```bash
# Reduce batch size in scripts
# Or reduce number of drones/nodes
./run_overnight_experiments.sh  # Edit to use less drones
```

### Experiments Too Long
```bash
# Reduce timesteps
# Edit script: 5000000 → 2000000 (60% faster)
```

## 📈 Analyzing Results

After completion:
```bash
# View all experiments in TensorBoard
tensorboard --logdir models/

# Compare specific configs
tensorboard --logdir models/mappo_v5

# Generate comparison plots
python analyze_results.py  # (create this for your paper)
```

## 🎓 For Your Paper

The script runs the complete experimental matrix needed for:
1. **Ablation study** (Table II in paper)
2. **Algorithm comparison** (Table III)
3. **Scalability analysis** (Figure 4-5)

All results auto-logged to TensorBoard for easy export!
