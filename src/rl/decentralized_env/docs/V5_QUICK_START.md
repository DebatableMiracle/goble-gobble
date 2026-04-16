# V5 Training Quick Reference

## ✅ WORKING Commands (Copy-Paste Ready!)

**Navigate to directory first:**
```bash
cd /home/anubhav/development/MARL-mark-I/src/rl/decentralized_env
conda activate marl
```

### Quick Test (30 seconds)
```bash
python mappo_v5.py --attention true --physics false --drones 3 --nodes 10 --timesteps 5000
```

### Full V5 (Attention + Physics) - 500K steps
```bash
python mappo_v5.py --attention true --physics true --comm true --energy true --drones 5 --nodes 30 --timesteps 500000 --heatmaps true
```

### V4 Mode (No Attention)
```bash
python mappo_v5.py --attention false --physics true --comm true --energy true --drones 5 --nodes 30 --timesteps 500000
```

### V3 Mode (No Physics, No Attention)
```bash
python mappo_v5.py --attention false --physics false --drones 5 --nodes 30 --timesteps 200000
```

### Different Algorithms
```bash
# SAC
python sac_v5.py --attention true --physics true --drones 5 --nodes 30 --timesteps 500000

# TD3
python td3_v5.py --attention true --physics true --drones 5 --nodes 30 --timesteps 500000

# DDPG  
python ddpg_v5.py --attention true --physics true --drones 5 --nodes 30 --timesteps 500000
```

### Ablation Studies
```bash
# Attention only
python mappo_v5.py --attention true --physics false --drones 5 --nodes 30 --timesteps 300000 --log-dir models/ablation/attention_only

# Communication only
python mappo_v5.py --attention false --physics true --comm true --energy false --drones 5 --nodes 30 --timesteps 400000 --log-dir models/ablation/comm_only

# Energy only
python mappo_v5.py --attention false --physics true --comm false --energy true --drones 5 --nodes 30 --timesteps 400000 --log-dir models/ablation/energy_only
```

### Scalability Tests
```bash
# Small (3 drones)
python mappo_v5.py --attention true --physics true --drones 3 --nodes 10 --timesteps 300000

# Medium (10 drones)
python mappo_v5.py --attention true --physics true --drones 10 --nodes 50 --timesteps 700000

# Large (15 drones)
python mappo_v5.py --attention true --physics true --drones 15 --nodes 100 --timesteps 1000000
```

## 🎯 Alternative: Use Wrapper Script

```bash
# Instead of activating conda manually, use the wrapper:
./train_v5.sh mappo --attention true --physics true --timesteps 500000
./train_v5.sh sac --attention true --physics true --timesteps 500000
./train_v5.sh td3 --attention false --physics true --timesteps 500000
```

## 📊 Monitor Training

```bash
# In another terminal
tensorboard --logdir models/

# Or monitor specific algorithm
tensorboard --logdir models/mappo_v5/tb_logs
```

Navigate to: http://localhost:6006

## 🔧 Troubleshooting

### "ModuleNotFoundError: No module named 'stable_baselines3'"
```bash
conda activate marl
# If still doesn't work:
pip install stable-baselines3 gymnasium numpy torch matplotlib pillow
```

### "Exception: Unrecognized type of observation"
This has been fixed! Make sure you're using the latest `mappo_v5.py`.

### Commands not working when copy-pasted
- **Don't use backslash** `\` for line continuation
- Use the **single-line commands** above
- Make sure you're in the right directory: `cd src/rl/decentralized_env`

### Check if training is working
```bash
# Should see progress bar advancing
python mappo_v5.py --attention true --physics false --drones 3 --nodes 10 --timesteps 10000

# You should see:
# ✓ Environment initialized
# ✓ MAPPO Model initialized  
# Logging to models/...
# Progress bar with it/s metric
```

## ⏱️ Expected Training Times (RTX 3050)

| Config | Timesteps | Time | Notes |
|--------|-----------|------|-------|
| Quick test | 10K | 30s | Verify it works |
| Short run | 100K | 5min | Debug/test |
| Standard | 500K | 30min | Quick results |
| Full run | 2M | 2h | V3 baseline |
| Physics run | 5M | 6h | V4/V5 full |

## 🚀 Overnight Batch Experiments

```bash
# Edit and customize if needed
nano run_overnight_experiments.sh

# Run all experiments (3 days)
nohup ./run_overnight_experiments.sh > overnight.log 2>&1 &

# Monitor progress
tail -f experiment_logs/master_*.log
```

## 📝 Common Parameter Combinations

**For paper Table II (Ablation Study):**
```bash
# V3 Baseline
python mappo_v5.py --attention false --physics false --timesteps 2000000 --log-dir models/paper/v3_baseline

# V4 Physics
python mappo_v5.py --attention false --physics true --timesteps 5000000 --log-dir models/paper/v4_physics

# V5 Full
python mappo_v5.py --attention true --physics true --timesteps 5000000 --log-dir models/paper/v5_full

# Attention Only
python mappo_v5.py --attention true --physics false --timesteps 3000000 --log-dir models/paper/attention_only
```

**For paper Table III (Algorithm Comparison):**
```bash
python mappo_v5.py --attention true --physics true --timesteps 5000000 --log-dir models/paper/mappo
python sac_v5.py --attention true --physics true --timesteps 5000000 --log-dir models/paper/sac
python td3_v5.py --attention true --physics true --timesteps 5000000 --log-dir models/paper/td3
python ddpg_v5.py --attention true --physics true --timesteps 5000000 --log-dir models/paper/ddpg
```

**For paper Figure 4-5 (Scalability):**
```bash
python mappo_v5.py --attention true --physics true --drones 3 --nodes 10 --timesteps 3000000 --log-dir models/scalability/3x10
python mappo_v5.py --attention true --physics true --drones 5 --nodes 30 --timesteps 5000000 --log-dir models/scalability/5x30
python mappo_v5.py --attention true --physics true --drones 10 --nodes 50 --timesteps 7000000 --log-dir models/scalability/10x50
python mappo_v5.py --attention true --physics true --drones 15 --nodes 100 --timesteps 10000000 --log-dir models/scalability/15x100
```

## ✅ Verification Checklist

Before long runs, verify:
- [ ] `conda activate marl` works
- [ ] `cd src/rl/decentralized_env` done
- [ ] Quick test runs: `python mappo_v5.py --attention true --physics false --timesteps 5000`
- [ ] TensorBoard accessible: `tensorboard --logdir models/`
- [ ] GPU detected: `nvidia-smi` shows your GPU

Then start your full experiments! 🚀
