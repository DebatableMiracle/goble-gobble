# V6 Mobile IoT Environment - Training Guide

**Quick Start**: Multi-Agent UAV Coordination for Mobile IoT Data Collection

---

## 📋 Table of Contents

1. [Quick Start](#quick-start)
2. [Environment Configuration](#environment-configuration)
3. [Training Scripts](#training-scripts)
4. [Complete Examples](#complete-examples)
5. [Experimental Workflows](#experimental-workflows)
6. [TensorBoard Visualization](#tensorboard-visualization)
7. [Troubleshooting](#troubleshooting)

---

## Quick Start

### Install Dependencies

```bash
conda activate marl
cd /path/to/MARL-mark-I/src/rl/decentralized_env
```

### Run Your First Experiment

```bash
# 100k step quick validation with mobile Gauss-Markov
python v6/sac_v6.py \
  --node-mobility true \
  --timesteps 100000 \
  --log-dir test_run \
  --tb-name sac_mobile_test
```

### View Results

```bash
tensorboard --logdir test_run/tb_logs
# Open browser: http://localhost:6006
```

---

## Environment Configuration

### Core Arguments (All Scripts)

| Argument | Options | Default | Description |
|----------|---------|---------|-------------|
| `--drones` | int | 5 | Number of UAV agents |
| `--nodes` | int | 30 | Number of IoT sensor nodes |
| `--max-steps` | int | 500 | Episode length |
| `--seed` | int | 42 | Random seed for reproducibility |

### Physics Models

| Argument | Options | Default | Description |
|----------|---------|---------|-------------|
| `--comms` | `sinr`, `base` | `base` | Communication model |
| `--energy` | `rotary`, `base` | `base` | Energy consumption model |

**Communication Models**:
- `base`: Deterministic (100% success within range) - Fast, for learning
- `sinr`: Rayleigh fading + path loss - Realistic, harder

**Energy Models**:
- `base`: Simple linear model - Fast
- `rotary`: Zeng et al. 2019 rotary-wing UAV model - Realistic

### Mobility Configuration

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--node-mobility` | bool | `false` | Enable mobile IoT nodes |
| `--mobility-model` | `gauss-markov`, `random-waypoint` | `gauss-markov` | Mobility model type |
| `--node-max-speed` | float | `2.0` | Maximum node velocity (m/s) |
| `--mobility-alpha` | float | `0.75` | Gauss-Markov memory coefficient |
| `--mobility-mean-speed` | float | `1.0` | Gauss-Markov target speed (m/s) |

**Mobility Models**:
- `gauss-markov`: Memory-based smooth motion (realistic) - **Recommended**
- `random-waypoint`: Memoryless baseline

**Alpha Parameter**:
- `0.0`: Random walk (memoryless)
- `0.5`: Moderate memory
- `0.75`: **Recommended** (realistic human/vehicle motion)
- `1.0`: Deterministic (constant velocity)

### Training Parameters

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--timesteps` | int | `100000` | Total training steps |
| `--log-dir` | str | `models/v6_experiments` | Base directory for models/logs |
| `--tb-name` | str | (auto) | TensorBoard experiment name |
| `--save-freq` | int | `50000` | Checkpoint save frequency |
| `--verbose` | int | `1` | Logging verbosity (0-2) |

**Note**: If `--tb-name` not specified, auto-generates: `{mobility}_{comms}_{energy}_{drones}x{nodes}`

---

## Training Scripts

All scripts located in `v6/` directory.

### 1. SAC (Soft Actor-Critic)

**Best For**: Sample efficiency, continuous control, exploration

```bash
python v6/sac_v6.py [arguments]
```

**Hyperparameters**:
- Learning rate: `3e-4`
- Buffer size: `100k`
- Batch size: `256`
- Entropy: Auto-tuned
- GPU: Automatic detection

**Training Time**: ~20-30 min (100k steps, 5 drones, 30 nodes)

### 2. MAPPO (Multi-Agent PPO)

**Best For**: Stable training, on-policy learning, multi-agent coordination

```bash
python v6/mappo_v6.py [arguments]
```

**Hyperparameters**:
- Learning rate: `3e-4`
- Rollout length: `2048`
- Batch size: `64 × N_drones`
- Epochs: `10`
- Device: CPU (optimized for small networks)

**Training Time**: ~15-20 min (100k steps)

### 3. TD3 (Twin Delayed DDPG)

**Best For**: Deterministic policies, stability

```bash
python v6/td3_v6.py [arguments]
```

**Hyperparameters**:
- Learning rate: `1e-3`
- Action noise: `σ=0.1`
- Policy delay: `2`
- Twin critics: Yes

**Training Time**: ~20-25 min (100k steps)

### 4. DDPG (Baseline)

**Best For**: Comparison baseline

```bash
python v6/ddpg_v6.py [arguments]
```

**Note**: Generally outperformed by TD3/SAC, included for ablation studies

---

## Complete Examples

### Example 1: Static Baseline (V4-equivalent)

```bash
python v6/sac_v6.py \
  --comms base \
  --energy base \
  --node-mobility false \
  --drones 5 \
  --nodes 30 \
  --timesteps 2000000 \
  --log-dir models/v6_baseline \
  --tb-name static_baseline_2M
```

**Purpose**: Control group for ablation study

---

### Example 2: Mobile Gauss-Markov (Simple Physics)

```bash
python v6/sac_v6.py \
  --comms base \
  --energy base \
  --node-mobility true \
  --mobility-model gauss-markov \
  --mobility-alpha 0.75 \
  --mobility-mean-speed 1.0 \
  --node-max-speed 2.0 \
  --timesteps 2000000 \
  --log-dir models/v6_mobile \
  --tb-name mobile_gm_2M
```

**Purpose**: Test pure mobility impact (no physics complexity)

---

### Example 3: Mobile Random Waypoint (Comparison)

```bash
python v6/sac_v6.py \
  --comms base \
  --energy base \
  --node-mobility true \
  --mobility-model random-waypoint \
  --timesteps 2000000 \
  --log-dir models/v6_mobile \
  --tb-name mobile_rwp_2M
```

**Purpose**: Compare Gauss-Markov vs Random Waypoint

---

### Example 4: Full Physics + Mobile (Hardest)

```bash
python v6/sac_v6.py \
  --comms sinr \
  --energy rotary \
  --node-mobility true \
  --mobility-model gauss-markov \
  --timesteps 5000000 \
  --log-dir models/v6_full_physics \
  --tb-name full_physics_mobile_5M
```

**Purpose**: Most realistic scenario (requires longer training)

**Expected**: ~2-3 hours on GPU

---

### Example 5: Large-Scale Network

```bash
python v6/mappo_v6.py \
  --drones 15 \
  --nodes 100 \
  --node-mobility true \
  --timesteps 5000000 \
  --log-dir models/v6_large_scale \
  --tb-name large_scale_15x100
```

**Purpose**: Test scalability

**Note**: Observation dims = 125 (adaptive k-nearest keeps it manageable)

---

### Example 6: Algorithm Comparison (Same Config)

Run all 4 algorithms on same configuration:

```bash
# Configuration variables
COMMS="base"
ENERGY="base"
MOBILITY="true"
MODEL="gauss-markov"
STEPS="1000000"
DIR="models/v6_algo_comparison"

# SAC
python v6/sac_v6.py --comms $COMMS --energy $ENERGY --node-mobility $MOBILITY \
  --mobility-model $MODEL --timesteps $STEPS --log-dir $DIR --tb-name algo_sac

# MAPPO
python v6/mappo_v6.py --comms $COMMS --energy $ENERGY --node-mobility $MOBILITY \
  --mobility-model $MODEL --timesteps $STEPS --log-dir $DIR --tb-name algo_mappo

# TD3
python v6/td3_v6.py --comms $COMMS --energy $ENERGY --node-mobility $MOBILITY \
  --mobility-model $MODEL --timesteps $STEPS --log-dir $DIR --tb-name algo_td3

# DDPG
python v6/ddpg_v6.py --comms $COMMS --energy $ENERGY --node-mobility $MOBILITY \
  --mobility-model $MODEL --timesteps $STEPS --log-dir $DIR --tb-name algo_ddpg
```

**Compare in TensorBoard**:
```bash
tensorboard --logdir models/v6_algo_comparison/tb_logs
```

---

## Experimental Workflows

### Full Ablation Study (8 Configurations)

For research paper, run all 8 fundamental configs:

```bash
#!/bin/bash
# save as: run_ablation_study.sh

ALGO="sac"  # or mappo, td3, ddpg
STEPS=2000000
DIR="models/v6_ablation"

# 1. Static Baseline
python v6/${ALGO}_v6.py --comms base --energy base --node-mobility false \
  --timesteps $STEPS --log-dir $DIR --tb-name ${ALGO}_static_base

# 2. Static + SINR Comms
python v6/${ALGO}_v6.py --comms sinr --energy base --node-mobility false \
  --timesteps $STEPS --log-dir $DIR --tb-name ${ALGO}_static_sinr

# 3. Static + Rotary Energy
python v6/${ALGO}_v6.py --comms base --energy rotary --node-mobility false \
  --timesteps $STEPS --log-dir $DIR --tb-name ${ALGO}_static_rotary

# 4. Static + Full Physics
python v6/${ALGO}_v6.py --comms sinr --energy rotary --node-mobility false \
  --timesteps $STEPS --log-dir $DIR --tb-name ${ALGO}_static_full

# 5. Mobile (Gauss-Markov) Baseline
python v6/${ALGO}_v6.py --comms base --energy base --node-mobility true \
  --timesteps $STEPS --log-dir $DIR --tb-name ${ALGO}_mobile_base

# 6. Mobile + SINR Comms
python v6/${ALGO}_v6.py --comms sinr --energy base --node-mobility true \
  --timesteps $STEPS --log-dir $DIR --tb-name ${ALGO}_mobile_sinr

# 7. Mobile + Rotary Energy
python v6/${ALGO}_v6.py --comms base --energy rotary --node-mobility true \
  --timesteps $STEPS --log-dir $DIR --tb-name ${ALGO}_mobile_rotary

# 8. Mobile + Full Physics (HARDEST)
python v6/${ALGO}_v6.py --comms sinr --energy rotary --node-mobility true \
  --timesteps $STEPS --log-dir $DIR --tb-name ${ALGO}_mobile_full
```

**Run**:
```bash
chmod +x run_ablation_study.sh
./run_ablation_study.sh
```

**Expected Total Time**: ~3-4 hours on GPU (for all 8 experiments)

---

### Quick Validation Workflow (100k steps)

For rapid prototyping/debugging:

```bash
# Quick test on static
python v6/sac_v6.py --node-mobility false --timesteps 100000 \
  --log-dir quick_tests --tb-name quick_static

# Quick test on mobile
python v6/sac_v6.py --node-mobility true --timesteps 100000 \
  --log-dir quick_tests --tb-name quick_mobile

# Compare
tensorboard --logdir quick_tests/tb_logs
```

**Time**: ~5-10 min each

---

## TensorBoard Visualization

### Launch TensorBoard

```bash
tensorboard --logdir models/v6_experiments/tb_logs
```

**Multi-run Comparison**:
```bash
tensorboard --logdir_spec \
  static:models/v6_baseline/tb_logs/static_baseline_2M,\
  mobile_gm:models/v6_mobile/tb_logs/mobile_gm_2M,\
  mobile_rwp:models/v6_mobile/tb_logs/mobile_rwp_2M
```

### Key Metrics to Monitor

#### Training Progress
- `rollout/ep_rew_mean`: Episode reward (↑ better)
- `train/explained_variance`: Value function quality (target: >0.7)
- `train/policy_entropy`: Exploration (should decrease over time)

#### Paper Metrics
- `paper/IL_total`: Information Loss (↓ better)
- `paper/IL_rate_percent`: IL as % of generated (↓ better)

#### Collection Performance
- `metrics/collection_rate`: Packets collected / generated (↑ better, target: >80%)
- `metrics/avg_aoi`: Age of Information (↓ better)
- `metrics/avg_energy_remaining`: Battery level (monitor for depletion)

#### V6 Mobility Metrics
- `mobility/avg_node_speed`: Observed node velocity (should ≈ mean_speed)
- `mobility/mobile_nodes_count`: Validation (should = n_nodes when mobile=true)

#### Physics Metrics (if enabled)
- `metrics/comm_success_rate`: SINR communication success (monitor for ~70-90%)

---

## Troubleshooting

### Issue: Training Not Learning

**Symptoms**: Reward flatlines, no improvement

**Solutions**:
1. **Check observation normalization**:
   ```bash
   # Verify in logs: obs_dim should be 125 (mobile) or 115 (static)
   ```

2. **Increase timesteps**: Mobile scenarios need longer
   ```bash
   --timesteps 2000000  # instead of 100000
   ```

3. **Simplify first**: Start with base physics
   ```bash
   --comms base --energy base
   ```

4. **Check mobility stats**: In TensorBoard, verify `mobility/avg_node_speed` is reasonable

---

### Issue: SINR Too Harsh (Low Comm Success)

**Symptoms**: `metrics/comm_success_rate` < 50%

**Solutions**:
1. Increase comm range:
   ```python
   # In code: env_kwargs['comm_range'] = 500.0  # instead of 300
   ```

2. Use base comms model:
   ```bash
   --comms base
   ```

---

### Issue: Drones Running Out of Energy

**Symptoms**: `metrics/avg_energy_remaining` → 0 early

**Solutions**:
1. Use base energy model:
   ```bash
   --energy base
   ``'

2. Increase max_steps:
   ```bash
   --max-steps 300  # instead of 500
   ```

3. Check if rotary model parameters need tuning

---

### Issue: Out of Memory (Large Networks)

**Symptoms**: CUDA OOM or system memory exhausted

**Solutions**:
1. **Reduce batch size** (for SAC/TD3):
   ```python
   # Edit script: batch_size=128  # instead of 256
   ```

2. **Use CPU for MAPPO**:
   ```bash
   # Already default for MAPPO
   ```

3. **Reduce buffer size**:
   ```python
   # Edit script: buffer_size=50_000  # instead of 100_000
   ```

---

### Issue: Need to Resume Training

**Load checkpoint**:
```python
from stable_baselines3 import SAC

model = SAC.load("models/v6_experiments/sac_test1/sac_v6_50000_steps.zip")
model.learn(total_timesteps=100000, reset_num_timesteps=False)  # Continue
```

---

## Saved Outputs

### File Structure

```
models/v6_experiments/
├── hparams_{tb_name}.json         # Hyperparameters (for reproduction)
├── tb_logs/
│   └── {tb_name}/                 # TensorBoard logs
│       └── events.out.tfevents.*
└── {tb_name}/                     # Model checkpoints
    ├── sac_v6_50000_steps.zip
    ├── sac_v6_100000_steps.zip
    └── sac_v6_final.zip
```

### Load Hyperparameters

```python
import json

with open("models/v6_experiments/hparams_sac_test1.json") as f:
    hparams = json.load(f)

print(f"Mobility: {hparams['node_mobility']}")
print(f"Model: {hparams['mobility_model']}")
print(f"Obs dim: {hparams['obs_dim']}")
```

---

## Best Practices

### 1. **Start Simple, Add Complexity**

```
Static + Base Physics (100k steps)
    ↓
Mobile + Base Physics (500k steps)
    ↓
Mobile + Full Physics (2M steps)
```

### 2. **Use Meaningful Experiment Names**

```bash
--tb-name mobile_gm_a075_5x30_2M  # mobility_model_alpha_drones×nodes_timesteps
```

### 3. **Save Hyperparameters**

Already automatic! Check `hparams_{tb_name}.json` after each run.

### 4. **Monitor Early**

```bash
# Start TensorBoard DURING training
tensorboard --logdir models/v6_experiments/tb_logs &
```

### 5. **Use Random Seeds**

```bash
--seed 42  # Reproducibility
--seed 100  # Different seed for variance estimation
```

---

## Research Paper Checklist

For publication, ensure:

- [ ] Run all 8 ablation configs
- [ ] 3+ random seeds per config (statistical significance)
- [ ] Save all hyperparameters (`hparams_*.json`)
- [ ] Plot learning curves (TensorBoard → export CSVs)
- [ ] Report final metrics (last 10 episodes average)
- [ ] Include `mobility/avg_node_speed` validation
- [ ] Compare Gauss-Markov vs Random Waypoint
- [ ] Visualize trajectories (future: add rendering)

---

## Additional Resources

- **Architecture**: See `v6/docs/ARCHITECTURE.md` for technical details
- **V4 Baseline**: See `../docs/ARCHITECTURE.md` for comparison
- **Configs**: YAML templates in `v6/configs/`
- **Physics Models**: See `../utils/physics_models.py`
- **Mobility Models**: See `../utils/mobility_models.py`

---

## Quick Reference Card

| Task |Command |
|------|--------|
| Quick test (100k) | `python v6/sac_v6.py --node-mobility true --timesteps 100000 --tb-name test` |
| Full mobile run (2M) | `python v6/sac_v6.py --node-mobility true --timesteps 2000000 --tb-name mobile_2M` |
| Static baseline | `python v6/sac_v6.py --node-mobility false --timesteps 2000000 --tb-name static_2M` |
| Full physics | `python v6/sac_v6.py --comms sinr --energy rotary --node-mobility true --timesteps 5000000 --tb-name full_5M` |
| View logs | `tensorboard --logdir models/v6_experiments/tb_logs` |
| Algorithm comparison | See [Example 6](#example-6-algorithm-comparison-same-config) |

---

**Happy Training! 🚀**

For questions or issues, refer to `ARCHITECTURE.md` or contact the research team.
