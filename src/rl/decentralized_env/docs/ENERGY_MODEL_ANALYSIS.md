# Energy Model Analysis - V4.5 (RESOLVED ✓)

**Status**: Issue identified and fixed in V4.5 update (Feb 4, 2026)

**UAVs don't die from energy depletion** despite realistic physics-based energy model implementation.

---

## Root Cause Analysis (RESOLVED ✓)

### Previous Configuration (V4 - BROKEN)

```python
# Drone initialization - UNREALISTIC
energy: float = 10000.0  # 10 kJ (too small!)
max_energy: float = 10000.0

# Episode configuration  
max_steps: int = 500  # 8.3 minutes
```

### Current Configuration (V4.5 - FIXED)

```python
# Drone initialization - REALISTIC
energy: float = 200000.0  # 200 kJ  
max_energy: float = 200000.0  # Matches real UAV batteries

# Episode configuration  
max_steps: int = 1200  # 20 minutes (realistic mission duration)
packet_ttl: int = 300  # 5 minutes (scaled)

# IoT nodes
gen_rate: 0.5 - 1.5 packets/step  # Scaled for longer episodes
```

### Actual Energy Consumption

Based on **Zeng et al. (2019) rotary-wing UAV model**:

| Flight Mode | Power (W) | Energy/Step (J) | Battery Life (steps) |
|-------------|-----------|-----------------|---------------------|
| **Hover** (v=0) | 168.4 W | 168.4 J | **59 steps** |
| **Max Speed** (v=20 m/s) | 178.2 W | 178.2 J | **56 steps** |
| **Average** (~10 m/s) | ~170 W | ~170 J | **~59 steps** |

### The Mismatch 🚨

```
Battery Capacity:     10,000 J (10 kJ)
Episode Duration:     500 steps
Required Energy:      ~85,000 - 89,000 J (85-89 kJ)

Deficit: -75,000 J  ❌
```

**Conclusion**: The 10 kJ battery is **8-9x too small** for a 500-step episode!

---

## Why This Happens

### No Energy-Saving Mechanisms

Search results show **NO** energy-saving features in V4/V4.5:
- ❌ No battery recharging
- ❌ No landing/refueling mechanism  
- ❌ No energy-aware path planning
- ❌ No speed regulation based on energy

The environment checks `drone.alive` (energy > 0), but UAVs **will always die** within ~60 steps ifthe physics model is enabled.

### Likely Issue in Practice

Looking at the code:

```python
# decentralized_env_v4_5.py, line 299
if self.enable_realistic_energy:
    drone.move(velocity, 1.0, self.energy_model)  # ✓ Uses physics
else:
    # Fallback to v3 energy model
    drone.pos += velocity * 1.0
    speed = np.linalg.norm(velocity)
    drone.energy -= 0.1 * speed + 0.5  # Much lower consumption!
```

**If `enable_realistic_energy=False` (default in some scripts)**:
- V3 model: ~1-2.5 J per step → battery lasts **4,000-10,000 steps** ✓
- This is why UAVs survive!

---

## Solutions

### Option 1: Increase Battery Capacity (Quick Fix)

Scale battery to match episode length:

```python
# For 500-step episodes at ~170W
required_energy = 170 J/step × 500 steps = 85,000 J

# Add 20% safety margin
max_energy: float = 100_000.0  # 100 kJ
```

**Realistic?** A DJI Matrice 600 Pro has ~500 Wh ≈ 1.8 MJ battery (but much heavier)

### Option 2: Shorter Episodes (Realistic)

```python
# Match battery to realistic flight time
flight_time = 10_000 J / 170 W ≈ 59 seconds

max_steps: int = 60  # 1 minute episodes
```

**Problem**: Very short episodes → harder to learn coordination

### Option 3: Add Recharging Mechanism (Research-Worthy)

Implement **wireless charging stations** or **landing pads**:

```python
class ChargingStation:
    pos: np.ndarray
    charge_rate: float = 500.0  # 500 W charging
    
def step(self):
    # Check if UAV near charging station
    for station in self.charging_stations:
        if distance(drone.pos, station.pos) < 5.0:  # 5m range
            drone.energy = min(
                drone.max_energy,
                drone.energy + station.charge_rate * dt
            )
```

**Research Benefit**: Energy-aware coordination becomes a **critical learned behavior**

### Option 4: Enable Energy-Aware Rewards (Best for MARL)

Add energy efficiency to reward function:

```python
# Already in code but not weighted enough!
energy_penalty = -(drone.total_energy_consumed / drone.max_energy) * 10.0
reward += energy_penalty

# Add survival bonus that scales with remaining energy
survival_bonus = (drone.energy / drone.max_energy) * 2.0
reward += survival_bonus
```

---

## Recommended Configuration for Research Paper

### For Realistic Physics + Energy Constraints

```python
NetworkAwareIoTEnv(
    n_drones=5,
    n_nodes=30,
    bounds=(500, 500, 200),
    max_steps=60,  # 1 minute episodes (realistic for 10kJ battery)
    packet_ttl=100,
    enable_realistic_energy=True,
    enable_communication_failures=True,
)

# OR increase battery:
max_energy: float = 100_000.0  # 100 kJ for 500-step episodes
```

### For Long Training Episodes (Current Setup)

```python
# Use V3 simplified energy model
enable_realistic_energy=False  # ~2 J/step instead of 170 J/step
max_energy: float = 10_000.0   # Sufficient for 4000+ steps
max_steps=500
```

---

## Documentation Update Needed

The `MATD3_POMDP_FORMULATION.md` should note:

> **Energy Configuration Note**: The V4.5 environment includes a high-fidelity energy model (Zeng et al., 2019) consuming ~170 W. For 500-step episodes, battery capacity should be increased to 100 kJ, or episode length reduced to 60 steps for realism. Alternatively, implement charging stations for energy-constrained multi-agent coordination.

---

## Verification Command

```bash
# Test actual energy consumption in your environment
python3 -c "
from src.rl.decentralized_env.decentralized_env_v4_5 import NetworkAwareIoTEnv
import numpy as np

env = NetworkAwareIoTEnv(
    n_drones=1, 
    n_nodes=5, 
    max_steps=500,
    enable_realistic_energy=True
)
obs = env.reset()

initial_energy = env.drones[0].energy
for step in range(500):
    actions = [np.array([1.0, 0, 0])]  # Full speed in one direction
    obs, rewards, done, info = env.step(actions)
    if env.drones[0].energy <= 0:
        print(f'UAV died at step {step}')
        print(f'Energy consumed: {initial_energy - env.drones[0].energy:.0f} J')
        break
else:
    print('UAV survived 500 steps (unrealistic!)')
    print(f'Energy remaining: {env.drones[0].energy:.0f} J')
"
```

---

**Created**: February 4, 2026  
**Issue**: Battery too small OR physics model not enabled by default
