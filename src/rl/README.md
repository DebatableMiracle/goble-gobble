# RL-Based Drone Routing

This package implements reinforcement learning algorithms for optimizing drone routing in the simulation environment. The goal is to minimize information loss by improving packet delivery efficiency.

## Overview

The RL package provides multiple algorithms for both single-agent and multi-agent scenarios:

### Multi-Agent Algorithms (Recommended for IoT Environment)

1. **PPO (Proximal Policy Optimization)**: Policy gradient method with clipping for stable learning
2. **A2C (Advantage Actor-Critic)**: Simpler on-policy algorithm, good for fast iterations
3. **DQN (Deep Q-Network)**: Value-based method using experience replay
4. **DDPG (Deep Deterministic Policy Gradient)**: Actor-critic method for continuous control (with discrete action conversion)
5. **TD3 (Twin Delayed DDPG)**: Improved version of DDPG with better stability

### Single-Agent Algorithms

1. **Q-Learning**: Tabular Q-learning for discrete state-action spaces
2. **SAC (Soft Actor-Critic)**: Continuous control algorithm with automatic entropy tuning
3. **DDPG (Deep Deterministic Policy Gradient)**: Continuous control algorithm for deterministic policies

## Structure

```
src/rl/
├── __init__.py              # Package initialization
├── environment.py           # RL environment wrapper (MultiAgentIoTEnvironment3D)
├── ppo_multi_agent.py      # PPO multi-agent implementation
├── a2c_multi_agent.py      # A2C multi-agent implementation
├── dqn_multi_agent.py      # DQN multi-agent implementation
├── ddpg_multi_agent.py     # DDPG multi-agent implementation
├── td3_multi_agent.py      # TD3 multi-agent implementation
├── qlearning.py            # Q-Learning implementation
├── sac.py                  # SAC implementation
├── ddpg.py                 # DDPG implementation
├── routing_algorithms.py   # RL routing algorithm wrappers
├── train.py                # Training script
└── example.py              # Example usage
```

## State Space

The RL environment provides an 8-dimensional state space:

1. **Normalized drone position (x, y)**: Current drone coordinates
2. **Buffer size**: Number of packets in drone buffer (normalized)
3. **Energy level**: Remaining energy (normalized)
4. **Distance to depot**: Distance to depot (normalized)
5. **Neighbor count**: Number of drones in communication range (normalized)
6. **Packet urgency**: Average time to deadline for packets (normalized)
7. **Time factor**: Progress through simulation (normalized)

## Action Space

The action space consists of 4 discrete actions:

0. **Move to mission**: Continue normal mission path
1. **Move to depot**: Go directly to depot to deliver packets
2. **Stay**: Remain in current position
3. **Forward to neighbor**: Forward packets to best available neighbor

## Reward Structure

The reward function is designed to minimize information loss:

- **+10 points**: For each packet successfully delivered to depot
- **-5 points**: For each packet that expires
- **-0.1 points**: For energy usage (encourages efficiency)
- **-0.01 points**: For each packet held in buffer (encourages delivery)
- **-0.05 points**: Distance penalty when holding packets (encourages moving to depot)

## Usage

### Multi-Agent Training (Recommended)

The multi-agent algorithms work with the `MultiAgentIoTEnvironment3D` and wrap multiple drones into a single-agent interface for stable-baselines3 compatibility.

#### PPO Training
```bash
# Using batch file
run_ppo_multi_agent.bat --timesteps 50000 --drones 3 --nodes 8

# Using PowerShell
python -m src.rl.ppo_multi_agent --timesteps 50000 --drones 3 --nodes 8

# Using Python
from src.rl.ppo_multi_agent import train_ppo
model = train_ppo(total_timesteps=50000, n_drones=3, n_nodes=8)
```

#### DQN Training
```bash
# Using batch file
run_dqn_multi_agent.bat --timesteps 50000 --drones 3 --nodes 8

# Using Python
from src.rl.dqn_multi_agent import train_dqn
model = train_dqn(total_timesteps=50000, n_drones=3, n_nodes=8)
```

#### DDPG Training
```bash
# Using batch file
run_ddpg_multi_agent.bat --timesteps 50000 --drones 3 --nodes 8

# Using Python
from src.rl.ddpg_multi_agent import train_ddpg
model = train_ddpg(total_timesteps=50000, n_drones=3, n_nodes=8)
```

#### TD3 Training
```bash
# Using batch file
run_td3_multi_agent.bat --timesteps 50000 --drones 3 --nodes 8

# Using Python
from src.rl.td3_multi_agent import train_td3
model = train_td3(total_timesteps=50000, n_drones=3, n_nodes=8)
```

#### A2C Training
```bash
# Using Python
from src.rl.a2c_multi_agent import train_a2c
model = train_a2c(total_timesteps=50000, n_drones=3, n_nodes=8)
```

### Basic Single-Agent Training

```python
from src.simulation.simulator import Simulator
from src.rl.environment import DroneRoutingEnv
from src.rl.qlearning import create_qlearning_agent, QLearningTrainer

# Create simulation
simulator = Simulator(len_simulation=1000, n_drones=5)
env = DroneRoutingEnv(simulator, max_steps=1000)

# Create and train agent
agent = create_qlearning_agent()
trainer = QLearningTrainer(agent, env)
trainer.train(episodes=1000)
```

### Using Trained Agents

```python
from src.rl.routing_algorithms import QLearningRouting

# Use trained agent in simulation
simulator.drones[0].routing_algorithm = QLearningRouting(
    simulator.drones[0], simulator, agent
)
simulator.run()
```

### Training Script

```bash
# Train all algorithms
python src/rl/train.py --algorithm all --episodes 1000

# Train specific algorithm
python src/rl/train.py --algorithm sac --episodes 500

# Run example
python src/rl/example.py
```

## Dependencies

Install the required dependencies:

```bash
pip install -r requirements_rl.txt
```

Key dependencies:
- `numpy`: Numerical computations
- `gym`: RL environment interface
- `torch`: Deep learning framework (for SAC and DDPG)
- `matplotlib`: Visualization
- `pandas`: Data analysis
- `pybullet`: 3D visualization (optional, requires Visual C++ 14.0+ on Windows)

### Windows Installation Note

**PyBullet** (for 3D visualization) is optional and requires Microsoft Visual C++ 14.0 or greater on Windows. If you don't have Visual C++ Build Tools:

1. **Install Visual C++ Build Tools**: Download from https://visualstudio.microsoft.com/visual-cpp-build-tools/
2. **Or skip PyBullet**: The 3D visualization is optional. The code gracefully handles its absence and you can still use all RL algorithms
3. **Or use Python 3.10/3.11**: PyBullet has prebuilt wheels for Python 3.10/3.11 but not for 3.12 yet

## Algorithm Comparison

### Multi-Agent Algorithms

| Algorithm | Type | Action Space | Pros | Cons |
|-----------|------|--------------|------|------|
| PPO | Policy Gradient | MultiDiscrete | Stable, reliable | Slower per update |
| A2C | Policy Gradient | MultiDiscrete | Fast, simple | Less stable than PPO |
| DQN | Value-based | MultiDiscrete (flattened) | Sample efficient | Action space can explode |
| DDPG | Actor-Critic | Continuous (converted) | Good for continuous control | Action discretization loss |
| TD3 | Actor-Critic | Continuous (converted) | Most stable continuous algo | Action discretization loss |

### Single-Agent Algorithms

| Algorithm | Type | Pros | Cons |
|-----------|------|------|------|
| Q-Learning | Tabular | Simple, interpretable | Limited by state discretization |
| SAC | Continuous | Sample efficient, stable | Requires PyTorch |
| DDPG | Continuous | Deterministic policies | Can be unstable |

## Performance Metrics

The algorithms are evaluated on:

- **Delivery Ratio**: Percentage of packets successfully delivered
- **Mean Delivery Time**: Average time to deliver packets
- **Energy Efficiency**: Energy consumption per packet delivered
- **Episode Reward**: Total reward accumulated per episode

## Integration with Simulation

The RL algorithms integrate seamlessly with the existing simulation:

1. **Environment Wrapper**: `DroneRoutingEnv` provides gym-compatible interface
2. **Routing Algorithms**: RL agents wrapped as routing algorithms
3. **Configuration**: RL algorithms added to `RoutingAlgorithm` enum
4. **Metrics**: Compatible with existing metrics system

## Future Improvements

- **Multi-agent RL**: Coordinated control of multiple drones
- **Hierarchical RL**: High-level mission planning + low-level routing
- **Transfer Learning**: Pre-trained models for different scenarios
- **Online Learning**: Continuous learning during simulation
- **Advanced State Representations**: Include more environmental information

## Troubleshooting

### Common Issues

1. **Import Errors**: Ensure all dependencies are installed
2. **Memory Issues**: Reduce batch size or use CPU instead of GPU
3. **Training Instability**: Adjust learning rates or hyperparameters
4. **Poor Performance**: Increase training episodes or adjust reward function

### Performance Tips

1. **State Normalization**: Ensure states are properly normalized
2. **Reward Shaping**: Fine-tune reward function for your specific scenario
3. **Hyperparameter Tuning**: Experiment with different learning rates and network sizes
4. **Experience Replay**: Use larger replay buffers for better sample efficiency
