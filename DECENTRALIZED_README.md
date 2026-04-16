# Decentralized Multi-Agent UAV-IoT Data Collection Framework

## 1. Abstract
This repository implements a decentralized Multi-Agent Reinforcement Learning (MARL) framework for optimizing data collection in large-scale Internet of Things (IoT) networks using a swarm of Unmanned Aerial Vehicles (UAVs). The system addresses the challenge of fresh data collection from spatially distributed IoT nodes under energy and communication constraints. We propose a decentralized Partially Observable Markov Decision Process (POMDP) formulation where UAVs make autonomous decisions based on local observations, sharing only minimal information with neighbors.

## 2. System Model

### 2.1 Environment Configuration
The environment is modeled as a 3D continuous space bounded by $(L, W, H)$.
- **Dimensions**: Small-scale configuration of $500 \times 500 \times 200$ meters.
- **UAV Swarm**: A set $\mathcal{U} = \{u_1, ..., u_N\}$ of $N$ homogeneous UAVs.
- **IoT Network**: A set $\mathcal{N} = \{n_1, ..., n_M\}$ of $M$ stationary IoT nodes.
- **Depot**: A central recharging and data offloading station located at $(L/2, W/2, H/2)$.

### 2.2 IoT Node Dynamics
Each IoT node $n_i$ generates data packets according to a Poisson process with rate $\lambda_i$.
- **Buffer Capacity**: Each node has a finite buffer capacity $C_i$. If the buffer is full, new packets are dropped (Overflow).
- **Data Freshness (AoI)**: Each packet has a Time-To-Live (TTL). If a packet is not collected within this window, it expires and is removed from the buffer (Expiration).
- **Priority**: Nodes are assigned priority weights $w_i \in [0.5, 2.0]$ representing their varying importance.

### 2.3 UAV Kinematics and Energy Model
UAVs are modeled as point masses with **First-Order Velocity Control**.
- **Dynamics**: At each time step $t$, a UAV moves from $P_t$ towards a target $P_{target}$ by a maximum step size $S_{max} = V_{max} \cdot \Delta t$.
  $$ P_{t+1} = P_t + \min(\|P_{target} - P_t\|, S_{max}) \cdot \frac{P_{target} - P_t}{\|P_{target} - P_t\|} $$
- **Parameters**: 
  - Max Speed ($V_{max}$): 30.0 m/s (assuming $\Delta t = 1s$).
- **Energy Consumption Model**:
  - **Movement**: $0.25$ Joules per meter traveled.
  - **Hovering**: $0.5$ Joules per time step (when remaining stationary).
  - **Initial Capacity**: 1800 Joules.
- **Constraints**: 
  - UAVs cease to function if Energy $\le 0$.
  - Bounded within $[0, L] \times [0, W] \times [0, H]$.

### 2.4 Communication Model
To ensure scalability and decentralization, UAVs operate under a **Partial Observation** regime with restricted communication.
- **Communication Range ($R_{comm}$)**: 275m. UAVs can only sense other UAVs or IoT nodes within this radius.
- **Signal**: We use a simplified signal model where neighbors exchange:
  - Relative Position
  - Energy Level
  - Last Collection Amount
- **Interference**: If UAVs get too close (crowding), a penalty is applied to discourage collision/redundancy.
- **Alignment Bonus**: A small reward is given for maintaining a non-zero number of neighbors, encouraging swarm cohesion without explicit formation control.

## 3. Partially Observable Markov Decision Process (POMDP)
*(Refer to main sections for State/Action details)*

## 4. Time-Based Analysis
The simulation operates in discrete time steps to approximate continuous flight.
- **Episode Length**: 400 steps (configurable).
- **Step Duration ($\Delta t$)**: Implicitly treated as 1 second per step.
  - At $V_{max} = 30 m/s$, a 400-step episode allows for a total travel distance of $12,000$ meters per UAV.
  - Given the arena size ($500 \times 500 \times 200$), a UAV can traverse the diagonal ($~734m$) in approximately 25 steps.
  - This ensures UAVs have sufficient time to sweep the area multiple times.

## 5. Strategy for Initial Learning
Reinforcement Learning in sparse-reward navigation tasks can be difficult. To ensure the agents start learning effectively from the beginning:
1.  **Dense Reward Shaping**: We provide a weighted sum of rewards:
    - **Raw Collection**: Large positive reward ($+1.0$) for every packet.
    - **Urgency Bonus**: Additional reward for collecting "old" packets nearing expiry.
    - **Energy Penalty**: Small negative cost for every move to encourage efficiency.
2.  **Simplified Action Space**: By discretizing the navigation into "Go to Node $i$" commands, we remove the difficulty of low-level continuous control, allowing the agent to focus on *scheduling* rather than *flying*.
3.  **Depot Centering**: Drones start at the center, ensuring they are equidistant from potential targets, reducing the "exploration noise" needed to find the first few packets.

## 6. Proposed Algorithm: Independent PPO

We employ **Proximal Policy Optimization (PPO)** with independent learners (or a shared policy with decentralized execution). 

- **Why PPO?**: The action space is discrete but high-dimensional (Visit Node $j$). Policy gradient methods like PPO are effective for such categorical distributions and offer stable convergence compared to off-policy methods like DDPG/TD3 in discrete domains.
- **Architecture**: A Multi-Layer Perceptron (MLP) policy.
  - **Actor**: Maps observation $o_i$ to a categorical distribution over actions.
  - **Critic**: Estimates value function $V(o_i)$ for variance reduction.

## 7. Implementation Details

### 7.1 Training Script
The training is performed using `src/rl/ppo_simple_multi_agent.py`. This script wraps the `DecentralizedSimpleEnvironment` to be compatible with `Stable-Baselines3`.

**Key Hyperparameters**:
- `Total Timesteps`: 800,000 (scaled by problem size)
- `Learning Rate`: 2.5e-4
- `Batch Size`: 128
- `Gamma` (Discount): 0.995
- `Ent Coef`: 0.005 (Encourages exploration)

### 7.2 Running the Simulation

**Prerequisites**:
- Python 3.8+
- `gymnasium`, `stable-baselines3`, `numpy`, `pandas`, `matplotlib`
- (Recommended) Anaconda environment `marl`

**Train Command**:
```bash
# Train with default settings (6 drones, 40 nodes)
conda run -n marl python src/rl/ppo_simple_multi_agent.py

# Train with custom configuration
conda run -n marl python src/rl/ppo_simple_multi_agent.py --drones 5 --nodes 30 --timesteps 500000
```

**Evaluation Command**:
```bash
conda run -n marl python src/rl/ppo_simple_multi_agent.py --eval --model-path models/ppo_simple_5x30.zip --drones 5 --nodes 30
```

> [!NOTE]
> The script is configured to run on **CPU** by default, as MLP policies for this environment size typically run faster on CPU than GPU due to data transfer overhead.

## 8. Directory Structure
- `src/rl/simple_environment.py`: The core Gym environment logic.
- `src/rl/ppo_simple_multi_agent.py`: The PPO training and evaluation script.
- `src/rl/td3_simple_multi_agent.py`: (Deprecated) Legacy TD3 implementation.
- `models/`: Directory where trained models and tensorboard logs are saved.

## Appendix A: Environment Parameters Table

| Parameter | Symbol | Value | Description |
| :--- | :--- | :--- | :--- |
| **Arena Dimensions** | $L, W, H$ | $500, 500, 200$ | Simulation boundary (meters) |
| **Num Drones** | $N$ | 6 | Default swarm size |
| **Num IoT Nodes** | $M$ | 40 | Default network density |
| **Max Steps** | $T_{max}$ | 400 | Episode length |
| **Max Speed** | $V_{max}$ | 30.0 m/s | Drone maximum velocity |
| **Comm Range** | $R_{comm}$ | 275.0 m | Radius for Neighbor/IoT detection |
| **Packet TTL** | $TTL$ | 200 steps | Packet expiration time |
| **Energy Cap** | $E_{max}$ | 1800 J | Maximum battery capacity |
| **Move Cost** | $\alpha$ | 0.25 J/m | Energy cost per meter moved |
| **Hover Cost** | $\beta$ | 0.5 J/step | Energy cost per step hovering |
| **Overflow Penalty** | $P_{overflow}$ | -5.0 | Shared penalty for buffer overflow |
| **Expiry Penalty** | $P_{expire}$ | -2.0 | Shared penalty for packet expiration |
| **Coll. Reward** | $R_{coll}$ | +1.0 | Reward per packet collected |
