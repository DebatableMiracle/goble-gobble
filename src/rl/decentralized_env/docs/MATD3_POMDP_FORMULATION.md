# Multi-Agent TD3 for FANET-Aided IoT Data Collection

**Version**: 4.5  
**Date**: February 2026  
**Purpose**: Research Documentation for Journal Publication

---

## Table of Contents

1. [POMDP Formulation](#1-pomdp-formulation)
2. [Multi-Agent TD3 Algorithm](#2-multi-agent-td3-algorithm)
3. [UAV Training & IoT Data Collection Workflow](#3-uav-training--iot-data-collection-workflow)
4. [Implementation Details](#4-implementation-details)

---

## 1. POMDP Formulation

### 1.1 Problem Definition

We model the UAV-assisted IoT data collection system as a **Dec-POMDP** (Decentralized Partially Observable Markov Decision Process) where autonomous UAVs coordinate to minimize information loss in a rechargeable IoT network.

**Formal Definition**: A Dec-POMDP is defined as a tuple $\langle N, \mathcal{S}, \{\mathcal{A}_i\}, \mathcal{T}, \{\mathcal{O}_i\}, \mathcal{R}, \gamma \rangle$

### 1.2 State Space $\mathcal{S}$

The **global state** $s_t \in \mathcal{S}$ at time $t$ comprises:

$$
s_t = \{\mathbf{p}^{(d)}_t, e^{(d)}_t\}_{d=1}^{N_d} \cup \{\mathbf{p}^{(n)}, B^{(n)}_t, \lambda^{(n)}\}_{n=1}^{N_n}
$$

where:
- **UAV State**:
  - $\mathbf{p}^{(d)}_t \in \mathbb{R}^3$: Position of UAV $d$ in 3D space $(x, y, z)$
  - $e^{(d)}_t \in [0, E_{\max}]$: Remaining energy (Joules)
  
- **IoT Node State**:
  - $\mathbf{p}^{(n)} \in \mathbb{R}^3$: Fixed position of node $n$
  - $B^{(n)}_t = \{t_1, t_2, \ldots\}$: Buffer containing packet timestamps
  - $\lambda^{(n)} \in \mathbb{R}^+$: Packet generation rate (Poisson parameter)

**State Constraints**:
- Spatial bounds: $\mathbf{p}^{(d)}_t \in [0, L_x] \times [0, L_y] \times [0, L_z]$
- Buffer capacity: $|B^{(n)}_t| \leq C_{\text{buf}} = 20$
- Energy constraint: $e^{(d)}_t \geq 0$ (UAV dies if energy depleted)
- Battery capacity: $E_{\max} = 200$ kJ (realistic for small UAV, ~20 min flight time)

### 1.3 Observation Space $\mathcal{O}_i$

Each UAV $i$ has **partial observability** through local observation $o_t^i \in \mathcal{O}_i$:

$$
o_t^i = \langle \text{Self}, \text{Neighbors}, \text{Nodes}, \text{Network} \rangle
$$

#### 1.3.1 Self State (10 dims)
$$
o_t^{\text{self}} = \left[\frac{\mathbf{p}_t^i - \mathbf{p}_{\text{center}}}{\mathbf{p}_{\max}}, \frac{e_t^i}{E_{\max}}, \frac{t}{T_{\max}}, \mathbb{1}_{e_t^i > 0}, \ldots \right]
$$

#### 1.3.2 Neighboring UAVs (Top-k=5, 30 dims)
For each UAV $j$ within communication range ($d_{ij} \leq R_{\text{comm}} = 300m$):
$$
o_t^{\text{nbr},j} = \left[\frac{\mathbf{p}_t^j - \mathbf{p}_t^i}{R_{\text{comm}}}, \frac{e_t^j}{E_{\max}}, \text{target}_j, \text{ETA}_j \right]
$$

Messages may fail probabilistically based on **Rayleigh fading** channel model (V4.5).

#### 1.3.3 Nearby IoT Nodes (Top-k=10, 70 dims)
For each node $n$ sorted by priority score:
$$
o_t^{\text{node},n} = \left[\frac{\mathbf{p}^n - \mathbf{p}_t^i}{R_{\text{sense}}}, u_t^n, \pi^n, \Delta t_{\text{visit}}, N_{\text{compete}} \right]
$$

where:
- $u_t^n = |B_t^n| / C_{\text{buf}}$: Urgency (buffer fill ratio)
- $\pi^n \in [0.5, 2.0]$: Static priority
- $\Delta t_{\text{visit}}$: Time since last visit
- $N_{\text{compete}}$: Number of UAVs targeting this node

#### 1.3.4 Global Network Statistics (5 dims)
$$
o_t^{\text{net}} = \left[\bar{u}_t, \frac{|C_t|}{N_n}, \rho_t, \frac{IL_{\text{exp}}}{G_t}, \bar{e}_t \right]
$$

where $\bar{u}_t$ is average buffer fill, $\rho_t$ is collection rate, $IL_{\text{exp}}$ is expired packets, $\bar{e}_t$ is average energy remaining.

**Total Observation Dimension**: $10 + 30 + 70 + 5 = 115$ (fixed-size vector)

### 1.4 Action Space $\mathcal{A}_i$

Each UAV selects a **continuous 3D velocity vector**:

$$
a_t^i \in \mathcal{A}_i = [-1, 1]^3 \subset \mathbb{R}^3
$$

**Physical Execution**:
$$
\mathbf{v}_t^i = a_t^i \cdot v_{\max}, \quad \mathbf{p}_{t+1}^i = \mathbf{p}_t^i + \mathbf{v}_t^i \cdot \Delta t
$$

where $v_{\max} = 20$ m/s and $\Delta t = 1$ second.

### 1.5 Transition Dynamics $\mathcal{T}$

The state transition function $\mathcal{T}(s_{t+1} | s_t, \mathbf{a}_t)$ is governed by:

**UAV Dynamics**:
$$
\begin{align}
\mathbf{p}_{t+1}^i &= \text{clip}\left(\mathbf{p}_t^i + \mathbf{v}_t^i \Delta t, \mathbf{0}, \mathbf{L}\right) \\
e_{t+1}^i &= e_t^i - E_{\text{flight}}(\|\mathbf{v}_t^i\|, \Delta t)
\end{align}
$$

Energy model based on **Zeng et al. (2019)** for rotary-wing UAVs.

**IoT Node Dynamics**:
$$
\begin{align}
\text{Generate: } & n_{\text{gen}}^n \sim \text{Poisson}(\lambda^n), \quad B_{t+1}^n \leftarrow B_t^n \cup \{t, \ldots, t\} \\
\text{Expire: } & B_{t+1}^n \leftarrow \{t_p \in B_{t+1}^n : t - t_p < \text{TTL}\} \\
\text{Overflow: } & IL_{\text{ovf}} = \max(0, |B_{t+1}^n| - C_{\text{buf}})
\end{align}
$$

**Data Collection** (V4.5):
If $\|\mathbf{p}_t^i - \mathbf{p}^n\| \leq R_{\text{collect}} = 100$m and channel success (Rayleigh fading):
$$
(n_{\text{collected}}, \text{AoI}_{\text{avg}}) = \text{Collect}(B_t^n, i, t)
$$

### 1.6 Reward Function $\mathcal{R}$

The immediate reward for UAV $i$ at step $t$ is a **multi-objective function**:

$$
r_t^i = r_{\text{collect}} + r_{\text{coord}} + r_{\text{shape}} - p_{\text{loss}} - p_{\text{AoI}}
$$

**Components**:

1. **Collection Reward**:
$$
r_{\text{collect}} = \sum_{n \in \mathcal{N}_{\text{range}}} \left(10 \cdot n_{\text{col}}^n + 5 \cdot \pi^n \cdot n_{\text{col}}^n + 3 \cdot u_t^n \cdot n_{\text{col}}^n \right)
$$

2. **Coordination Bonus**:
$$
r_{\text{coord}} = \begin{cases}
+2.0 & \text{if node not recently visited by others} \\
-2.0 & \text{if conflict (other UAV closer)}
\end{cases}
$$

3. **Approach Shaping**:
$$
r_{\text{shape}} = \max_{n \in \mathcal{C}} \left(1 - \frac{d(\mathbf{p}_t^i, \mathbf{p}^n)}{R_{\text{comm}}}\right) \cdot u_t^n \cdot 0.5
$$
where $\mathcal{C} = \{n : u_t^n > 0.8\}$ are critical nodes.

4. **Information Loss Penalty**:
$$
p_{\text{loss}} = 0.5 \cdot \frac{IL_{\text{exp}}}{N_d} + 0.3 \cdot \frac{IL_{\text{ovf}}}{N_d}
$$

5. **Age of Information Penalty**:
$$
p_{\text{AoI}} = 0.05 \cdot \text{AoI}_{\text{avg}}
$$

**Objective**: Maximize cumulative discounted return:
$$
J(\pi) = \mathbb{E}_{\tau \sim \pi} \left[\sum_{t=0}^{T-1} \gamma^t r_t^i \right], \quad \gamma = 0.99
$$

---

## 2. Multi-Agent TD3 Algorithm

### 2.1 Parameter-Sharing Architecture

We employ **Independent TD3 (ITD3)** with **parameter sharing** under the **CTDE paradigm** (Centralized Training, Decentralized Execution).

**Key Design Choice**:
- **Single shared policy** $\pi_\theta: \mathcal{O} \to \mathcal{A}$ controls all $N_d$ UAVs
- Each UAV executes independently: $a_t^i = \pi_\theta(o_t^i)$
- Training aggregates experiences from all agents

**Advantages**:
- ✅ $N_d \times$ more sample efficiency
- ✅ Scalable to arbitrary number of UAVs
- ✅ Emergent coordination via reward shaping

### 2.2 TD3 Core Components

**Actor (Policy Network)**:
$$
\pi_\theta: \mathcal{O} \to \mathcal{A}, \quad a = \pi_\theta(o)
$$

Architecture: MLP with layers $[115 \to 256 \to 256 \to 3]$, activation: ReLU, output: $\tanh$ (bounded to $[-1, 1]$)

**Twin Critics (Q-Networks)**:
$$
Q_{\phi_1}(o, a), Q_{\phi_2}(o, a): \mathcal{O} \times \mathcal{A} \to \mathbb{R}
$$

**Target Networks**: $\pi_{\theta'}, Q_{\phi_1'}, Q_{\phi_2'}$ (slowly updated)

### 2.3 TD3 Training Procedure

**Algorithm**: Multi-Agent TD3 with Parameter Sharing

1. **Experience Collection**: Each UAV $i$ generates transition $(o_t^i, a_t^i, r_t^i, o_{t+1}^i)$
2. **Replay Buffer**: Store all $N_d$ transitions → buffer size $= 100,000$
3. **Mini-batch Sampling**: Sample $B = 256$ transitions randomly

**Critic Update** (every step):
$$
\begin{align}
\tilde{a}_{t+1} &= \pi_{\theta'}(o_{t+1}) + \epsilon, \quad \epsilon \sim \text{clip}(\mathcal{N}(0, 0.2), -0.5, 0.5) \\
y &= r_t + \gamma \min_{k=1,2} Q_{\phi_k'}(o_{t+1}, \tilde{a}_{t+1}) \\
\phi_k &\leftarrow \phi_k - \alpha \nabla_{\phi_k} \frac{1}{B} \sum (Q_{\phi_k}(o_t, a_t) - y)^2
\end{align}
$$

**Actor Update** (every $d=2$ steps):
$$
\theta \leftarrow \theta + \alpha \nabla_\theta \frac{1}{B} \sum Q_{\phi_1}(o_t, \pi_\theta(o_t))
$$

**Target Network Update** (soft):
$$
\theta' \leftarrow \tau \theta + (1 - \tau) \theta', \quad \tau = 0.005
$$

### 2.4 Hyperparameters

| Parameter | Value | Justification |
|-----------|-------|---------------|
| Learning Rate ($\alpha$) | $10^{-3}$ | Faster convergence for multi-agent setting |
| Discount Factor ($\gamma$) | $0.99$ | Long-term coordination |
| Replay Buffer Size | $100,000$ | Balance memory & diversity |
| Batch Size ($B$) | $256$ | Stable gradients with $N_d$ agents |
| Policy Delay ($d$) | $2$ | TD3 stabilization |
| Target Update Rate ($\tau$) | $0.005$ | Slow target tracking |
| Action Noise ($\sigma$) | $0.1$ | Exploration in continuous space |
| Learning Starts | $5,000$ | Warm-up exploration |

---

## 3. UAV Training & IoT Data Collection Workflow

### 3.1 Training Workflow

```mermaid
flowchart TD
    A[Initialize Environment] --> B[Reset: Generate<br/>UAV & IoT Positions]
    B --> C[Episode Loop<br/>t = 0 to T_max]
    C --> D[IoT Nodes Generate<br/>Packets ~ Poisson]
    D --> E[UAVs Exchange<br/>Messages via Rayleigh Fading]
    E --> F{For Each UAV i}
    F --> G[Get Observation o_t^i<br/>115-dim vector]
    G --> H[Select Action a_t^i<br/>= π_θ + noise]
    H --> I[Execute: Move & Consume Energy]
    I --> J{In Collection<br/>Range?}
    J -->|Yes| K[Attempt Collection<br/>via Rayleigh Channel]
    J -->|No| L[Compute Approach<br/>Shaping Reward]
    K --> M[Calculate Reward r_t^i<br/>Multi-objective]
    L --> M
    M --> N[Store Transition<br/>in Replay Buffer]
    N --> O{Buffer > 5000?}
    O -->|Yes| P[Sample Batch B=256]
    O -->|No| Q{Episode Done?}
    P --> R[Update Critics Q_φ1, Q_φ2]
    R --> S{Step % 2 == 0?}
    S -->|Yes| T[Update Actor π_θ]
    S -->|No| U[Update Targets τ=0.005]
    T --> U
    U --> Q
    Q -->|No| D
    Q -->|Yes| V[Log Metrics:<br/>IL, CR, AoI, Energy]
    V --> W{Timesteps <<br/>2M?}
    W -->|Yes| B
    W -->|No| X[Save Model & End]

    style A fill:#e1f5ff
    style K fill:#fff4e1
    style M fill:#ffe1e1
    style P fill:#e1ffe1
    style X fill:#f0f0f0
```

### 3.2 IoT Data Collection Pseudocode

```python
# Algorithm 1: UAV-Assisted IoT Data Collection
# Environment: NetworkAwareIoTEnv V4.5

def training_loop(env, model, total_timesteps):
    """
    Main training loop for Multi-Agent TD3
    """
    obs = env.reset()
    replay_buffer = ReplayBuffer(capacity=100_000)
    timestep = 0
    
    while timestep < total_timesteps:
        # ========== STEP 1: IoT Node Updates ==========
        for node in env.nodes:
            # Generate packets (Poisson process)
            n_gen = poisson(node.lambda)
            for _ in range(n_gen):
                if len(node.buffer) < CAPACITY:
                    node.buffer.append(current_time)
                else:
                    info_loss_overflow += 1
            
            # Expire old packets (TTL constraint)
            node.buffer = [t for t in node.buffer 
                          if current_time - t < TTL]
        
        # ========== STEP 2: UAV Communication Phase ==========
        messages = {}
        for uav_i in env.drones:
            messages[uav_i.id] = []
            for uav_j in env.drones:
                if i == j or not uav_j.alive:
                    continue
                
                dist = distance(uav_i.pos, uav_j.pos)
                
                # V4.5: Probabilistic communication (Rayleigh fading)
                if dist <= COMM_RANGE and channel_success(dist):
                    messages[uav_i.id].append(uav_j.broadcast())
        
        # ========== STEP 3: Action Selection & Execution ==========
        actions = []
        for i, uav in enumerate(env.drones):
            # Get local observation (115-dim)
            obs_i = get_observation(uav, messages[uav.id])
            
            # Select action with exploration noise
            action_i = model.actor(obs_i) + noise()
            action_i = clip(action_i, -1, 1)
            
            actions.append(action_i)
        
        # Execute actions simultaneously
        next_obs, rewards, done, info = env.step(actions)
        
        # ========== STEP 4: Data Collection ==========
        for i, uav in enumerate(env.drones):
            if not uav.alive:
                continue
            
            # Move UAV (kinematic update + energy consumption)
            velocity = action_i * MAX_SPEED
            uav.pos += velocity * dt
            uav.energy -= energy_cost(velocity)
            
            # Collect packets if in range
            for node in env.nodes:
                dist = distance(uav.pos, node.pos)
                
                if dist <= COLLECTION_RANGE:
                    # V4.5: Probabilistic collection
                    if channel_success(dist):
                        packets, avg_aoi = node.collect(time, uav.id)
                        rewards[i] += compute_reward(packets, node, avg_aoi)
        
        # ========== STEP 5: Store & Learn ==========
        for i in range(NUM_DRONES):
            replay_buffer.add(obs[i], actions[i], 
                            rewards[i], next_obs[i], done)
        
        if timestep > LEARNING_STARTS:
            # Sample mini-batch
            batch = replay_buffer.sample(batch_size=256)
            
            # Update critics (twin Q-networks)
            update_critics(batch)
            
            # Update actor (delayed)
            if timestep % POLICY_DELAY == 0:
                update_actor(batch)
                update_targets(tau=0.005)
        
        obs = next_obs
        timestep += NUM_DRONES  # All agents step simultaneously
        
        if done:
            log_metrics(info)  # IL, CR, AoI, Energy
            obs = env.reset()
```

### 3.3 Key Metrics

**Performance Indicators**:

1. **Information Loss (IL)**: 
$$
IL = IL_{\text{overflow}} + IL_{\text{expired}}
$$

2. **Collection Rate (CR)**:
$$
CR = \frac{\text{packets\_collected}}{\text{packets\_generated}}
$$

3. **Average Age of Information (AoI)**:
$$
\text{AoI} = \frac{1}{|\mathcal{P}_{\text{collected}}|} \sum_{p \in \mathcal{P}_{\text{collected}}} (t_{\text{collect}} - t_{\text{gen}})
$$

4. **Energy Efficiency**:
$$
\eta_E = \frac{\text{packets\_collected}}{\text{total\_energy\_consumed}}
$$

---

## 4. Implementation Details

### 4.1 Environment Configuration

```python
NetworkAwareIoTEnv(
    n_drones=5,                    # Number of UAVs
    n_nodes=30,                    # Number of IoT sensors
    bounds=(500, 500, 200),        # Spatial domain (meters)
    max_steps=1200,                # Episode length (20 minutes)
    packet_ttl=300,                # Packet time-to-live (5 minutes)
    comm_range=300.0,              # UAV-to-UAV communication range
    collection_range=100.0,        # UAV-to-Node data collection range
    enable_communication_failures=True,   # V4 Rayleigh fading
    enable_realistic_energy=True          # V4 Energy model (Zeng et al.)
)

# Drone configuration
max_energy = 200_000.0  # 200 kJ (realistic small UAV battery)
# Provides ~20 minutes flight time at 170W average consumption

# IoT node configuration  
gen_rate = 0.5 - 1.5  # packets/step (scaled for longer episodes)
```

### 4.2 Physics Models (V4.5)

**Communication Model** (Rayleigh Fading + Path Loss):
$$
P_{\text{success}}(d) = P\left[|h|^2 \cdot P_t \cdot d^{-\alpha} > \gamma_{\text{th}}\right]
$$
where $|h|^2 \sim \text{Exp}(1)$ (Rayleigh), $\alpha = 2.5$ (path loss exponent)

**Energy Model** (Rotary-Wing UAV):
$$
E(v, \Delta t) = \left(P_0 + P_1 v + P_2 v^3\right) \Delta t
$$
Based on aerodynamic power consumption model.

### 4.3 Training Infrastructure

**Hardware**: NVIDIA GPU (CUDA acceleration)  
**Framework**: Stable-Baselines3 (TD3 implementation)  
**Logging**: TensorBoard for real-time monitoring  
**Checkpointing**: Every 50,000 timesteps  

**Total Training**: 2,000,000 timesteps (~800 episodes for 5 UAVs × 500 steps)

### 4.4 Code Structure

```
src/rl/decentralized_env/
├── decentralized_env_v4_5.py    # Core POMDP environment
├── td3_v4.py                     # Multi-Agent TD3 training script
├── physics_models.py             # Communication & energy models
├── enhanced_metrics_callback.py  # TensorBoard logging
└── docs/
    └── MATD3_POMDP_FORMULATION.md  # This document
```

---

## References

1. **Zeng, Y., Zhang, R., & Lim, T. J.** (2016). Wireless communications with unmanned aerial vehicles: Opportunities and challenges. *IEEE Communications Magazine*, 54(5), 36-42.

2. **Fujimoto, S., van Hoof, H., & Meger, D.** (2018). Addressing function approximation error in actor-critic methods. *ICML*.

3. **Gupta, J. K., Egorov, M., & Kochenderfer, M.** (2017). Cooperative multi-agent control using deep reinforcement learning. *AAMAS*.

4. **Dec-POMDP Framework**: Oliehoek, F. A., & Amato, C. (2016). *A Concise Introduction to Decentralized POMDPs*. Springer.

---

**Document Version**: 1.0  
**Last Updated**: February 4, 2026  
**Corresponding Code**: `decentralized_env_v4_5.py`
