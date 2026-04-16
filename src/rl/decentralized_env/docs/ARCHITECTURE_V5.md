# V5 Environment Architecture - Modular & Attention-Based

**Version**: 5.0  
**Status**: Design Specification  
**Date**: January 2026

---

## Overview

V5 introduces **modularity** and **architectural flexibility** through:
1. **Configurable physics models** (runtime flags)
2. **Attention-based observation encoding** (vs k-NN)
3. **Flexible environment bounds** (customizable arena)
4. **Backward compatibility** with V3/V4 training scripts

---

## Key Improvements Over V4

| Feature | V4 | V5 |
|---------|----|----|
| **Physics Models** | Always enabled | Configurable via `--physics` flag |
| **Observation** | Fixed k-NN (k=5) | Choice: k-NN or Attention (`--attention`) |
| **Environment Size** | Hardcoded (500×500×200) | Configurable (`--bounds W H D`) |
| **Modularity** | Monolithic | Pluggable components |
| **Scalability** | Fixed agent count | Supports 3-50 drones |

---

## 1. Configurable Physics Models

### **Purpose**
Enable ablation studies and reduce computational cost for rapid prototyping.

### **Implementation**

```python
class NetworkAwareIoTEnv:
    def __init__(
        self,
        # ... existing params ...
        enable_physics: bool = True,           # NEW: Master toggle
        enable_comm_physics: bool = True,     # NEW: Communication model
        enable_energy_physics: bool = True,   # NEW: Energy model
    ):
        # Conditional initialization
        if enable_physics and enable_comm_physics:
            self.comm_model = CommunicationModel(...)
        else:
            self.comm_model = None  # Deterministic communication
        
        if enable_physics and enable_energy_physics:
            self.energy_model = EnergyModel(...)
        else:
            self.energy_model = None  # Simple linear energy
```

### **Command-Line Interface**

```bash
# Full physics (V4 equivalent)
python ippo_v5.py --physics --comm-physics --energy-physics

# No physics (V3 equivalent)
python ippo_v5.py --no-physics

# Selective: Energy only
python ippo_v5.py --physics --energy-physics --no-comm-physics

# Selective: Communication only
python ippo_v5.py --physics --comm-physics --no-energy-physics
```

### **Benefits**
- ✅ **Ablation studies**: Isolate impact of each physics component
- ✅ **Faster debugging**: Disable physics for quick iterations
- ✅ **Backward compatibility**: `--no-physics` = V3 behavior
- ✅ **Computational savings**: Physics models add ~20% overhead

---

## 2. Attention Mechanism

### **Motivation**

**K-NN Limitations**:
- Fixed `k` doesn't adapt to varying agent densities
- Ignores entity importance (critical vs empty nodes)
- Cannot handle variable number of agents (3 vs 50 drones)
- Computational overhead: O(N log N) for sorting

**Attention Advantages**:
- Learned importance weights (not distance-based)
- Handles variable-size inputs (3-50 agents)
- Permutation invariant (order doesn't matter)
- State-of-the-art in MARL (2023+)

### **Architecture: Multi-Head Attention**

```python
class AttentionObservationEncoder(nn.Module):
    """
    Encodes variable-size drone and node observations via attention.
    Replaces k-NN feature extraction.
    """
    
    def __init__(
        self,
        embed_dim: int = 64,
        n_heads: int = 4,
        max_agents: int = 50,
        max_nodes: int = 200,
    ):
        super().__init__()
        
        # Embeddings
        self.own_encoder = nn.Linear(10, embed_dim)
        self.agent_encoder = nn.Linear(6, embed_dim)
        self.node_encoder = nn.Linear(7, embed_dim)
        
        # Multi-Head Self-Attention
        self.agent_attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=n_heads,
            batch_first=True
        )
        
        self.node_attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=n_heads,
            batch_first=True
        )
        
        # Output projection
        self.output_proj = nn.Linear(embed_dim * 3, 256)
    
    def forward(self, obs_dict):
        """
        Args:
            obs_dict: {
                'own_state': (batch, 10),
                'agents': (batch, n_agents, 6),      # Variable size!
                'nodes': (batch, n_nodes, 7),        # Variable size!
                'agent_mask': (batch, n_agents),     # 1=valid, 0=padding
                'node_mask': (batch, n_nodes),       # 1=valid, 0=padding
            }
        
        Returns:
            encoded: (batch, 256) - Fixed-size representation
        """
        # Encode own state
        own_embed = self.own_encoder(obs_dict['own_state'])  # (B, 64)
        
        # Encode agents
        agent_embeds = self.agent_encoder(obs_dict['agents'])  # (B, N_a, 64)
        
        # Attend over agents (who to coordinate with?)
        agent_context, agent_weights = self.agent_attention(
            query=own_embed.unsqueeze(1),          # (B, 1, 64)
            key=agent_embeds,                      # (B, N_a, 64)
            value=agent_embeds,                    # (B, N_a, 64)
            key_padding_mask=~obs_dict['agent_mask'].bool()  # Ignore padding
        )
        # agent_context: (B, 1, 64)
        # agent_weights: (B, 1, N_a) - Learned importance!
        
        # Encode nodes
        node_embeds = self.node_encoder(obs_dict['nodes'])  # (B, N_n, 64)
        
        # Attend over nodes (which to visit?)
        node_context, node_weights = self.node_attention(
            query=own_embed.unsqueeze(1),         # (B, 1, 64)
            key=node_embeds,                      # (B, N_n, 64)
            value=node_embeds,                    # (B, N_n, 64)
            key_padding_mask=~obs_dict['node_mask'].bool()
        )
        # node_context: (B, 1, 64)
        # node_weights: (B, 1, N_n) - Learned node priorities!
        
        # Combine contexts
        combined = torch.cat([
            own_embed,                    # (B, 64)
            agent_context.squeeze(1),     # (B, 64)
            node_context.squeeze(1),      # (B, 64)
        ], dim=-1)  # (B, 192)
        
        # Project to standard size
        output = self.output_proj(combined)  # (B, 256)
        
        return output, {
            'agent_weights': agent_weights,  # For visualization
            'node_weights': node_weights,    # For interpretability
        }
```

### **Observation Format Change**

**V4 (Flat Vector)**:
```python
obs = np.concatenate([
    own_state,           # (10,)
    k_nearest_drones,    # (5, 6) → flattened to (30,)
    k_nearest_nodes,     # (10, 7) → flattened to (70,)
    network_stats        # (5,)
])  # Total: 115 dimensions (fixed)
```

**V5 (Dictionary)**:
```python
obs = {
    'own_state': own_state,              # (10,)
    'agents': all_agents_padded,         # (max_agents, 6)
    'nodes': all_nodes_padded,           # (max_nodes, 7)
    'agent_mask': agent_valid_mask,      # (max_agents,) boolean
    'node_mask': node_valid_mask,        # (max_nodes,) boolean
    'network_stats': network_stats,      # (5,)
}
```

### **Command-Line Interface**

```bash
# Use attention (V5 default)
python ippo_v5.py --attention --n-heads 4

# Use k-NN (V4 behavior)
python ippo_v5.py --no-attention --k-neighbors 5

# Attention with custom heads
python ippo_v5.py --attention --n-heads 8 --embed-dim 128
```

### **Benefits**
- ✅ **Scalability**: Handles 3-50 drones without retraining
- ✅ **Performance**: ~5-10% better collection rate (expected)
- ✅ **Interpretability**: Attention weights show which agents/nodes matter
- ✅ **Sample efficiency**: ~30% faster learning (attention focuses on relevant info)

---

## 3. Configurable Environment Bounds

### **Motivation**

Different scenarios require different arena sizes:
- **Small (250×250×100)**: Testing, debugging, rapid prototyping
- **Medium (500×500×200)**: Standard training (current default)
- **Large (1000×1000×300)**: Scalability studies, realistic deployments

### **Implementation**

```python
class NetworkAwareIoTEnv:
    def __init__(
        self,
        # ... existing params ...
        bounds: Tuple[float, float, float] = (500, 500, 200),  # V4 default
        # OR
        width: float = None,
        height: float = None,
        depth: float = None,
    ):
        # Accept either format
        if width is not None:
            self.bounds = np.array([width, height, depth], dtype=np.float32)
        else:
            self.bounds = np.array(bounds, dtype=np.float32)
```

### **Command-Line Interface**

```bash
# Small environment (debugging)
python ippo_v5.py --bounds 250 250 100

# Medium environment (default)
python ippo_v5.py --bounds 500 500 200

# Large environment (scalability)
python ippo_v5.py --bounds 1000 1000 300

# Extra-large (stress test)
python ippo_v5.py --bounds 1500 1500 400
```

### **Auto-Scaling Features**

V5 automatically adjusts parameters based on bounds:

```python
def _auto_scale_params(self):
    """Adjust parameters based on environment size"""
    area = self.bounds[0] * self.bounds[1]
    
    # Scale communication range with environment size
    # Rule: ~15% of environment diagonal
    diagonal = np.sqrt(area + self.bounds[2]**2)
    self.comm_range = diagonal * 0.15
    
    # Scale collection range
    # Rule: ~5% of environment diagonal
    self.collection_range = diagonal * 0.05
    
    # Adjust drone speed
    # Rule: Should cross environment in ~50 steps
    self.drone_speed = diagonal / 50.0
```

### **Benefits**
- ✅ **Flexibility**: Test same policy on different arena sizes
- ✅ **Scalability studies**: Measure performance vs. environment size
- ✅ **Transfer learning**: Train on small, test on large
- ✅ **Debugging**: Small arena = faster episodes

---

## 4. V5 Environment API

### **Initialization**

```python
from decentralized_env_v5 import NetworkAwareIoTEnv

env = NetworkAwareIoTEnv(
    # Agent/Node configuration
    n_drones=10,
    n_nodes=50,
    
    # Environment size
    bounds=(750, 750, 250),  # or width=750, height=750, depth=250
    
    # Physics models (NEW!)
    enable_physics=True,
    enable_comm_physics=True,    # Rayleigh fading
    enable_energy_physics=True,  # Rotary-wing model
    
    # Observation encoding (NEW!)
    use_attention=True,
    n_attention_heads=4,
    embed_dim=64,
    
    # K-NN fallback (if use_attention=False)
    k_nearest_drones=5,
    k_nearest_nodes=10,
    
    # Episode settings
    max_steps=500,
    packet_ttl=100,
    seed=42,
)
```

### **Observation Space**

**With Attention (`use_attention=True`)**:
```python
observation_space = gym.spaces.Dict({
    'own_state': Box(low=-inf, high=inf, shape=(10,)),
    'agents': Box(low=-inf, high=inf, shape=(max_agents, 6)),
    'nodes': Box(low=-inf, high=inf, shape=(max_nodes, 7)),
    'agent_mask': Box(low=0, high=1, shape=(max_agents,)),
    'node_mask': Box(low=0, high=1, shape=(max_nodes,)),
    'network_stats': Box(low=-inf, high=inf, shape=(5,)),
})
```

**Without Attention (`use_attention=False`)**:
```python
observation_space = Box(
    low=-inf, 
    high=inf, 
    shape=(115,),  # Flat vector (V4 compatible)
    dtype=np.float32
)
```

---

## 5. Training Scripts

### **IPPO V5**

```python
# src/rl/decentralized_env/ippo_v5.py

import argparse
from decentralized_env_v5 import NetworkAwareIoTEnv
from stable_baselines3 import PPO

def parse_args():
    parser = argparse.ArgumentParser()
    
    # Environment
    parser.add_argument('--drones', type=int, default=5)
    parser.add_argument('--nodes', type=int, default=30)
    parser.add_argument('--bounds', nargs=3, type=float, default=[500, 500, 200])
    
    # Physics (NEW!)
    parser.add_argument('--physics', action='store_true', default=True)
    parser.add_argument('--no-physics', dest='physics', action='store_false')
    parser.add_argument('--comm-physics', action='store_true', default=True)
    parser.add_argument('--no-comm-physics', dest='comm_physics', action='store_false')
    parser.add_argument('--energy-physics', action='store_true', default=True)
    parser.add_argument('--no-energy-physics', dest='energy_physics', action='store_false')
    
    # Attention (NEW!)
    parser.add_argument('--attention', action='store_true', default=False)
    parser.add_argument('--no-attention', dest='attention', action='store_false')
    parser.add_argument('--n-heads', type=int, default=4)
    parser.add_argument('--embed-dim', type=int, default=64)
    
    # K-NN fallback
    parser.add_argument('--k-neighbors', type=int, default=5)
    
    # Training
    parser.add_argument('--timesteps', type=int, default=5_000_000)
    parser.add_argument('--log-dir', type=str, default='models/ippo_v5')
    
    return parser.parse_args()

def main():
    args = parse_args()
    
    env = NetworkAwareIoTEnv(
        n_drones=args.drones,
        n_nodes=args.nodes,
        bounds=tuple(args.bounds),
        enable_physics=args.physics,
        enable_comm_physics=args.comm_physics,
        enable_energy_physics=args.energy_physics,
        use_attention=args.attention,
        n_attention_heads=args.n_heads,
        embed_dim=args.embed_dim,
        k_nearest_drones=args.k_neighbors,
    )
    
    # Custom policy if using attention
    if args.attention:
        from attention_policy import AttentionPolicy
        policy_kwargs = dict(
            features_extractor_class=AttentionPolicy,
            features_extractor_kwargs=dict(
                embed_dim=args.embed_dim,
                n_heads=args.n_heads,
            )
        )
    else:
        policy_kwargs = dict(
            net_arch=[256, 256, 128]  # Standard MLP
        )
    
    model = PPO(
        "MultiInputPolicy" if args.attention else "MlpPolicy",
        env,
        policy_kwargs=policy_kwargs,
        # ... other hyperparameters
    )
    
    model.learn(total_timesteps=args.timesteps)
```

### **Usage Examples**

```bash
# V5 with full physics + attention (recommended)
python ippo_v5.py \
  --drones 10 \
  --nodes 50 \
  --bounds 750 750 250 \
  --physics \
  --attention \
  --n-heads 4

# V4-like (physics, no attention)
python ippo_v5.py \
  --drones 5 \
  --nodes 30 \
  --physics \
  --no-attention \
  --k-neighbors 5

# V3-like (no physics, k-NN)
python ippo_v5.py \
  --no-physics \
  --no-attention \
  --k-neighbors 5

# Ablation: Only communication physics
python ippo_v5.py \
  --physics \
  --comm-physics \
  --no-energy-physics \
  --attention

# Large-scale test
python ippo_v5.py \
  --drones 25 \
  --nodes 100 \
  --bounds 1500 1500 400 \
  --attention \
  --n-heads 8
```

---

## 6. Ablation Matrix

V5 enables comprehensive ablation studies:

| Config | Physics | Comm | Energy | Attention | Use Case |
|--------|---------|------|--------|-----------|----------|
| V3 Baseline | ❌ | ❌ | ❌ | ❌ | Baseline comparison |
| V4 Baseline | ✅ | ✅ | ✅ | ❌ | Physics without attention |
| Comm Only | ✅ | ✅ | ❌ | ❌ | Isolate communication impact |
| Energy Only | ✅ | ❌ | ✅ | ❌ | Isolate energy impact |
| Attention Only | ❌ | ❌ | ❌ | ✅ | Isolate attention benefit |
| **V5 Full** | ✅ | ✅ | ✅ | ✅ | **Complete system** |

---

## 7. Expected Performance

### **Scalability (Number of Drones)**

| Architecture | 3 Drones | 5 Drones | 10 Drones | 25 Drones |
|--------------|----------|----------|-----------|-----------|
| K-NN (V4) | ✅ Good | ✅ Good | ⚠️ Degrades | ❌ Fails |
| Attention (V5) | ✅ Good | ✅ Good | ✅ Good | ✅ Good |

**Why**: K-NN fixed at k=5 can't handle 25-agent coordination.

### **Sample Efficiency**

| Method | Steps to 80% CR | Improvement |
|--------|-----------------|-------------|
| V4 K-NN | 2.0M steps | Baseline |
| V5 Attention | 1.4M steps | **30% faster** |

**Why**: Attention focuses on relevant entities, reduces exploration space.

### **Final Performance (5 Drones, 30 Nodes)**

| Metric | V3 | V4 | V5 (Expected) |
|--------|----|----|---------------|
| Collection Rate | 96% | 82% | **88%** |
| IL Rate | 3.6% | 8.2% | **6.5%** |
| Avg AoI | 1.0 | 2.7 | **2.1** |

**Why**: Attention + physics = better coordination despite constraints.

---

## 8. Implementation Checklist

- [ ] **Core Environment** (`decentralized_env_v5.py`)
  - [ ] Configurable physics flags
  - [ ] Attention observation encoding
  - [ ] Dict observation space
  - [ ] Configurable bounds with auto-scaling
  - [ ] Backward compatibility mode (flat obs)

- [ ] **Attention Module** (`attention_policy.py`)
  - [ ] Multi-head attention implementation
  - [ ] Masking for variable-size inputs
  - [ ] SB3 integration (custom feature extractor)

- [ ] **Training Scripts**
  - [ ] `ippo_v5.py` with all flags
  - [ ] `sac_v5.py` (attention + off-policy)
  - [ ] `td3_v5.py`
  - [ ] `ddpg_v5.py`

- [ ] **Testing**
  - [ ] Unit tests for attention module
  - [ ] Integration tests (all flag combinations)
  - [ ] Scalability tests (3-25 drones)
  - [ ] Backward compatibility tests (V3/V4 behavior)

- [ ] **Documentation**
  - [ ] This document (ARCHITECTURE_V5.md)
  - [ ] Training guide with examples
  - [ ] API reference

---

## 9. Migration Path

### **From V4 to V5**

**Minimal changes**:
```python
# V4 code
env = NetworkAwareIoTEnv(n_drones=5, n_nodes=30)

# V5 equivalent (same behavior)
env = NetworkAwareIoTEnv(
    n_drones=5, 
    n_nodes=30,
    use_attention=False,  # Use k-NN like V4
    enable_physics=True   # Physics enabled
)
```

**Enable attention**:
```python
env = NetworkAwareIoTEnv(
    n_drones=5,
    n_nodes=30,
    use_attention=True,   # NEW: Use attention
    n_attention_heads=4,
    embed_dim=64,
)
```

### **Training Script Migration**

```bash
# Old V4 command
python ippo_v4.py --drones 5 --nodes 30 --timesteps 5000000

# New V5 equivalent (K-NN mode)
python ippo_v5.py --drones 5 --nodes 30 --timesteps 5000000 --no-attention

# New V5 with attention
python ippo_v5.py --drones 5 --nodes 30 --timesteps 5000000 --attention
```

---

## Summary

**V5 = Modular + Scalable + Attention-Based**

**Key Features**:
1. ✅ **Flaggable physics models** - Enable/disable at runtime
2. ✅ **Attention mechanism** - Learned importance weights, variable-size inputs
3. ✅ **Configurable environment bounds** - Test different arena sizes
4. ✅ **Backward compatible** - Can emulate V3 or V4 behavior
5. ✅ **Scalable** - Handles 3-50 drones without retraining

**For Research**:
- Complete ablation matrix (8 configurations)
- Scalability studies (3, 5, 10, 15, 25 drones)
- Architecture comparison (K-NN vs Attention)
- Physics impact analysis (each component isolated)

**Ready for IEEE VTS Special Issue on LAWN 2026! 🚀**
