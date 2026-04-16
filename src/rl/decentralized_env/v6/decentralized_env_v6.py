"""
V6 Environment: V4 + Mobile IoT Nodes

Extends V4 with:
- Gauss-Markov or Random Waypoint mobility for IoT nodes
- Adaptive k-nearest observations for scalability
- Modular config: --comms [sinr|base], --energy [rotary|base], --node-mobility [true|false]
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional

# Import v4 as base
from decentralized_env_v4 import NetworkAwareIoTEnv as V4Env, IoTNode as V4Node, Drone, DroneMessage
from utils import create_mobility_model


@dataclass
class IoTNode(V4Node):
    """V6: IoTNode with optional mobility"""
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    mobility_model: Optional[object] = None
    
    def step_mobility(self, dt: float = 1.0):
        """Update position according to mobility model"""
        if self.mobility_model is not None:
            self.pos, self.velocity = self.mobility_model.update(self.pos, self.velocity, dt)
    
    @property
    def is_mobile(self) -> bool:
        return self.mobility_model is not None


class MobileIoTEnv(V4Env):
    """
    V6: V4 environment with mobile IoT nodes.
    
    New Args:
        comms_model: 'sinr' or 'base' (replaces enable_communication_failures)
        energy_model: 'rotary' or 'base' (replaces enable_realistic_energy)
        enable_mobility: Enable mobile nodes
        mobility_model: 'gauss-markov', 'random-waypoint', or 'static'
        node_max_speed: Max node velocity (m/s)
        mobility_params: Dict with model-specific params
    """
    
    def __init__(
        self,
        n_drones: int = 5,
        n_nodes: int = 30,
        bounds: Tuple[float, float, float] = (500, 500, 200),
        max_steps: int = 500,
        packet_ttl: int = 100,
        comm_range: float = 300.0,
        collection_range: float = 100.0,
        seed: int = 0,
        
        # V6 NEW: Modular configuration
        comms_model: str = 'base',  # 'sinr' or 'base'
        energy_model: str = 'base',  # 'rotary' or 'base'
        
        # V6 NEW: Mobility
        enable_mobility: bool = False,
        mobility_model: str = 'gauss-markov',
        node_max_speed: float = 2.0,
        mobility_params: Optional[Dict] = None,
    ):
        # Map new args to v4 args
        enable_comm_failures = (comms_model == 'sinr')
        enable_realistic_energy = (energy_model == 'rotary')
        
        # Initialize v4 base
        super().__init__(
            n_drones=n_drones,
            n_nodes=n_nodes,
            bounds=bounds,
            max_steps=max_steps,
            packet_ttl=packet_ttl,
            comm_range=comm_range,
            collection_range=collection_range,
            seed=seed,
            enable_communication_failures=enable_comm_failures,
            enable_realistic_energy=enable_realistic_energy,
        )
        
        # V6 specific config
        self.comms_model_type = comms_model
        self.energy_model_type = energy_model
        self.enable_mobility = enable_mobility and mobility_model != 'static'
        self.mobility_model_type = mobility_model if self.enable_mobility else 'static'
        self.node_max_speed = node_max_speed
        self.mobility_params = mobility_params or {}
        
        # V6: Adaptive k-nearest for scalability
        self.k_nodes = min(max(10, n_nodes // 15), 50)
        
        # Calculate observation dimension (ALWAYS set this)
        # Static (mobility=False): 10 + 30 + (k_nodes × 7) + 5 = 115 (for k=10)
        # Mobile (mobility=True):  10 + 30 + (k_nodes × 8) + 5 = 125 (for k=10)
        node_features = 8 if self.enable_mobility else 7
        self._obs_dim = 10 + (5 * 6) + (self.k_nodes * node_features) + 5
        
        # Add mobility stats
        self.network_stats['avg_node_speed'] = 0.0
        self.network_stats['mobile_nodes_count'] = 0
    
    def reset(self) -> List[np.ndarray]:
        """Reset with mobile node initialization"""
        obs = super().reset()
        
        # Replace static nodes with mobile nodes
        if self.enable_mobility:
            new_nodes = []
            for i, node in enumerate(self.nodes):
                # Create mobility model
                mob_model = create_mobility_model(
                    self.mobility_model_type,
                    max_speed=self.node_max_speed,
                    bounds=self.bounds,
                  seed=self.rng.integers(0, 1000000),
                    **self.mobility_params
                )
                
                # Initialize velocity
                if hasattr(mob_model, 'initialize_velocity'):
                    velocity = mob_model.initialize_velocity()
                else:
                    velocity = mob_model.initialize_velocity(node.pos)
                
                # Create mobile node
                mobile_node = IoTNode(
                    id=node.id,
                    pos=node.pos,
                    buffer=node.buffer,
                    capacity=node.capacity,
                    gen_rate=node.gen_rate,
                    priority=node.priority,
                    velocity=velocity,
                    mobility_model=mob_model
                )
                new_nodes.append(mobile_node)
            
            self.nodes = new_nodes
            self.network_stats['mobile_nodes_count'] = len(self.nodes)
        
        return obs
    
    def step(self, actions: np.ndarray) -> Tuple[List[np.ndarray], List[float], bool, Dict]:
        """Step with mobility update"""
        # V6 NEW: Update node positions BEFORE everything else
        if self.enable_mobility:
            for node in self.nodes:
                node.step_mobility(dt=1.0)
        
        # Call v4 step (handles everything else)
        obs, rewards, done, info = super().step(actions)
        
        # V6: Update mobility metrics
        if self.enable_mobility:
            speeds = [np.linalg.norm(n.velocity[:2]) for n in self.nodes if n.is_mobile]
            if speeds:
                self.network_stats['avg_node_speed'] = np.mean(speeds)
                info['avg_node_speed'] = self.network_stats['avg_node_speed']
        
        # V6: Add config to info
        info['config'] = {
            'comms_model': self.comms_model_type,
            'energy_model': self.energy_model_type,
            'mobility_model': self.mobility_model_type,
            'node_max_speed': self.node_max_speed,
        }
        
        return obs, rewards, done, info
    
    def _get_obs(self, drone: Drone, messages: Optional[Dict] = None) -> np.ndarray:
        """V6: Enhanced observations with node velocity"""
        if not self.enable_mobility:
            # Static mode: use v4 observations
            return super()._get_obs(drone, messages)
        
        # Build observation with mobility awareness
        obs = []
        
        # 1. Own state (10 dims) - same as v4
        norm_pos = (drone.pos - self.bounds / 2) / (self.bounds / 2)
        obs.extend([
            norm_pos[0], norm_pos[1], norm_pos[2],
            drone.energy / drone.max_energy,
            self.step_count / self.max_steps,
            1.0 if drone.alive else 0.0,
            float(drone.target_node_id) / max(1, self.n_nodes) if drone.target_node_id >= 0 else -1.0,
            drone.total_energy_consumed / drone.max_energy,
            0.0, 0.0
        ])
        
        # 2. Nearby drones (5 × 6) - same as v4
        drone_messages = messages.get(drone.id, []) if messages else []
        drone_feats = []
        for msg in drone_messages:
            rel_pos = (msg.pos - drone.pos) / 200.0
            dist = np.linalg.norm(rel_pos)
            drone_feats.append((dist, [
                rel_pos[0], rel_pos[1], rel_pos[2],
                msg.energy / 1000.0,
                float(msg.target_node_id) / max(1, self.n_nodes) if msg.target_node_id >= 0 else -1.0,
                min(msg.eta_to_target / 10.0, 1.0)
            ]))
        drone_feats.sort(key=lambda x: x[0])
        for _, feats in drone_feats[:5]:
            obs.extend(feats)
        for _ in range(5 - len(drone_feats[:5])):
            obs.extend([0, 0, 0, 0, 0, 0])
        
        # 3. Nearby nodes (k_nodes × 8) - V6: +1 for velocity_x
        node_feats = []
        for node in self.nodes:
            rel_pos = (node.pos - drone.pos) / 200.0
            dist = np.linalg.norm(rel_pos)
            
            others_targeting = 0
            if messages:
                for msg in drone_messages:
                    if msg.target_node_id == node.id:
                        others_targeting += 1
            
            score = dist / max(0.1, node.urgency + 0.1)
            
            # V6 NEW: Add normalized velocity
            node_vel_x = node.velocity[0] / self.node_max_speed if hasattr(node, 'velocity') else 0.0
            
            node_feats.append((score, [
                rel_pos[0], rel_pos[1], rel_pos[2],
                node.urgency,
                node.priority / 2.0,
                float(self.step_count - node.last_visited_time) / max(1, self.step_count),
                float(others_targeting) / max(1, self.n_drones),
                node_vel_x  # V6 NEW
            ]))
        
        node_feats.sort(key=lambda x: x[0])
        for _, feats in node_feats[:self.k_nodes]:
            obs.extend(feats)
        for _ in range(self.k_nodes - len(node_feats[:self.k_nodes])):
            obs.extend([0, 0, 0, 0, 0, 0, 0, 0])  # 8 zeros
        
        # 4. Network stats (5 dims) - same as v4
        obs.extend([
            self.network_stats['avg_buffer_fill'],
            len(self.network_stats['critical_nodes']) / max(1, self.n_nodes),
            self.network_stats['collection_rate'],
            float(self.network_stats['total_expired']) / max(1, self.network_stats['total_generated'] + 1),
            self.network_stats['avg_energy_remaining'],
        ])
        
        return np.array(obs, dtype=np.float32)


# Test
if __name__ == '__main__':
    print("="*60)
    print("V6 Mobile IoT Environment Test")
    print("="*60)
    
    # Test 1: Static (v4-equivalent)
    print("\n[Test 1] Static baseline")
    env_static = MobileIoTEnv(
        n_drones=3, n_nodes=10, max_steps=20,
        comms_model='base', energy_model='base',
        enable_mobility=False
    )
    obs = env_static.reset()
    print(f"✓ Obs shape: {obs[0].shape}, Mobility: {env_static.enable_mobility}")
    
    # Test 2: Mobile Gauss-Markov
    print("\n[Test 2] Mobile Gauss-Markov")
    env_mobile = MobileIoTEnv(
        n_drones=3, n_nodes=10, max_steps=20,
        comms_model='base', energy_model='base',
        enable_mobility=True, mobility_model='gauss-markov',
        node_max_speed=2.0, mobility_params={'alpha': 0.75, 'mean_speed': 1.0}
    )
    obs = env_mobile.reset()
    print(f"✓ Obs shape: {obs[0].shape}, Mobile nodes: {env_mobile.network_stats['mobile_nodes_count']}")
    
    # Run steps
    for step in range(10):
        actions = [np.random.uniform(-1, 1, 3) for _ in range(3)]
        obs, rewards, done, info = env_mobile.step(actions)
    
    print(f"✓ Avg node speed: {info.get('avg_node_speed', 0):.2f} m/s")
    print(f"✓ Collection rate: {info['collection_rate']:.1%}")
    
    print("\n" + "="*60)
    print("✓ All V6 tests passed!")
    print("="*60)
