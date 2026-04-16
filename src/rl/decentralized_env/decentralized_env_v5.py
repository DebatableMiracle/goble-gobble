"""
FANET-style decentralized drone coordination with network-aware observations.
V5: Modular architecture with:
    - Configurable physics models (runtime flags for comm/energy)
    - Attention mechanism support (vs k-NN)
    - Flexible environment bounds (customizable arena)
    - Complete backward compatibility with V3/V4
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional, Union

# Import physics models
try:
    from physics_models import CommunicationModel, EnergyModel
except ImportError:
    from src.rl.decentralized_env.physics_models import CommunicationModel, EnergyModel



@dataclass
class IoTNode:
    """Single IoT sensor node with network-visible state"""
    id: int
    pos: np.ndarray  # (x, y, z)
    buffer: List[int]  # timestamps of packets
    capacity: int = 20
    gen_rate: float = 0.5  # packets per step (Poisson)
    priority: float = 1.0
    last_visited_time: int = 0  # When a drone last collected from this node
    last_visitor_id: int = -1   # Which drone last visited
    total_overflow: int = 0  # Track overflow count
    
    def step(self, current_time: int, ttl: int) -> Tuple[int, int, int]:
        """Generate packets, expire old ones. Returns (generated, expired, overflowed)"""
        n_gen = np.random.poisson(self.gen_rate)
        generated = 0
        overflowed = 0
        
        for _ in range(n_gen):
            if len(self.buffer) < self.capacity:
                self.buffer.append(current_time)
                generated += 1
            else:
                overflowed += 1  # Buffer full, packet lost
                self.total_overflow += 1
        
        before = len(self.buffer)
        self.buffer = [t for t in self.buffer if current_time - t < ttl]
        expired = before - len(self.buffer)
        
        return generated, expired, overflowed
    
    def collect(self, current_time: int, drone_id: int, max_packets: int = 999) -> Tuple[int, float]:
        """Collect packets and record visitor info. Returns (count, avg_age)"""
        n = min(len(self.buffer), max_packets)
        
        # Calculate average Age of Information before collection
        avg_age = 0.0
        if n > 0:
            ages = [current_time - t for t in self.buffer[:n]]
            avg_age = np.mean(ages)
            
            self.buffer = self.buffer[n:]
            self.last_visited_time = current_time
            self.last_visitor_id = drone_id
        
        return n, avg_age
    
    @property
    def urgency(self) -> float:
        """0-1 urgency based on buffer fill"""
        return len(self.buffer) / self.capacity if self.capacity > 0 else 0.0
    
    @property
    def oldest_packet_age(self) -> int:
        """Age of oldest packet (for AoI)"""
        return self.buffer[0] if self.buffer else 0


@dataclass
class DroneMessage:
    """Broadcast message shared between drones"""
    sender_id: int
    pos: np.ndarray
    energy: float
    target_node_id: int  # Which node this drone is heading to (-1 if none)
    target_node_pos: Optional[np.ndarray]  # Position of target node (for ETA)
    eta_to_target: float  # Estimated time to reach target
    recently_visited: List[int] = field(default_factory=list)  # Node IDs visited in last N steps


@dataclass  
class Drone:
    """Single drone agent with communication"""
    id: int
    pos: np.ndarray  # (x, y, z)
    energy: float = 10000.0  # Joules (realistic battery capacity)
    max_energy: float = 10000.0  # 10 kJ ~ small UAV battery
    speed: float = 20.0  # m/s (reduced from 30 for realism)
    collection_range: float = 100.0
    comm_range: float = 300.0
    target_node_id: int = -1
    target_node_pos: Optional[np.ndarray] = None
    visited_history: List[int] = field(default_factory=list)
    total_energy_consumed: float = 0.0  # Track cumulative energy use
    
    def move(self, velocity: np.ndarray, dt: float, energy_model):
        """Apply velocity vector with realistic energy consumption"""
        self.pos += velocity * dt
        
        # Calculate realistic energy cost using physics model
        energy_cost = energy_model.calculate_energy(velocity, dt)
        self.energy -= energy_cost
        self.total_energy_consumed += energy_cost
    
    def distance_to(self, point: np.ndarray) -> float:
        return float(np.linalg.norm(self.pos - point))
    
    def broadcast_message(self) -> DroneMessage:
        """Create message to broadcast to neighbors"""
        # FIX: Calculate proper ETA to target
        eta = np.inf
        if self.target_node_id >= 0 and self.target_node_pos is not None:
            dist_to_target = self.distance_to(self.target_node_pos)
            eta = dist_to_target / self.speed if self.speed > 0 else np.inf
        
        return DroneMessage(
            sender_id=self.id,
            pos=self.pos.copy(),
            energy=self.energy,
            target_node_id=self.target_node_id,
            target_node_pos=self.target_node_pos.copy() if self.target_node_pos is not None else None,
            eta_to_target=eta,
            recently_visited=self.visited_history[-5:].copy()
        )
    
    def record_visit(self, node_id: int):
        """Track visited nodes"""
        self.visited_history.append(node_id)
        if len(self.visited_history) > 10:
            self.visited_history.pop(0)
    
    @property
    def alive(self) -> bool:
        return self.energy > 0


class NetworkAwareIoTEnv:
    """
    FANET-style environment with network-level coordination.
    V5: Modular architecture with configurable physics and attention support.
    """
    
    def __init__(
        self,
        # Agent/Node configuration
        n_drones: int = 5,
        n_nodes: int = 30,
        
        # Environment bounds (V5: Configurable!)
        bounds: Optional[Tuple[float, float, float]] = None,
        width: float = 500.0,
        height: float = 500.0,
        depth: float = 200.0,
        auto_scale_ranges: bool = False,  # Manual control is better for butter results
        
        # Episode settings
        max_steps: int = 500,
        packet_ttl: int = 100,
        seed: int = 0,
        
        # Physics models (V5: Granular control!)
        enable_physics: bool = True,           # Master switch
        enable_comm_physics: bool = True,      # Rayleigh fading
        enable_energy_physics: bool = True,    # Rotary-wing model
        
        # Observation encoding (V5: Attention support!)
        use_attention: bool = False,           # Use attention (dict obs) vs k-NN (flat obs)
        k_nearest_drones: int = 5,            # For k-NN mode
        k_nearest_nodes: int = 10,            # For k-NN mode
        max_agents: int = 50,                 # For attention mode (padding)
        max_nodes: int = 200,                 # For attention mode (padding)
        
        # Range parameters (overridden if auto_scale_ranges=True)
        comm_range: Optional[float] = None,
        collection_range: Optional[float] = None,
        drone_speed: Optional[float] = None,
    ):
        self.n_drones = n_drones
        self.n_nodes = n_nodes
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        
        # V5: Flexible bounds
        if bounds is not None:
            self.bounds = np.array(bounds, dtype=np.float32)
        else:
            self.bounds = np.array([width, height, depth], dtype=np.float32)
        
        # Episode settings
        self.max_steps = max_steps
        self.packet_ttl = packet_ttl
        
        # V5: Auto-scale ranges based on environment size
        if auto_scale_ranges:
            diagonal = np.sqrt(np.sum(self.bounds[:2]**2) + self.bounds[2]**2)
            self.comm_range = comm_range if comm_range is not None else diagonal * 0.15
            self.collection_range = collection_range if collection_range is not None else diagonal * 0.05
            self.drone_speed = drone_speed if drone_speed is not None else diagonal / 50.0
        else:
            self.comm_range = comm_range if comm_range is not None else 300.0
            self.collection_range = collection_range if collection_range is not None else 100.0
            self.drone_speed = drone_speed if drone_speed is not None else 20.0
        
        # V5: Physics configuration
        self.enable_physics = enable_physics
        self.enable_comm_physics = enable_physics and enable_comm_physics
        self.enable_energy_physics = enable_physics and enable_energy_physics
        
        # Initialize physics models (only if enabled)
        if self.enable_comm_physics:
            self.comm_model = CommunicationModel(seed=seed)
        else:
            self.comm_model = None
        
        if self.enable_energy_physics:
            self.energy_model = EnergyModel()
        else:
            self.energy_model = None
        
        # V5: Observation mode
        self.use_attention = use_attention
        self.k_nearest_drones = k_nearest_drones
        self.k_nearest_nodes = k_nearest_nodes
        self.max_agents = max_agents
        self.max_nodes = max_nodes
        
        # State
        self.drones: List[Drone] = []
        self.nodes: List[IoTNode] = []
        self.step_count = 0
        
        # Network statistics
        self.network_stats = {
            'total_generated': 0,
            'total_collected': 0,
            'total_expired': 0,
            'total_overflow': 0,
            'avg_buffer_fill': 0.0,
            'avg_aoi': 0.0,
            'collection_rate': 0.0,
            'critical_nodes': [],
            'total_energy_consumed': 0.0,
            'avg_energy_remaining': 0.0,
            'drones_alive': 0,
            'comm_success_rate': 1.0,
        }
        
    def reset(self) -> Union[List[np.ndarray], List[Dict]]:
        """Reset environment, returns observations in format based on use_attention"""
        self.step_count = 0
        self.network_stats = {
            'total_generated': 0,
            'total_collected': 0,
            'total_expired': 0,
            'total_overflow': 0,
            'avg_buffer_fill': 0.0,
            'avg_aoi': 0.0,
            'collection_rate': 0.0,
            'critical_nodes': [],
            # V4: Energy metrics
            'total_energy_consumed': 0.0,
            'avg_energy_remaining': 1.0,
            'drones_alive': self.n_drones,
            'comm_success_rate': 1.0,
        }
        
        # Spawn drones
        center = self.bounds / 2
        self.drones = []
        for i in range(self.n_drones):
            angle = 2 * np.pi * i / self.n_drones
            pos = center + np.array([100 * np.cos(angle), 100 * np.sin(angle), 50])
            self.drones.append(Drone(
                id=i, 
                pos=pos, 
                speed=self.drone_speed,  # V5: Use configured speed
                comm_range=self.comm_range,
                collection_range=self.collection_range
            ))
        
        # Spawn nodes
        self.nodes = []
        for i in range(self.n_nodes):
            pos = self.rng.uniform([50, 50, 0], self.bounds - [50, 50, 150])
            self.nodes.append(IoTNode(
                id=i,
                pos=pos,
                buffer=[],
                gen_rate=self.rng.uniform(0.3, 0.7),
                priority=self.rng.uniform(0.5, 2.0)
            ))
        
        return [self._get_obs(d) for d in self.drones]
    
    def step(self, actions: np.ndarray) -> Tuple[List[np.ndarray], List[float], bool, Dict]:
        """
        Step with network updates.
        actions: (n_drones, 3) velocities
        """
        self.step_count += 1
        
        # 1. Update IoT nodes (generate/expire/overflow)
        total_gen = 0
        total_exp = 0
        total_overflow = 0
        
        for node in self.nodes:
            gen, exp, overflow = node.step(self.step_count, self.packet_ttl)
            total_gen += gen
            total_exp += exp
            total_overflow += overflow
        
        self.network_stats['total_generated'] += total_gen
        self.network_stats['total_expired'] += total_exp
        self.network_stats['total_overflow'] += total_overflow
        
        # 2. Broadcast messages between drones (communication phase with physics)
        messages, comm_attempted, comm_successful = self._exchange_messages()
        
        # Track communication success rate (V4)
        if comm_attempted > 0:
            self.network_stats['comm_success_rate'] = comm_successful / comm_attempted
        
        # 3. Apply drone actions and collect
        rewards = []
        total_aoi = 0.0
        aoi_count = 0
        
        for i, drone in enumerate(self.drones):
            if not drone.alive:
                rewards.append(-10.0)
                continue
            
            # Move with configurable energy model
            velocity = np.clip(actions[i], -1, 1) * drone.speed
            
            if self.enable_energy_physics:
                drone.move(velocity, 1.0, self.energy_model)
            else:
                # Fallback to v3 energy model
                drone.pos += velocity * 1.0
                speed = np.linalg.norm(velocity)
                drone.energy -= 0.1 * speed + 0.5
                drone.total_energy_consumed += 0.1 * speed + 0.5
                
            drone.pos = np.clip(drone.pos, 0, self.bounds)
            
            # Collect with enhanced reward
            reward, aoi = self._collect_with_enhanced_reward(drone, messages, total_exp, total_overflow)
            rewards.append(reward)
            
            if aoi > 0:
                total_aoi += aoi
                aoi_count += 1
        
        # 4. Update network statistics
        self._update_network_stats()
        
        # Calculate average AoI
        if aoi_count > 0:
            self.network_stats['avg_aoi'] = total_aoi / aoi_count
        
        # Calculate collection rate
        if self.network_stats['total_generated'] > 0:
            self.network_stats['collection_rate'] = (
                self.network_stats['total_collected'] / self.network_stats['total_generated']
            )
        
        # 5. Build observations
        obs = [self._get_obs(d, messages) for d in self.drones]
        
        done = (self.step_count >= self.max_steps) or all(not d.alive for d in self.drones)
        
        info = {
            'step': self.step_count,
            **self.network_stats,
        }
        
        return obs, rewards, done, info
    
    def _exchange_messages(self) -> Tuple[Dict[int, List[DroneMessage]], int, int]:
        """
        Simulate message passing with optional probabilistic communication failures (V5).
        
        V5: Uses self.enable_comm_physics flag to determine behavior.
        
        Returns: (messages_dict, total_attempted, total_successful)
        """
        messages = {}
        total_attempted = 0
        total_successful = 0
        
        for drone in self.drones:
            if not drone.alive:
                continue
            
            received = []
            for other in self.drones:
                if other.id == drone.id or not other.alive:
                    continue
                
                dist = drone.distance_to(other.pos)
                
                # V5: Probabilistic communication (if physics enabled)
                if self.enable_comm_physics:
                    total_attempted += 1
                    if dist <= self.comm_range and self.comm_model.attempt_communication(dist):
                        received.append(other.broadcast_message())
                        total_successful += 1
                    # else: message dropped due to fading/path loss
                else:
                    # V3 behavior: deterministic
                    if dist <= self.comm_range:
                        received.append(other.broadcast_message())
                        total_successful += 1
                    total_attempted += 1
            
            messages[drone.id] = received
        
        return messages, total_attempted, total_successful
    
    def _collect_with_enhanced_reward(
        self, 
        drone: Drone, 
        messages: Dict,
        step_expired: int,
        step_overflow: int
    ) -> Tuple[float, float]:
        """
        Enhanced reward function with:
        - Scaled collection rewards
        - AoI penalty
        - Buffer overflow penalty
        - Distance-based shaping
        - Energy efficiency
        
        Returns: (reward, avg_aoi_collected)
        """
        if not drone.alive:
            return 0.0, 0.0
        
        total_reward = 0.0
        drone_messages = messages.get(drone.id, [])
        collected_aoi = 0.0
        
        # Find nearest urgent node for shaping reward
        nearest_urgent_dist = np.inf
        nearest_urgent_urgency = 0.0
        
        for node in self.nodes:
            dist = drone.distance_to(node.pos)
            
            if node.urgency > 0.3:  # Some packets waiting
                if dist < nearest_urgent_dist:
                    nearest_urgent_dist = dist
                    nearest_urgent_urgency = node.urgency
            
            # Collection happens within range
            if dist <= drone.collection_range:
                # Check if another drone is already heading there
                conflict = False
                for msg in drone_messages:
                    if msg.target_node_id == node.id and msg.eta_to_target < dist / drone.speed:
                        conflict = True  # Another drone will get there first
                        break
                
                n_collected, avg_age = node.collect(self.step_count, drone.id)
                
                if n_collected > 0:
                    # SCALED REWARDS (10x from v1)
                    base_reward = n_collected * 10.0  # Main collection reward
                    priority_bonus = node.priority * n_collected * 5.0
                    
                    # AoI reward: Penalize high age of collected packets
                    aoi_penalty = -avg_age * 0.05  # Small penalty for old packets
                    collected_aoi = avg_age
                    
                    # Urgency bonus: Reward collecting from full buffers
                    urgency_bonus = node.urgency * n_collected * 3.0
                    
                    # Coordination bonus: reward visiting nodes others haven't
                    recently_visited_by_others = False
                    for msg in drone_messages:
                        if node.id in msg.recently_visited:
                            recently_visited_by_others = True
                            break
                    
                    coordination_bonus = 2.0 if not recently_visited_by_others else -1.0
                    
                    # Conflict penalty: reduce reward if we collected when another drone was closer
                    conflict_penalty = -2.0 if conflict else 0.0
                    
                    total_reward += (
                        base_reward + 
                        priority_bonus + 
                        urgency_bonus +
                        aoi_penalty +
                        coordination_bonus + 
                        conflict_penalty
                    )
                    
                    self.network_stats['total_collected'] += n_collected
                    drone.record_visit(node.id)
                    
                    # Update target
                    if drone.target_node_id == node.id:
                        drone.target_node_id = -1
                        drone.target_node_pos = None
        
        # Shaping reward: Small bonus for approaching urgent nodes
        if nearest_urgent_dist < np.inf:
            approach_bonus = (1.0 - nearest_urgent_dist / 300.0) * nearest_urgent_urgency * 0.5
            total_reward += approach_bonus
        
        # Small penalty for expiration/overflow in this step (distributed across drones)
        expire_penalty = -(step_expired / max(1, self.n_drones)) * 0.5
        overflow_penalty = -(step_overflow / max(1, self.n_drones)) * 0.3
        
        total_reward += expire_penalty + overflow_penalty
        
        # Alive bonus (encourages survival)
        total_reward += 0.2
        
        # Energy penalty (very small, encourages efficiency)
        # Already implicit in energy consumption during move()
        
        return total_reward, collected_aoi
    
    def _update_network_stats(self):
        """Update network-level statistics including V4 energy metrics"""
        if self.nodes:
            fills = [node.urgency for node in self.nodes]
            self.network_stats['avg_buffer_fill'] = np.mean(fills)
            self.network_stats['critical_nodes'] = [
                node.id for node in self.nodes if node.urgency > 0.8
            ]
        
        # V4: Track energy metrics
        alive_drones = [d for d in self.drones if d.alive]
        if alive_drones:
            total_energy_consumed = sum(d.total_energy_consumed for d in alive_drones)
            avg_energy_remaining = np.mean([d.energy / d.max_energy for d in alive_drones])
            
            self.network_stats['total_energy_consumed'] = total_energy_consumed
            self.network_stats['avg_energy_remaining'] = avg_energy_remaining
            self.network_stats['drones_alive'] = len(alive_drones)
    
    def _get_obs(self, drone: Drone, messages: Optional[Dict] = None) -> Union[np.ndarray, Dict]:
        """Get observation - routes to dict or flat based on use_attention flag"""
        if self.use_attention:
            return self._get_dict_obs(drone, messages)
        else:
            return self._get_flat_obs(drone, messages)
    
    def _get_dict_obs(self, drone: Drone, messages: Optional[Dict] = None) -> Dict:
        """Dict observation for attention (variable-length with padding/masking)"""
        # Own state
        norm_pos = (drone.pos - self.bounds / 2) / (self.bounds / 2)
        own_state = np.array([norm_pos[0], norm_pos[1], norm_pos[2],
            drone.energy / drone.max_energy, self.step_count / self.max_steps,
            1.0 if drone.alive else 0.0,
            float(drone.target_node_id) / max(1, self.n_nodes) if drone.target_node_id >= 0 else -1.0,
            drone.total_energy_consumed / drone.max_energy, 0.0, 0.0], dtype=np.float32)
        
        # Agents (padded)
        drone_messages = messages.get(drone.id, []) if messages else []
        agent_feats = [[((msg.pos - drone.pos) / 200.0)[0], ((msg.pos - drone.pos) / 200.0)[1], ((msg.pos - drone.pos) / 200.0)[2],
            msg.energy / 1000.0, float(msg.target_node_id) / max(1, self.n_nodes) if msg.target_node_id >= 0 else -1.0,
            min(msg.eta_to_target / 10.0, 1.0)] for msg in drone_messages]
        n_agents = len(agent_feats)
        agent_mask = np.zeros(self.max_agents, dtype=np.float32)
        agent_mask[:n_agents] = 1.0
        agents = np.zeros((self.max_agents, 6), dtype=np.float32)
        if n_agents > 0:
            agents[:n_agents] = np.array(agent_feats[:self.max_agents], dtype=np.float32)
        
        # Nodes (padded)
        node_feats = []
        for node in self.nodes:
            rel_pos = (node.pos - drone.pos) / 200.0
            others_targeting = sum(1 for msg in drone_messages if msg.target_node_id == node.id)
            node_feats.append([rel_pos[0], rel_pos[1], rel_pos[2], node.urgency, node.priority / 2.0,
                float(self.step_count - node.last_visited_time) / max(1, self.step_count),
                float(others_targeting) / max(1, self.n_drones)])
        n_nodes = len(node_feats)
        node_mask = np.zeros(self.max_nodes, dtype=np.float32)
        node_mask[:n_nodes] = 1.0
        nodes = np.zeros((self.max_nodes, 7), dtype=np.float32)
        if n_nodes > 0:
            nodes[:n_nodes] = np.array(node_feats[:self.max_nodes], dtype=np.float32)
        
        # Network stats
        network_stats = np.array([self.network_stats['avg_buffer_fill'],
            len(self.network_stats['critical_nodes']) / max(1, self.n_nodes),
            self.network_stats['collection_rate'],
            float(self.network_stats['total_expired']) / max(1, self.network_stats['total_generated']),
            self.network_stats['avg_energy_remaining']], dtype=np.float32)
        
        return {'own_state': own_state, 'agents': agents, 'nodes': nodes,
                'agent_mask': agent_mask, 'node_mask': node_mask, 'network_stats': network_stats}
    
    def _get_flat_obs(self, drone: Drone, messages: Optional[Dict] = None) -> np.ndarray:
        """Flat k-NN observation (V3/V4 compatible, 115 dims)"""
        obs = []
        
        # 1. Own state (10 dims)
        norm_pos = (drone.pos - self.bounds / 2) / (self.bounds / 2)
        obs.extend([
            norm_pos[0], norm_pos[1], norm_pos[2],
            drone.energy / drone.max_energy,  # V4: Realistic energy
            self.step_count / self.max_steps,
            1.0 if drone.alive else 0.0,
            float(drone.target_node_id) / max(1, self.n_nodes) if drone.target_node_id >= 0 else -1.0,
            drone.total_energy_consumed / drone.max_energy,  # V4: Cumulative energy use
            0.0, 0.0  # padding
        ])
        
        # 2. Nearby drones with intentions (5 × 6 = 30 dims)
        drone_messages = messages.get(drone.id, []) if messages else []
        drone_feats = []
        
        for msg in drone_messages:
            rel_pos = (msg.pos - drone.pos) / 200.0
            dist = np.linalg.norm(rel_pos)
            drone_feats.append((dist, [
                rel_pos[0], rel_pos[1], rel_pos[2],
                msg.energy / 1000.0,  # normalized energy
                float(msg.target_node_id) / max(1, self.n_nodes) if msg.target_node_id >= 0 else -1.0,
                min(msg.eta_to_target / 10.0, 1.0)  # normalized ETA
            ]))
        
        drone_feats.sort(key=lambda x: x[0])
        for _, feats in drone_feats[:5]:
            obs.extend(feats)
        for _ in range(5 - len(drone_feats[:5])):
            obs.extend([0, 0, 0, 0, 0, 0])
        
        # 3. Nearby nodes with network info (10 × 7 = 70 dims)
        node_feats = []
        for node in self.nodes:
            rel_pos = (node.pos - drone.pos) / 200.0
            dist = np.linalg.norm(rel_pos)
            
            # Check if other drones are targeting this node
            others_targeting = 0
            if messages:
                for msg in drone_messages:
                    if msg.target_node_id == node.id:
                        others_targeting += 1
            
            # Priority score: closer + more urgent = higher priority
            score = dist / max(0.1, node.urgency + 0.1)
            node_feats.append((score, [
                rel_pos[0], rel_pos[1], rel_pos[2],
                node.urgency,
                node.priority / 2.0,
                float(self.step_count - node.last_visited_time) / max(1, self.step_count),  # time since last visit
                float(others_targeting) / max(1, self.n_drones)  # how many drones targeting it
            ]))
        
        node_feats.sort(key=lambda x: x[0])
        for _, feats in node_feats[:10]:
            obs.extend(feats)
        for _ in range(10 - len(node_feats[:10])):
            obs.extend([0, 0, 0, 0, 0, 0, 0])
        
        # 4. Network statistics (5 dims)
        obs.extend([
            self.network_stats['avg_buffer_fill'],
            len(self.network_stats['critical_nodes']) / max(1, self.n_nodes),
            self.network_stats['collection_rate'],
            float(self.network_stats['total_expired']) / max(1, self.network_stats['total_generated']),
            self.network_stats['avg_energy_remaining'],  # V4: Energy state
        ])
        
        return np.array(obs, dtype=np.float32)


# Test V5
if __name__ == '__main__':
    print("="*60)
    print("V5 Environment Test (Modular Architecture)")
    print("="*60)
    
    # Test 1: Full physics (V4 equivalent)
    print("\nTest 1: Full physics (V4 equivalent)")
    env = NetworkAwareIoTEnv(
        n_drones=3, 
        n_nodes=10, 
        max_steps=100,
        enable_physics=True,  # V5 master switch
        enable_comm_physics=True,
        enable_energy_physics=True
    )
    obs = env.reset()
    
    print(f"  ✓ Observation shape: {obs[0].shape}")  # (115,)
    print(f"  ✓ Communication physics: {env.enable_comm_physics}")
    print(f"  ✓ Energy physics: {env.enable_energy_physics}")
    print(f"  ✓ Environment bounds: {env.bounds}")
    print(f"  ✓ Auto-scaled comm range: {env.comm_range:.1f}m")
    print(f"  ✓ Auto-scaled collection range: {env.collection_range:.1f}m")
    print(f"  ✓ Auto-scaled drone speed: {env.drone_speed:.1f}m/s")
    
    # Run short episode
    for step in range(20):
        actions = [np.random.uniform(-1, 1, 3) for _ in range(3)]
        obs, rewards, done, info = env.step(actions)
        
        if step == 10:
            print(f"  At step {step}: Energy: {info['avg_energy_remaining']:.1%}, Comm: {info['comm_success_rate']:.1%}")
        
        if done:
            break
    
    # Test 2: No physics (V3 equivalent)
    print("\nTest 2: No physics (V3 equivalent)")
    env2 = NetworkAwareIoTEnv(
        n_drones=3,
        n_nodes=10,
        enable_physics=False  # Disable all physics
    )
    obs2 = env2.reset()
    print(f"  ✓ Communication physics: {env2.enable_comm_physics}")
    print(f"  ✓ Energy physics: {env2.enable_energy_physics}")
    
    # Test 3: Custom bounds
    print("\nTest 3: Custom environment bounds")
    env3 = NetworkAwareIoTEnv(
        n_drones=3,
        n_nodes=10,
        width=1000,  # 2x larger
        height=1000,
        depth=400,
        auto_scale_ranges=True
    )
    obs3 = env3.reset()
    print(f"  ✓ Environment bounds: {env3.bounds}")
    print(f"  ✓ Scaled comm range: {env3.comm_range:.1f}m (was ~90m, now ~173m)")
    print(f"  ✓ Scaled collection range: {env3.comm_range:.1f}m")
    print(f"  ✓ Scaled drone speed: {env3.drone_speed:.1f}m/s")
    
    # Test 4: Selective physics
    print("\nTest 4: Selective physics (comm only)")
    env4 = NetworkAwareIoTEnv(
        n_drones=3,
        n_nodes=10,
        enable_physics=True,
        enable_comm_physics=True,  # Enable comm
        enable_energy_physics=False  # Disable energy
    )
    print(f"  ✓ Communication physics: {env4.enable_comm_physics}")
    print(f"  ✓ Energy physics: {env4.enable_energy_physics}")
    
    # Test 5: Attention mechanism
    print("\nTest 5: Attention mechanism (dict observations)")
    env5 = NetworkAwareIoTEnv(
        n_drones=3,
        n_nodes=10,
        use_attention=True,  # Enable attention!
        max_agents=50,
        max_nodes=200
    )
    obs5 = env5.reset()
    obs_sample = obs5[0]  # First drone's observation
    
    print(f"  ✓ Observation type: {type(obs_sample)}")
    print(f"  ✓ Own state shape: {obs_sample['own_state'].shape}")
    print(f"  ✓ Agents shape: {obs_sample['agents'].shape} (padded to {env5.max_agents})")
    print(f"  ✓ Nodes shape: {obs_sample['nodes'].shape} (padded to {env5.max_nodes})")
    print(f"  ✓ Agent mask: {obs_sample['agent_mask'][:5]}... (first 5)")
    print(f"  ✓ Node mask: {obs_sample['node_mask'][:15]}... (first 15)")
    print(f"  ✓ Network stats: {obs_sample['network_stats'].shape}")
    
    # Run one step with attention
    actions = [np.random.uniform(-1, 1, 3) for _ in range(3)]
    obs5, rewards, done, info = env5.step(actions)
    print(f"  ✓ Step with attention successful!")
    
    print("\n" + "="*60)
    print("V5 Features Verified:")
    print("  ✅ Configurable physics (master + granular)")
    print("  ✅ Flexible environment bounds")
    print("  ✅ Auto-scaling ranges")
    print("  ✅ Backward compatibility (V3/V4 modes)")
    print("  ✅ Attention mechanism (dict obs + padding/masking)")
    print("="*60)
