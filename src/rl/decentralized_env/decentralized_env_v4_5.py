"""
FANET-style decentralized drone coordination with network-aware observations.
V4: Physics-based realism with:
    - Rayleigh fading + path loss communication model
    - Rotary-wing UAV energy consumption (Zeng et al., 2019)
    - Probabilistic message failures
    - Realistic energy constraints
    - V4.5: Probabilistic UAV-to-Node data collection (Rayleigh Fading)
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional

# Import physics models
try:
    from physics_models import CommunicationModel, EnergyModel
except ImportError:
    from src.rl.decentralized_env.physics_models import CommunicationModel, EnergyModel



@dataclass
class IoTNode:
    """Single IoT sensor node"""
    id: int
    pos: np.ndarray  # (x, y, z)
    buffer: List[int]  # List of packet timestamps
    gen_rate: float  # packets per step
    priority: float = 1.0
    max_buffer: int = 20
    last_visited_by: int = -1  # which drone last visited
    last_visited_time: int = 0  # when was it last visited
    
    def step(self, current_time: int, ttl: int) -> Tuple[int, int, int]:
        """Generate packets, expire old ones. Returns (generated, expired, overflowed)"""
        n_gen = np.random.poisson(self.gen_rate)
        generated = 0
        overflowed = 0
        
        for _ in range(n_gen):
            if len(self.buffer) < self.max_buffer:
                self.buffer.append(current_time)
                generated += 1
            else:
                overflowed += 1  # Buffer full, packet lost
        
        before = len(self.buffer)
        self.buffer = [t for t in self.buffer if current_time - t < ttl]
        expired = before - len(self.buffer)
        
        return generated, expired, overflowed
    
    def collect(self, current_time: int, drone_id: int) -> Tuple[int, float]:
        """Collect all packets and return (count, avg_age)"""
        if not self.buffer:
            return 0, 0.0
        
        n_collected = len(self.buffer)
        avg_age = sum(current_time - t for t in self.buffer) / n_collected
        
        self.buffer = []
        self.last_visited_by = drone_id
        self.last_visited_time = current_time  # Update last visit time for AoI tracking
        return n_collected, avg_age
    
    @property
    def urgency(self) -> float:
        """0-1 urgency based on buffer fill"""
        return len(self.buffer) / self.max_buffer if self.max_buffer > 0 else 0.0
    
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
    energy: float = 200000.0  # Joules (200 kJ ~ realistic small UAV, e.g., DJI Phantom)
    max_energy: float = 200000.0  # 200 kJ for ~20 min flight time @ 170W avg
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
    V4: Physics-based communication and energy models for realism.
    """
    
    def __init__(
        self,
        n_drones: int = 5,
        n_nodes: int = 30,
        bounds: Tuple[float, float, float] = (500, 500, 200),
        max_steps: int = 600,  # 600 steps = 10 min (realistic for 200 kJ battery) duration)
        packet_ttl: int = 150,  # 2.5 minutes (proportional to episode length)
        comm_range: float = 300.0,  # Still used for filtering neighbors
        collection_range: float = 100.0,
        seed: int = 0,
        # Physics model parameters
        enable_communication_failures: bool = True,
        enable_realistic_energy: bool = True,
    ):
        self.n_drones = n_drones
        self.n_nodes = n_nodes
        self.bounds = np.array(bounds, dtype=np.float32)
        self.max_steps = max_steps
        self.packet_ttl = packet_ttl
        self.comm_range = comm_range
        self.collection_range = collection_range
        self.rng = np.random.default_rng(seed)
        
        # Initialize physics models (V4 NEW!)
        self.comm_model = CommunicationModel(seed=seed) if enable_communication_failures else None
        self.energy_model = EnergyModel() if enable_realistic_energy else None
        self.enable_comm_failures = enable_communication_failures
        self.enable_realistic_energy = enable_realistic_energy
        
        self.drones: List[Drone] = []
        self.nodes: List[IoTNode] = []
        self.step_count = 0
        
        # Enhanced network-level statistics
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
            'avg_energy_remaining': 0.0,
            'drones_alive': 0,
            'comm_success_rate': 1.0,  # Track communication reliability
            'failed_collection_attempts': 0, # V4.5: Track packets lost to fading
        }
        
    def reset(self) -> List[np.ndarray]:
        """Reset environment"""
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
            'failed_collection_attempts': 0, # V4.5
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
                gen_rate=self.rng.uniform(0.3, 0.7),  # Keep v4 rates - don't scale with episode length!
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
            
            # Move with realistic energy model
            velocity = np.clip(actions[i], -1, 1) * drone.speed
            
            if self.enable_realistic_energy:
                drone.move(velocity, 1.0, self.energy_model)
            else:
                # Fallback to v3 energy model
                drone.pos += velocity * 1.0
                speed = np.linalg.norm(velocity)
                drone.energy -= 0.1 * speed + 0.5
                
            drone.pos = np.clip(drone.pos, 0, self.bounds)
            
            # Collect with enhanced reward
            reward, aoi = self._collect_with_enhanced_reward(drone, messages, total_exp, total_overflow)
            rewards.append(reward)
            
            if aoi > 0:
                total_aoi += aoi
                aoi_count += 1
        
        # 4. Update network statistics
        self._update_network_stats()
        
        # Calculate PROPER Age of Information (time since last visit to each node)
        total_node_aoi = 0.0
        for node in self.nodes:
            # AoI = time since last data collection from this node
            node_aoi = self.step_count - node.last_visited_time
            total_node_aoi += node_aoi
        
        self.network_stats['avg_aoi'] = total_node_aoi / self.n_nodes if self.n_nodes > 0 else 0.0
        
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
        Simulate message passing with probabilistic communication failures (V4).
        
        V4: Uses Rayleigh fading + path loss model to determine
        if messages are successfully received.
        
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
                
                # V4: rewardProbabilistic communication
                if self.enable_comm_failures:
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
                # V4.5: Probabilistic data collection (Rayleigh Fading)
                if self.enable_comm_failures and not self.comm_model.attempt_communication(dist):
                    # Packet drop due to fading/path loss
                    self.network_stats['failed_collection_attempts'] += 1
                    continue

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
    
    def _get_obs(self, drone: Drone, messages: Optional[Dict] = None) -> np.ndarray:
        """
        Enhanced observation with network awareness:
        - Own state (10)
        - Nearby drones with their intentions (5 × 6 = 30)
        - Nearby nodes with network info (10 × 7 = 70)
        - Network statistics (5)
        Total: 115 dimensions
        """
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


# Test V4.5 - Realistic Mission
if __name__ == '__main__':
    print("="*60)
    print("V4.5 Environment Test (Realistic 20-min Mission)")
    print("="*60)
    
    env = NetworkAwareIoTEnv(
        n_drones=3, 
        n_nodes=10, 
        max_steps=1200,  # Full 20-minute mission
        enable_communication_failures=True,  # V4 feature
        enable_realistic_energy=True         # V4 feature
    )
    obs = env.reset()
    
    print(f"\n✓ Observation shape: {obs[0].shape}")  # (115,)
    print(f"✓ Number of drones: {len(obs)}")
    print(f"✓ Mission duration: {env.max_steps} steps (20 minutes)")
    print(f"✓ Battery capacity: {env.drones[0].max_energy/1000:.0f} kJ")
    print(f"✓ Communication model: {'Enabled' if env.enable_comm_failures else 'Disabled'}")
    print(f"✓ Energy model: {'Realistic (Zeng et al.)' if env.enable_realistic_energy else 'Simple'}")
    
    total_reward = 0
    for step in range(100):  # Run 100 steps for quick test
        actions = [np.random.uniform(-1, 1, 3) for _ in range(3)]
        obs, rewards, done, info = env.step(actions)
        total_reward += sum(rewards)
        
        if step % 20 == 0:
            print(f"\nStep {step}:")
            print(f"  Rewards: {[f'{r:.2f}' for r in rewards]}")
            print(f"  Collected: {info['total_collected']}, Expired: {info['total_expired']}, Overflow: {info['total_overflow']}")
            print(f"  Avg AoI: {info['avg_aoi']:.2f}, Collection Rate: {info['collection_rate']:.2%}")
            print(f"  Energy Remaining: {info['avg_energy_remaining']:.1%}, Drones Alive: {info['drones_alive']}")
            print(f"  Comm Success Rate: {info['comm_success_rate']:.1%}")
            print(f"  Failed Collections (Fading): {info['failed_collection_attempts']}")
        
        if done:
            print(f"\nEpisode ended at step {step}")
            break
    
    print(f"\n✓ Total episode reward: {total_reward:.2f}")
    print(f"✓ Energy consumed: {info['total_energy_consumed']:.0f} J ({info['total_energy_consumed']/1000:.1f} kJ)")
    print(f"✓ Expected full mission energy: ~{170*1200:.0f} J (204 kJ)")
    print("="*60)
