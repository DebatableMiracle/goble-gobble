"""
Research-grade 3D Multi-Agent IoT Environment with TTL/Overflow accounting.

- 3D coordinates for drones and IoT nodes
- IoT nodes generate data with per-step probability; attempted packets that arrive on full buffers are counted as lost_overflow
- Packets at nodes expire after packet_ttl steps (expired count)
- Drones collect from nodes within communication range, buffer locally, and deliver to depot
- Rewards: +collect, +deliver, -lost_overflow, -expired, small energy penalty
- Multi-agent step signature: actions: List[int] -> returns (observations per drone, rewards per drone, done, info)

This environment is designed to be wrapped by a Gym single-agent wrapper (e.g., PPO/A2C) or used directly
for tabular multi-agent Q-learning.
"""

import os
import sys
from typing import List, Tuple, Dict, Optional, TYPE_CHECKING

import numpy as np


class IoTNode3D:
    def __init__(
        self,
        node_id: int,
        coords: Tuple[float, float, float],
        data_generation_rate: float = 0.1,
        data_capacity: int = 10,
        priority: float = 1.0,
    ):
        self.node_id = node_id
        self.coords = coords
        self.data_generation_rate = data_generation_rate
        self.data_capacity = data_capacity
        self.priority = priority

        # State
        self.data_packets: List[int] = []  # store generation times
        self.last_collection_time: int = 0
        self.collection_count: int = 0
        self.reserved_by_drone: Optional[int] = None

    def generate_data(self, current_time: int) -> Tuple[bool, bool]:
        """Attempt to generate a packet. Returns (generated, dropped_due_to_full)."""
        if np.random.random() < self.data_generation_rate:
            if len(self.data_packets) < self.data_capacity:
                self.data_packets.append(current_time)
                return True, False
            return False, True
        return False, False

    def expire_old_packets(self, current_time: int, packet_ttl: int) -> int:
        if not self.data_packets:
            return 0
        before = len(self.data_packets)
        self.data_packets = [t for t in self.data_packets if current_time - t <= packet_ttl]
        return before - len(self.data_packets)

    def collect_all(self, current_time: int) -> int:
        collected = len(self.data_packets)
        self.data_packets.clear()
        self.last_collection_time = current_time
        self.collection_count += collected
        self.reserved_by_drone = None
        return collected


class Drone3D:
    def __init__(
        self,
        drone_id: int,
        coords: Tuple[float, float, float],
        max_energy: float = 1000.0,
        communication_range: float = 200.0,
        buffer_max: int = 100,
    ):
        self.drone_id = drone_id
        self.coords = coords
        self.max_energy = max_energy
        self.residual_energy = max_energy
        self.communication_range = communication_range
        self.buffer_max = buffer_max
        self.buffer: List[str] = []
        self.status = "idle"

    def distance_to(self, coords: Tuple[float, float, float]) -> float:
        dx = self.coords[0] - coords[0]
        dy = self.coords[1] - coords[1]
        dz = self.coords[2] - coords[2]
        return float(np.sqrt(dx * dx + dy * dy + dz * dz))

    def move_towards(self, target: Tuple[float, float, float], move_distance: float = 10.0):
        dx = target[0] - self.coords[0]
        dy = target[1] - self.coords[1]
        dz = target[2] - self.coords[2]
        dist = float(np.sqrt(dx * dx + dy * dy + dz * dz))
        if dist <= 0:
            return
        step = min(move_distance, dist)
        self.coords = (
            self.coords[0] + dx / dist * step,
            self.coords[1] + dy / dist * step,
            self.coords[2] + dz / dist * step,
        )
        self.residual_energy -= step

    def is_full(self) -> bool:
        return len(self.buffer) >= self.buffer_max


class MultiAgentIoTEnvironment3D:
    """3D Multi-agent IoT environment."""

    def __init__(
        self,
        n_drones: int = 3,
        n_nodes: int = 8,
        env_width: int = 1000,
        env_height: int = 1000,
        env_depth: int = 400,
        max_steps: int = 300,
        packet_ttl: int = 200,
        overflow_penalty: float = -3.0,
        expiry_penalty: float = -6.0,
        collection_reward_scale: float = 2.0,
        delivery_reward_scale: float = 10.0,
        node_rate: Optional[float] = None,
        node_capacity: Optional[int] = None,
        drone_buffer_max: Optional[int] = None,
        drone_comm_range: Optional[float] = None,
        drone_max_energy: Optional[float] = None,
        loss_ratio_penalty_weight: float = 0.0,
        delivery_ratio_bonus_weight: float = 0.0,
    ):
        self.n_drones = n_drones
        self.n_nodes = n_nodes
        self.env_width = env_width
        self.env_height = env_height
        self.env_depth = env_depth
        self.max_steps = max_steps

        self.packet_ttl = packet_ttl
        self.overflow_penalty = overflow_penalty
        self.expiry_penalty = expiry_penalty
        self.collection_reward_scale = collection_reward_scale
        self.delivery_reward_scale = delivery_reward_scale

        self.node_rate = node_rate
        self.node_capacity = node_capacity
        # Drone configuration (overrides defaults in _create_drones if provided)
        self.drone_buffer_max = drone_buffer_max
        self.drone_comm_range = drone_comm_range
        self.drone_max_energy = drone_max_energy
        # Reward shaping emphasis on information retention vs delivery
        self.loss_ratio_penalty_weight = loss_ratio_penalty_weight
        self.delivery_ratio_bonus_weight = delivery_ratio_bonus_weight

        # Depot centered at mid z
        self.depot_coords = (env_width / 2, env_height / 2, env_depth / 2)

        self.iot_nodes = self._create_nodes()
        self.drones = self._create_drones()

        self.current_step = 0
        self.episode_reward = 0.0

        # Metrics
        self.packets_delivered = 0
        self.packets_expired = 0
        self.packets_lost_overflow = 0
        self.data_collected = 0
        self.total_data_generated = 0

        # Dimensions
        self.state_dim_per_drone = 9 + n_nodes * 4  # include z as feature; node features: count, urgency, distance, priority
        self.action_dim_per_drone = 4 + n_nodes  # continue, go_depot, stay, forward + collect_from_node_i
        self.prev_loss_ratio = 0.0
        self.prev_delivery_ratio = 0.0

    def _create_nodes(self) -> List[IoTNode3D]:
        nodes: List[IoTNode3D] = []
        rng = np.random.default_rng(42)
        for i in range(self.n_nodes):
            x = float(rng.uniform(100, self.env_width - 100))
            y = float(rng.uniform(100, self.env_height - 100))
            z = float(rng.uniform(50, self.env_depth - 50))
            rate = self.node_rate if self.node_rate is not None else float(rng.uniform(0.05, 0.2))
            cap = self.node_capacity if self.node_capacity is not None else int(rng.integers(5, 15))
            priority = float(rng.uniform(0.5, 2.0))
            nodes.append(IoTNode3D(i, (x, y, z), rate, cap, priority))
        return nodes

    def _create_drones(self) -> List[Drone3D]:
        drones: List[Drone3D] = []
        rng = np.random.default_rng(123)
        radius = 120.0
        for i in range(self.n_drones):
            angle = (2 * np.pi * i) / self.n_drones
            x = self.depot_coords[0] + radius * np.cos(angle)
            y = self.depot_coords[1] + radius * np.sin(angle)
            z = self.depot_coords[2]
            drones.append(
                Drone3D(
                    i,
                    (float(x), float(y), float(z)),
                    max_energy=float(self.drone_max_energy if self.drone_max_energy is not None else 1200.0),
                    communication_range=float(self.drone_comm_range if self.drone_comm_range is not None else 220.0),
                    buffer_max=int(self.drone_buffer_max if self.drone_buffer_max is not None else 80),
                )
            )
        return drones

    def reset(self) -> List[np.ndarray]:
        self.current_step = 0
        self.episode_reward = 0.0
        self.packets_delivered = 0
        self.packets_expired = 0
        self.packets_lost_overflow = 0
        self.data_collected = 0
        self.total_data_generated = 0
        self.prev_loss_ratio = 0.0
        self.prev_delivery_ratio = 0.0

        # Reset drones at a ring around depot
        for i, drone in enumerate(self.drones):
            angle = (2 * np.pi * i) / self.n_drones
            radius = 120.0
            drone.coords = (
                self.depot_coords[0] + radius * np.cos(angle),
                self.depot_coords[1] + radius * np.sin(angle),
                self.depot_coords[2],
            )
            drone.residual_energy = drone.max_energy
            drone.buffer = []
            drone.status = "idle"

        for node in self.iot_nodes:
            node.data_packets.clear()
            node.last_collection_time = 0
            node.collection_count = 0
            node.reserved_by_drone = None

        return [self._get_drone_observation(dr) for dr in self.drones]

    def step(self, actions: List[int]):
        self.current_step += 1

        lost_overflow = self._generate_nodes()
        expired = self._expire_nodes()

        rewards: List[float] = []
        for drone, action in zip(self.drones, actions):
            rewards.append(self._execute_action(drone, action))

        # Global penalties distributed across drones
        if self.n_drones > 0:
            penalty = (lost_overflow * self.overflow_penalty + expired * self.expiry_penalty) / self.n_drones
            rewards = [r + penalty for r in rewards]
            if (self.loss_ratio_penalty_weight > 0.0 or self.delivery_ratio_bonus_weight > 0.0) and self.total_data_generated > 0:
                loss_ratio = (self.packets_lost_overflow + self.packets_expired) / self.total_data_generated
                delivery_ratio = self.packets_delivered / self.total_data_generated
                delta_loss = loss_ratio - self.prev_loss_ratio
                delta_delivery = delivery_ratio - self.prev_delivery_ratio
                shaping_bonus = (-self.loss_ratio_penalty_weight * delta_loss) + (self.delivery_ratio_bonus_weight * delta_delivery)
                rewards = [r + shaping_bonus for r in rewards]
                self.prev_loss_ratio = loss_ratio
                self.prev_delivery_ratio = delivery_ratio

        observations = [self._get_drone_observation(dr) for dr in self.drones]
        done = self.current_step >= self.max_steps or all(dr.residual_energy <= 0 for dr in self.drones)

        info = {
            "episode_reward": float(sum(rewards)),
            "step": self.current_step,
            "packets_delivered": self.packets_delivered,
            "packets_expired": self.packets_expired,
            "packets_lost_overflow": self.packets_lost_overflow,
            "data_collected": self.data_collected,
            "total_data_generated": self.total_data_generated,
            "efficiency": (self.data_collected / max(1, self.total_data_generated)),
        }

        return observations, rewards, done, info

    def _generate_nodes(self) -> int:
        lost = 0
        for node in self.iot_nodes:
            gen, drop = node.generate_data(self.current_step)
            if gen:
                self.total_data_generated += 1
            elif drop:
                self.total_data_generated += 1
                self.packets_lost_overflow += 1
                lost += 1
        return lost

    def _expire_nodes(self) -> int:
        expired = 0
        for node in self.iot_nodes:
            expired += node.expire_old_packets(self.current_step, self.packet_ttl)
        self.packets_expired += expired
        return expired

    def _execute_action(self, drone: Drone3D, action: int) -> float:
        reward = 0.0
        if action == 0:  # continue mission (small exploration move toward center)
            drone.move_towards((self.env_width / 2, self.env_height / 2, self.env_depth / 2))
            drone.status = "moving"
            reward += 0.05
        elif action == 1:  # go to depot and deliver
            drone.move_towards(self.depot_coords)
            drone.status = "delivering"
            if drone.distance_to(self.depot_coords) < 50.0 and len(drone.buffer) > 0:
                delivered = len(drone.buffer)
                self.packets_delivered += delivered
                drone.buffer.clear()
                reward += delivered * self.delivery_reward_scale
        elif action == 2:  # stay (idle cost)
            drone.residual_energy -= 1.0
            drone.status = "idle"
            reward -= 0.05
        elif action == 3:  # forward to neighbor with most space (limited by range)
            reward += self._forward_best(drone)
        else:
            node_index = action - 4
            if 0 <= node_index < len(self.iot_nodes):
                reward += self._collect_from_node(drone, self.iot_nodes[node_index])

        # energy cost
        reward -= 0.05
        return reward

    def _forward_best(self, drone: Drone3D) -> float:
        if len(drone.buffer) == 0:
            return 0.0
        best = None
        best_space = -1
        for other in self.drones:
            if other.drone_id == drone.drone_id:
                continue
            if drone.distance_to(other.coords) <= drone.communication_range:
                space = other.buffer_max - len(other.buffer)
                if space > best_space:
                    best_space = space
                    best = other
        if best is None or best_space <= 0:
            return -0.1
        k = min(len(drone.buffer), best_space)
        best.buffer.extend(drone.buffer[:k])
        drone.buffer = drone.buffer[k:]
        return float(k) * 0.5

    def _collect_from_node(self, drone: Drone3D, node: IoTNode3D) -> float:
        dist = drone.distance_to(node.coords)
        if dist > drone.communication_range:
            drone.move_towards(node.coords)
            drone.status = "moving"
            return -0.1
        # reserve logic (optional simple)
        if node.reserved_by_drone is not None and node.reserved_by_drone != drone.drone_id:
            return -0.2
        if node.reserved_by_drone is None:
            node.reserved_by_drone = drone.drone_id
        # collect only up to drone buffer space; leave remaining at node
        space = drone.buffer_max - len(drone.buffer)
        if space <= 0 or len(node.data_packets) == 0:
            return -0.05  # no capacity or nothing to collect
        # number we can remove from node
        to_take = min(space, len(node.data_packets))
        # remove earliest packets (oldest first)
        node.data_packets = node.data_packets[to_take:]
        node.last_collection_time = self.current_step
        node.collection_count += to_take
        node.reserved_by_drone = None

        # add to drone buffer
        drone.buffer.extend([f"pkt_{self.current_step}_{node.node_id}_{i}" for i in range(to_take)])
        self.data_collected += to_take
        reward = to_take * self.collection_reward_scale * node.priority
        if node.priority > 1.5:
            reward += 1.0
        return reward

    def _get_drone_observation(self, drone: Drone3D) -> np.ndarray:
        # Normalize position in [-1, 1]
        nx = (drone.coords[0] - self.env_width / 2) / (self.env_width / 2)
        ny = (drone.coords[1] - self.env_height / 2) / (self.env_height / 2)
        nz = (drone.coords[2] - self.env_depth / 2) / (self.env_depth / 2)
        nbuf = len(drone.buffer) / max(1, drone.buffer_max)
        nenergy = drone.residual_energy / max(1.0, drone.max_energy)
        depot_dist = drone.distance_to(self.depot_coords)
        max_dist = float(np.sqrt(self.env_width ** 2 + self.env_height ** 2 + self.env_depth ** 2))
        ndepot = depot_dist / max_dist
        # neighbor count normalized
        neigh = sum(1 for d in self.drones if d.drone_id != drone.drone_id and drone.distance_to(d.coords) <= drone.communication_range)
        nneigh = neigh / max(1, self.n_drones - 1)
        time_factor = self.current_step / max(1, self.max_steps)

        base = [nx, ny, nz, nbuf, nenergy, ndepot, nneigh, time_factor, 1.0]  # last term placeholder for compatibility

        features: List[float] = []
        for node in self.iot_nodes:
            count = len(node.data_packets) / max(1, node.data_capacity)
            # urgency via TTL ratio of oldest packet
            if node.data_packets:
                oldest = min(node.data_packets)
                time_since = self.current_step - oldest
                urgency = min(time_since / max(1, self.packet_ttl), 1.0) * node.priority
            else:
                urgency = 0.0
            ndist = drone.distance_to(node.coords) / max_dist
            nprio = node.priority / 2.0
            features.extend([count, urgency, ndist, nprio])

        obs = np.array(base + features, dtype=np.float32)  # type: ignore[name-defined]
        return obs

"""
RL Environment wrapper for the drone routing simulation.
This module provides a gym-compatible interface for reinforcement learning algorithms.
"""

import numpy as np
from typing import Dict, List, Tuple, Any
from collections import deque

# Avoid circular imports at runtime; only import for type checking
if TYPE_CHECKING:
    from src.entities.uav_entities import Drone, Depot, DataPacket


class DroneRoutingEnv:  # lazy import gym when instantiated
    """
    Reinforcement Learning Environment for Drone Routing Optimization.
    
    This environment wraps the existing simulation to provide a standard RL interface
    for training algorithms to minimize information loss in drone packet routing.
    """
    
    def __init__(self, simulator, max_steps: int = 1000):
        """
        Initialize the RL environment.
        
        Args:
            simulator: The main simulator object
            max_steps: Maximum number of steps per episode
        """
        # Lazy import to avoid gym import unless used
        import gymnasium as gym
        from gymnasium import spaces
        super().__init__()
        
        self.simulator = simulator
        self.max_steps = max_steps
        self.current_step = 0
        self.episode_reward = 0.0
        
        # Define action and observation spaces
        self._setup_spaces()
        
        # State tracking
        self.previous_state = None
        self.previous_packets_delivered = 0
        self.previous_packets_expired = 0
        
    def _setup_spaces(self):
        """Setup action and observation spaces."""
        
        # Action space: [move_to_mission, move_to_depot, stay, forward_to_neighbor]
        # For discrete actions, we'll use a simplified action space
        from gymnasium import spaces
        n_drones = self.simulator.n_drones
        self.action_space = spaces.Discrete(4)  # 4 basic actions
        
        # State space: normalized features
        # [drone_x, drone_y, buffer_size, energy_level, distance_to_depot, 
        #  neighbor_count, packet_urgency, time_to_deadline]
        state_dim = 8
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(state_dim,), dtype=np.float32
        )
        
    def reset(self) -> np.ndarray:
        """Reset the environment and return initial observation."""
        self.current_step = 0
        self.episode_reward = 0.0
        self.previous_packets_delivered = 0
        self.previous_packets_expired = 0
        
        # Reset simulator if needed
        # Note: In practice, you might want to reset specific components
        
        return self._get_observation()
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        Execute one step in the environment.
        
        Args:
            action: The action to take
            
        Returns:
            observation: Current state observation
            reward: Reward for this step
            done: Whether episode is finished
            info: Additional information
        """
        self.current_step += 1
        
        # Execute action
        reward = self._execute_action(action)
        
        # Get new observation
        observation = self._get_observation()
        
        # Check if episode is done
        done = self._is_done()
        
        # Calculate reward
        step_reward = self._calculate_reward()
        self.episode_reward += step_reward
        
        info = {
            'episode_reward': self.episode_reward,
            'step': self.current_step,
            'packets_delivered': self._count_delivered_packets(),
            'packets_expired': self._count_expired_packets()
        }
        
        return observation, step_reward, done, info
    
    def _execute_action(self, action: int) -> float:
        """
        Execute the given action and return immediate reward.
        
        Args:
            action: Action to execute
            
        Returns:
            Immediate reward for this action
        """
        # Get the main drone (drone 0) for RL control
        drone = self.simulator.drones[0]
        
        if action == 0:  # Move to mission
            drone.move_routing = False
            drone.come_back_to_mission = False
            
        elif action == 1:  # Move to depot
            drone.move_routing = True
            
        elif action == 2:  # Stay
            # Don't change movement state
            pass
            
        elif action == 3:  # Forward to best neighbor
            self._forward_to_best_neighbor(drone)
            
        return 0.0  # Immediate reward (main reward calculated in _calculate_reward)
    
    def _forward_to_best_neighbor(self, drone: "Drone"):
        """Forward packets to the best available neighbor."""
        if drone.buffer_length() == 0:
            return
            
        # Find best neighbor based on distance to depot and energy
        best_neighbor = None
        best_score = float('inf')
        
        from src.utilities import utilities
        for other_drone in self.simulator.drones:
            if other_drone.identifier == drone.identifier:
                continue
                
            distance = utilities.euclidean_distance(drone.coords, other_drone.coords)
            if distance <= drone.communication_range:
                # Score based on distance to depot and energy level
                depot_distance = utilities.euclidean_distance(
                    other_drone.coords, self.simulator.depot_coordinates
                )
                energy_factor = other_drone.residual_energy / self.simulator.drone_max_energy
                score = depot_distance / (energy_factor + 0.1)  # Avoid division by zero
                
                if score < best_score:
                    best_score = score
                    best_neighbor = other_drone
        
        # Forward packets to best neighbor
        if best_neighbor and not best_neighbor.is_full():
            packets_to_forward = drone.all_packets()[:min(5, best_neighbor.buffer_max_size - best_neighbor.buffer_length())]
            best_neighbor.accept_packets(packets_to_forward)
            drone.remove_packets(packets_to_forward)
    
    def _get_observation(self) -> np.ndarray:
        """
        Get current state observation.
        
        Returns:
            Normalized state vector
        """
        from src.utilities import utilities
        drone = self.simulator.drones[0]
        
        # Normalize drone position
        norm_x = (drone.coords[0] - self.simulator.env_width/2) / (self.simulator.env_width/2)
        norm_y = (drone.coords[1] - self.simulator.env_height/2) / (self.simulator.env_height/2)
        
        # Normalize buffer size
        norm_buffer = drone.buffer_length() / drone.buffer_max_size
        
        # Normalize energy level
        norm_energy = drone.residual_energy / self.simulator.drone_max_energy
        
        # Normalize distance to depot
        depot_distance = utilities.euclidean_distance(drone.coords, self.simulator.depot_coordinates)
        max_distance = utilities.euclidean_distance((0, 0), (self.simulator.env_width, self.simulator.env_height))
        norm_depot_distance = depot_distance / max_distance
        
        # Count neighbors in communication range
        neighbor_count = 0
        for other_drone in self.simulator.drones:
            if other_drone.identifier != drone.identifier:
                distance = utilities.euclidean_distance(drone.coords, other_drone.coords)
                if distance <= drone.communication_range:
                    neighbor_count += 1
        
        norm_neighbors = min(neighbor_count / (self.simulator.n_drones - 1), 1.0)
        
        # Calculate packet urgency (average time to deadline)
        urgency = 0.0
        if drone.buffer_length() > 0:
            current_time = self.simulator.cur_step
            total_urgency = 0.0
            for packet in drone.all_packets():
                time_to_deadline = packet.event_ref.deadline - current_time
                urgency_ratio = max(0, time_to_deadline) / self.simulator.event_duration
                total_urgency += urgency_ratio
            urgency = total_urgency / drone.buffer_length()
        
        # Time factor (how far we are in the episode)
        time_factor = self.current_step / self.max_steps
        
        # Combine all features
        observation = np.array([
            norm_x, norm_y, norm_buffer, norm_energy, 
            norm_depot_distance, norm_neighbors, urgency, time_factor
        ], dtype=np.float32)
        
        return observation
    
    def _calculate_reward(self) -> float:
        """
        Calculate reward for the current step.
        
        Returns:
            Reward value
        """
        from src.utilities import utilities
        reward = 0.0
        
        # Reward for packet deliveries
        current_delivered = self._count_delivered_packets()
        delivery_reward = (current_delivered - self.previous_packets_delivered) * 10.0
        reward += delivery_reward
        self.previous_packets_delivered = current_delivered
        
        # Penalty for expired packets
        current_expired = self._count_expired_packets()
        expiry_penalty = (current_expired - self.previous_packets_expired) * -5.0
        reward += expiry_penalty
        self.previous_packets_expired = current_expired
        
        # Energy efficiency reward
        drone = self.simulator.drones[0]
        energy_usage = (self.simulator.drone_max_energy - drone.residual_energy) / self.simulator.drone_max_energy
        energy_reward = -energy_usage * 0.1  # Small penalty for energy usage
        
        # Buffer management reward
        buffer_penalty = -drone.buffer_length() * 0.01  # Small penalty for holding packets
        
        # Distance to depot reward (encourage moving towards depot when needed)
        if drone.buffer_length() > 0:
            depot_distance = utilities.euclidean_distance(drone.coords, self.simulator.depot_coordinates)
            max_distance = utilities.euclidean_distance((0, 0), (self.simulator.env_width, self.simulator.env_height))
            distance_reward = -(depot_distance / max_distance) * 0.05
            reward += distance_reward
        
        reward += energy_reward + buffer_penalty
        
        return reward
    
    def _count_delivered_packets(self) -> int:
        """Count total packets delivered to depot."""
        return len(self.simulator.metrics.drones_packets_to_depot)
    
    def _count_expired_packets(self) -> int:
        """Count total packets that expired."""
        total_packets = len(self.simulator.metrics.drones_packets)
        delivered_packets = len(self.simulator.metrics.drones_packets_to_depot)
        return total_packets - delivered_packets
    
    def _is_done(self) -> bool:
        """Check if episode is finished."""
        return self.current_step >= self.max_steps
    
    def render(self, mode='human'):
        """Render the environment."""
        if hasattr(self.simulator, 'draw_manager'):
            self.simulator.draw_manager.update(show=True, save=False)
    
    def close(self):
        """Close the environment."""
        pass


class MultiDroneRoutingEnv:  # lazy import gym when instantiated
    """
    Multi-drone RL environment for coordinated routing.
    
    This environment allows multiple drones to be controlled simultaneously
    using RL algorithms.
    """
    
    def __init__(self, simulator, max_steps: int = 1000):
        import gymnasium as gym
        from gymnasium import spaces
        super().__init__()
        
        self.simulator = simulator
        self.max_steps = max_steps
        self.current_step = 0
        self.episode_reward = 0.0
        
        # Multi-agent setup
        self.n_drones = simulator.n_drones
        self.action_space = spaces.Discrete(4)  # Same actions for each drone
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(8,), dtype=np.float32
        )
        
    def reset(self) -> List[np.ndarray]:
        """Reset environment and return initial observations for all drones."""
        self.current_step = 0
        self.episode_reward = 0.0
        
        observations = []
        for i in range(self.n_drones):
            obs = self._get_observation(i)
            observations.append(obs)
            
        return observations
    
    def step(self, actions: List[int]) -> Tuple[List[np.ndarray], List[float], bool, Dict]:
        """
        Execute actions for all drones.
        
        Args:
            actions: List of actions, one per drone
            
        Returns:
            observations: List of observations for each drone
            rewards: List of rewards for each drone
            done: Whether episode is finished
            info: Additional information
        """
        self.current_step += 1
        
        rewards = []
        observations = []
        
        # Execute actions for each drone
        for i, action in enumerate(actions):
            reward = self._execute_action(i, action)
            rewards.append(reward)
            
            obs = self._get_observation(i)
            observations.append(obs)
        
        # Calculate global reward
        global_reward = self._calculate_global_reward()
        self.episode_reward += global_reward
        
        done = self._is_done()
        
        info = {
            'episode_reward': self.episode_reward,
            'step': self.current_step,
            'individual_rewards': rewards,
            'global_reward': global_reward
        }
        
        return observations, rewards, done, info
    
    def _execute_action(self, drone_id: int, action: int) -> float:
        """Execute action for specific drone."""
        drone = self.simulator.drones[drone_id]
        
        if action == 0:  # Move to mission
            drone.move_routing = False
            drone.come_back_to_mission = False
            
        elif action == 1:  # Move to depot
            drone.move_routing = True
            
        elif action == 2:  # Stay
            pass
            
        elif action == 3:  # Forward to best neighbor
            self._forward_to_best_neighbor(drone)
            
        return 0.0
    
    def _forward_to_best_neighbor(self, drone: "Drone"):
        """Forward packets to best neighbor for specific drone."""
        if drone.buffer_length() == 0:
            return
            
        best_neighbor = None
        best_score = float('inf')
        
        from src.utilities import utilities
        for other_drone in self.simulator.drones:
            if other_drone.identifier == drone.identifier:
                continue
                
            distance = utilities.euclidean_distance(drone.coords, other_drone.coords)
            if distance <= drone.communication_range:
                depot_distance = utilities.euclidean_distance(
                    other_drone.coords, self.simulator.depot_coordinates
                )
                energy_factor = other_drone.residual_energy / self.simulator.drone_max_energy
                score = depot_distance / (energy_factor + 0.1)
                
                if score < best_score:
                    best_score = score
                    best_neighbor = other_drone
        
        if best_neighbor and not best_neighbor.is_full():
            packets_to_forward = drone.all_packets()[:min(5, best_neighbor.buffer_max_size - best_neighbor.buffer_length())]
            best_neighbor.accept_packets(packets_to_forward)
            drone.remove_packets(packets_to_forward)
    
    def _get_observation(self, drone_id: int) -> np.ndarray:
        """Get observation for specific drone."""
        drone = self.simulator.drones[drone_id]
        from src.utilities import utilities
        
        # Normalize features (same as single drone environment)
        norm_x = (drone.coords[0] - self.simulator.env_width/2) / (self.simulator.env_width/2)
        norm_y = (drone.coords[1] - self.simulator.env_height/2) / (self.simulator.env_height/2)
        norm_buffer = drone.buffer_length() / drone.buffer_max_size
        norm_energy = drone.residual_energy / self.simulator.drone_max_energy
        
        depot_distance = utilities.euclidean_distance(drone.coords, self.simulator.depot_coordinates)
        max_distance = utilities.euclidean_distance((0, 0), (self.simulator.env_width, self.simulator.env_height))
        norm_depot_distance = depot_distance / max_distance
        
        neighbor_count = 0
        for other_drone in self.simulator.drones:
            if other_drone.identifier != drone.identifier:
                distance = utilities.euclidean_distance(drone.coords, other_drone.coords)
                if distance <= drone.communication_range:
                    neighbor_count += 1
        
        norm_neighbors = min(neighbor_count / (self.simulator.n_drones - 1), 1.0)
        
        urgency = 0.0
        if drone.buffer_length() > 0:
            current_time = self.simulator.cur_step
            total_urgency = 0.0
            for packet in drone.all_packets():
                time_to_deadline = packet.event_ref.deadline - current_time
                urgency_ratio = max(0, time_to_deadline) / self.simulator.event_duration
                total_urgency += urgency_ratio
            urgency = total_urgency / drone.buffer_length()
        
        time_factor = self.current_step / self.max_steps
        
        observation = np.array([
            norm_x, norm_y, norm_buffer, norm_energy, 
            norm_depot_distance, norm_neighbors, urgency, time_factor
        ], dtype=np.float32)
        
        return observation
    
    def _calculate_global_reward(self) -> float:
        """Calculate global reward for the system."""
        # Global metrics
        total_delivered = len(self.simulator.metrics.drones_packets_to_depot)
        total_generated = len(self.simulator.metrics.drones_packets)
        
        delivery_ratio = total_delivered / max(total_generated, 1)
        
        # Average energy efficiency
        total_energy_used = 0
        for drone in self.simulator.drones:
            total_energy_used += (self.simulator.drone_max_energy - drone.residual_energy)
        
        avg_energy_efficiency = 1.0 - (total_energy_used / (self.n_drones * self.simulator.drone_max_energy))
        
        # Global reward combines delivery ratio and energy efficiency
        global_reward = delivery_ratio * 10.0 + avg_energy_efficiency * 2.0
        
        return global_reward
    
    def _is_done(self) -> bool:
        """Check if episode is finished."""
        return self.current_step >= self.max_steps
    
    def render(self, mode='human'):
        """Render the environment."""
        if hasattr(self.simulator, 'draw_manager'):
            self.simulator.draw_manager.update(show=True, save=False)
    
    def close(self):
        """Close the environment."""
        pass
