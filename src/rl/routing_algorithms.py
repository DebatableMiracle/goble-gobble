"""
RL-based routing algorithm wrapper for the drone simulation.
This module provides routing algorithms that use RL agents for decision making.
"""

import numpy as np
from typing import List, Dict, Any
from src.entities.uav_entities import Drone, Depot, DataPacket
from src.utilities import utilities


class BaseRLRouting:
    """
    Base class for RL-based routing algorithms.
    
    This class provides the interface that the simulation expects
    for routing algorithms.
    """
    
    def __init__(self, drone: Drone, simulator):
        """
        Initialize RL routing algorithm.
        
        Args:
            drone: The drone this routing algorithm controls
            simulator: The main simulator object
        """
        self.drone = drone
        self.simulator = simulator
        self.name = "RL_ROUTING"
        
        # RL agent will be set by subclasses
        self.agent = None
        
        # State tracking
        self.previous_state = None
        self.previous_action = None
        
    def routing(self, depot: Depot, drones: List[Drone], cur_step: int):
        """
        Main routing method called by the simulation.
        
        Args:
            depot: The depot object
            drones: List of all drones
            cur_step: Current simulation step
        """
        if self.agent is None:
            raise ValueError("RL agent not initialized. Please set self.agent in subclass.")
        
        # Get current state
        current_state = self._get_state(depot, drones, cur_step)
        
        # Get action from RL agent
        action = self._get_action(current_state)
        
        # Execute action
        self._execute_action(action, depot, drones, cur_step)
        
        # Update state tracking
        self.previous_state = current_state
        self.previous_action = action
    
    def _get_state(self, depot: Depot, drones: List[Drone], cur_step: int) -> np.ndarray:
        """
        Get current state representation.
        
        Args:
            depot: The depot object
            drones: List of all drones
            cur_step: Current simulation step
            
        Returns:
            State vector
        """
        # Normalize drone position
        norm_x = (self.drone.coords[0] - self.simulator.env_width/2) / (self.simulator.env_width/2)
        norm_y = (self.drone.coords[1] - self.simulator.env_height/2) / (self.simulator.env_height/2)
        
        # Normalize buffer size
        norm_buffer = self.drone.buffer_length() / self.drone.buffer_max_size
        
        # Normalize energy level
        norm_energy = self.drone.residual_energy / self.simulator.drone_max_energy
        
        # Normalize distance to depot
        depot_distance = utilities.euclidean_distance(self.drone.coords, depot.coords)
        max_distance = utilities.euclidean_distance((0, 0), (self.simulator.env_width, self.simulator.env_height))
        norm_depot_distance = depot_distance / max_distance
        
        # Count neighbors in communication range
        neighbor_count = 0
        for other_drone in drones:
            if other_drone.identifier != self.drone.identifier:
                distance = utilities.euclidean_distance(self.drone.coords, other_drone.coords)
                if distance <= self.drone.communication_range:
                    neighbor_count += 1
        
        norm_neighbors = min(neighbor_count / (self.simulator.n_drones - 1), 1.0)
        
        # Calculate packet urgency (average time to deadline)
        urgency = 0.0
        if self.drone.buffer_length() > 0:
            total_urgency = 0.0
            for packet in self.drone.all_packets():
                time_to_deadline = packet.event_ref.deadline - cur_step
                urgency_ratio = max(0, time_to_deadline) / self.simulator.event_duration
                total_urgency += urgency_ratio
            urgency = total_urgency / self.drone.buffer_length()
        
        # Time factor (how far we are in the simulation)
        time_factor = cur_step / self.simulator.len_simulation
        
        # Combine all features
        state = np.array([
            norm_x, norm_y, norm_buffer, norm_energy, 
            norm_depot_distance, norm_neighbors, urgency, time_factor
        ], dtype=np.float32)
        
        return state
    
    def _get_action(self, state: np.ndarray) -> int:
        """
        Get action from RL agent.
        
        Args:
            state: Current state
            
        Returns:
            Action to take
        """
        # This method should be implemented by subclasses
        # to use their specific RL agent
        raise NotImplementedError("Subclasses must implement _get_action method")
    
    def _execute_action(self, action: int, depot: Depot, drones: List[Drone], cur_step: int):
        """
        Execute the chosen action.
        
        Args:
            action: Action to execute
            depot: The depot object
            drones: List of all drones
            cur_step: Current simulation step
        """
        if action == 0:  # Move to mission
            self.drone.move_routing = False
            self.drone.come_back_to_mission = False
            
        elif action == 1:  # Move to depot
            self.drone.move_routing = True
            
        elif action == 2:  # Stay
            # Don't change movement state
            pass
            
        elif action == 3:  # Forward to best neighbor
            self._forward_to_best_neighbor(drones)
    
    def _forward_to_best_neighbor(self, drones: List[Drone]):
        """
        Forward packets to the best available neighbor.
        
        Args:
            drones: List of all drones
        """
        if self.drone.buffer_length() == 0:
            return
            
        # Find best neighbor based on distance to depot and energy
        best_neighbor = None
        best_score = float('inf')
        
        for other_drone in drones:
            if other_drone.identifier == self.drone.identifier:
                continue
                
            distance = utilities.euclidean_distance(self.drone.coords, other_drone.coords)
            if distance <= self.drone.communication_range:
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
            packets_to_forward = self.drone.all_packets()[:min(5, best_neighbor.buffer_max_size - best_neighbor.buffer_length())]
            best_neighbor.accept_packets(packets_to_forward)
            self.drone.remove_packets(packets_to_forward)
    
    def feedback(self, drone: Drone, event_id: int, delay: int, success: int):
        """
        Provide feedback to the RL agent.
        
        Args:
            drone: The drone that delivered/expired the packet
            event_id: ID of the event
            delay: Delay in delivering the packet
            success: 1 if successful, -1 if expired
        """
        # This method can be used to provide feedback to the RL agent
        # Implementation depends on the specific RL algorithm
        pass


class QLearningRouting(BaseRLRouting):
    """
    Q-Learning based routing algorithm.
    """
    
    def __init__(self, drone: Drone, simulator, agent=None):
        """
        Initialize Q-Learning routing.
        
        Args:
            drone: The drone this routing algorithm controls
            simulator: The main simulator object
            agent: Pre-trained Q-learning agent (optional)
        """
        super().__init__(drone, simulator)
        self.name = "QL_ROUTING"
        
        if agent is None:
            # Import here to avoid circular imports
            from src.rl.qlearning import create_qlearning_agent
            self.agent = create_qlearning_agent()
        else:
            self.agent = agent
    
    def _get_action(self, state: np.ndarray) -> int:
        """Get action from Q-learning agent."""
        return self.agent.get_action(state, training=False)


class SACRouting(BaseRLRouting):
    """
    SAC-based routing algorithm.
    """
    
    def __init__(self, drone: Drone, simulator, agent=None):
        """
        Initialize SAC routing.
        
        Args:
            drone: The drone this routing algorithm controls
            simulator: The main simulator object
            agent: Pre-trained SAC agent (optional)
        """
        super().__init__(drone, simulator)
        self.name = "SAC_ROUTING"
        
        if agent is None:
            # Import here to avoid circular imports
            from src.rl.sac import create_sac_agent
            self.agent = create_sac_agent()
        else:
            self.agent = agent
    
    def _get_action(self, state: np.ndarray) -> int:
        """Get action from SAC agent."""
        # SAC outputs continuous actions, we need to discretize them
        continuous_action = self.agent.get_action(state, evaluate=True)
        
        # Convert continuous action to discrete action
        # Map [-1, 1] range to [0, 3] discrete actions
        discrete_action = int(np.clip((continuous_action[0] + 1) * 1.5, 0, 3))
        
        return discrete_action


class DDPGRouting(BaseRLRouting):
    """
    DDPG-based routing algorithm.
    """
    
    def __init__(self, drone: Drone, simulator, agent=None):
        """
        Initialize DDPG routing.
        
        Args:
            drone: The drone this routing algorithm controls
            simulator: The main simulator object
            agent: Pre-trained DDPG agent (optional)
        """
        super().__init__(drone, simulator)
        self.name = "DDPG_ROUTING"
        
        if agent is None:
            # Import here to avoid circular imports
            from src.rl.ddpg import create_ddpg_agent
            self.agent = create_ddpg_agent()
        else:
            self.agent = agent
    
    def _get_action(self, state: np.ndarray) -> int:
        """Get action from DDPG agent."""
        # DDPG outputs continuous actions, we need to discretize them
        continuous_action = self.agent.get_action(state, add_noise=False)
        
        # Convert continuous action to discrete action
        # Map [-1, 1] range to [0, 3] discrete actions
        discrete_action = int(np.clip((continuous_action[0] + 1) * 1.5, 0, 3))
        
        return discrete_action


class MultiAgentRLRouting:
    """
    Multi-agent RL routing for coordinated drone control.
    
    This class manages multiple RL agents, one for each drone.
    """
    
    def __init__(self, simulator, agent_type: str = "SAC"):
        """
        Initialize multi-agent RL routing.
        
        Args:
            simulator: The main simulator object
            agent_type: Type of RL agent to use ("QLEARNING", "SAC", "DDPG")
        """
        self.simulator = simulator
        self.agent_type = agent_type.upper()
        self.name = f"MULTI_{self.agent_type}_ROUTING"
        
        # Create agents for each drone
        self.agents = {}
        self._create_agents()
    
    def _create_agents(self):
        """Create RL agents for each drone."""
        if self.agent_type == "QLEARNING":
            from src.rl.qlearning import create_qlearning_agent
            for drone in self.simulator.drones:
                self.agents[drone.identifier] = create_qlearning_agent()
                
        elif self.agent_type == "SAC":
            from src.rl.sac import create_sac_agent
            for drone in self.simulator.drones:
                self.agents[drone.identifier] = create_sac_agent()
                
        elif self.agent_type == "DDPG":
            from src.rl.ddpg import create_ddpg_agent
            for drone in self.simulator.drones:
                self.agents[drone.identifier] = create_ddpg_agent()
        else:
            raise ValueError(f"Unknown agent type: {self.agent_type}")
    
    def get_routing_algorithm(self, drone: Drone):
        """
        Get routing algorithm for a specific drone.
        
        Args:
            drone: The drone to get routing algorithm for
            
        Returns:
            Routing algorithm instance
        """
        agent = self.agents[drone.identifier]
        
        if self.agent_type == "QLEARNING":
            return QLearningRouting(drone, self.simulator, agent)
        elif self.agent_type == "SAC":
            return SACRouting(drone, self.simulator, agent)
        elif self.agent_type == "DDPG":
            return DDPGRouting(drone, self.simulator, agent)
        else:
            raise ValueError(f"Unknown agent type: {self.agent_type}")
    
    def save_models(self, base_path: str):
        """
        Save all agent models.
        
        Args:
            base_path: Base path to save models
        """
        for drone_id, agent in self.agents.items():
            if self.agent_type == "QLEARNING":
                filepath = f"{base_path}/qlearning_drone_{drone_id}.pkl"
                agent.save_model(filepath)
            else:
                filepath = f"{base_path}/{self.agent_type.lower()}_drone_{drone_id}.pth"
                agent.save_model(filepath)
    
    def load_models(self, base_path: str):
        """
        Load all agent models.
        
        Args:
            base_path: Base path to load models from
        """
        for drone_id, agent in self.agents.items():
            if self.agent_type == "QLEARNING":
                filepath = f"{base_path}/qlearning_drone_{drone_id}.pkl"
                agent.load_model(filepath)
            else:
                filepath = f"{base_path}/{self.agent_type.lower()}_drone_{drone_id}.pth"
                agent.load_model(filepath)
