"""
Network routing and medium dispatcher implementation.
This module handles the network communication aspects of the simulation.
"""

from src.entities.uav_entities import Drone, Depot, DataPacket, HelloPacket, ACKPacket
from src.utilities import utilities
from typing import List, Dict, Set
import numpy as np


class MediumDispatcher:
    """
    Handles network communication between drones and depot.
    """
    
    def __init__(self, metrics):
        """
        Initialize medium dispatcher.
        
        Args:
            metrics: Metrics object for tracking communication statistics
        """
        self.metrics = metrics
        self.hello_packets = {}  # drone_id -> last hello packet
        self.ack_packets = {}    # drone_id -> last ack packet
    
    def run_medium(self, cur_step: int):
        """
        Run network communication for one time step.
        
        Args:
            cur_step: Current simulation step
        """
        # This is a simplified implementation
        # In a full implementation, this would handle:
        # - Hello message exchanges
        # - Packet forwarding
        # - ACK mechanisms
        # - Communication failures
        
        pass


class NetworkRouting:
    """
    Network-level routing for packet forwarding.
    """
    
    def __init__(self, simulator):
        """
        Initialize network routing.
        
        Args:
            simulator: Main simulator object
        """
        self.simulator = simulator
        self.routing_table = {}  # drone_id -> routing information
    
    def update_routing_table(self, drones: List[Drone]):
        """
        Update routing table based on current drone positions.
        
        Args:
            drones: List of all drones
        """
        for drone in drones:
            neighbors = []
            for other_drone in drones:
                if other_drone.identifier != drone.identifier:
                    distance = utilities.euclidean_distance(drone.coords, other_drone.coords)
                    if distance <= drone.communication_range:
                        neighbors.append(other_drone)
            
            self.routing_table[drone.identifier] = {
                'neighbors': neighbors,
                'position': drone.coords,
                'energy': drone.residual_energy
            }
    
    def find_route(self, source_drone: Drone, target_drone: Drone) -> List[Drone]:
        """
        Find route from source to target drone.
        
        Args:
            source_drone: Source drone
            target_drone: Target drone
            
        Returns:
            List of drones forming the route
        """
        # Simple shortest path implementation
        # In practice, you might use more sophisticated routing algorithms
        
        if source_drone.identifier == target_drone.identifier:
            return [source_drone]
        
        # Check if direct communication is possible
        distance = utilities.euclidean_distance(source_drone.coords, target_drone.coords)
        if distance <= source_drone.communication_range:
            return [source_drone, target_drone]
        
        # Find intermediate drones
        route = [source_drone]
        current_drone = source_drone
        
        while current_drone.identifier != target_drone.identifier:
            # Find next hop
            next_drone = self._find_next_hop(current_drone, target_drone)
            if next_drone is None:
                break  # No route found
            
            route.append(next_drone)
            current_drone = next_drone
            
            # Prevent infinite loops
            if len(route) > self.simulator.n_drones:
                break
        
        return route
    
    def _find_next_hop(self, current_drone: Drone, target_drone: Drone) -> Drone:
        """
        Find the best next hop towards the target.
        
        Args:
            current_drone: Current drone
            target_drone: Target drone
            
        Returns:
            Next hop drone or None if no route found
        """
        best_drone = None
        best_score = float('inf')
        
        for other_drone in self.simulator.drones:
            if other_drone.identifier == current_drone.identifier:
                continue
            
            distance = utilities.euclidean_distance(current_drone.coords, other_drone.coords)
            if distance <= current_drone.communication_range:
                # Calculate score based on distance to target and energy
                target_distance = utilities.euclidean_distance(other_drone.coords, target_drone.coords)
                energy_factor = other_drone.residual_energy / self.simulator.drone_max_energy
                
                # Lower score is better
                score = target_distance / (energy_factor + 0.1)
                
                if score < best_score:
                    best_score = score
                    best_drone = other_drone
        
        return best_drone
