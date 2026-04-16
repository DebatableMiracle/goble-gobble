"""
Base routing algorithm class and basic implementations.
This module provides the base class and some basic routing algorithms.
"""

from abc import ABC, abstractmethod
from typing import List, TYPE_CHECKING
from src.utilities import utilities

if TYPE_CHECKING:
    # Imported only for type checking to avoid circular imports at runtime
    from src.entities.uav_entities import Drone, Depot, DataPacket


class BaseRouting(ABC):
    """
    Base class for all routing algorithms.
    
    All routing algorithms must inherit from this class and implement
    the routing method.
    """
    
    def __init__(self, drone: "Drone", simulator):
        """
        Initialize routing algorithm.
        
        Args:
            drone: The drone this routing algorithm controls
            simulator: The main simulator object
        """
        self.drone = drone
        self.simulator = simulator
        self.name = "BASE_ROUTING"
    
    @abstractmethod
    def routing(self, depot: "Depot", drones: List["Drone"], cur_step: int):
        """
        Main routing method called by the simulation.
        
        Args:
            depot: The depot object
            drones: List of all drones
            cur_step: Current simulation step
        """
        pass
    
    def feedback(self, drone: "Drone", event_id: int, delay: int, success: int):
        """
        Provide feedback to the routing algorithm.
        
        Args:
            drone: The drone that delivered/expired the packet
            event_id: ID of the event
            delay: Delay in delivering the packet
            success: 1 if successful, -1 if expired
        """
        pass


class RandomRouting(BaseRouting):
    """
    Random routing algorithm - chooses random actions.
    """
    
    def __init__(self, drone: "Drone", simulator):
        super().__init__(drone, simulator)
        self.name = "RANDOM"
    
    def routing(self, depot: "Depot", drones: List["Drone"], cur_step: int):
        """Random routing decision."""
        import random
        
        if self.drone.buffer_length() > 0:
            # Randomly decide whether to go to depot or continue mission
            if random.random() < 0.3:  # 30% chance to go to depot
                self.drone.move_routing = True
            else:
                self.drone.move_routing = False
        else:
            self.drone.move_routing = False


class GeoRouting(BaseRouting):
    """
    Geographic routing algorithm - moves towards depot when packets are available.
    """
    
    def __init__(self, drone: "Drone", simulator):
        super().__init__(drone, simulator)
        self.name = "GEO"
    
    def routing(self, depot: "Depot", drones: List["Drone"], cur_step: int):
        """Geographic routing decision."""
        if self.drone.buffer_length() > 0:
            # Go to depot if we have packets
            self.drone.move_routing = True
        else:
            # Continue mission if no packets
            self.drone.move_routing = False


class CloRouting(BaseRouting):
    """
    Closest routing algorithm - forwards packets to closest neighbor.
    """
    
    def __init__(self, drone: "Drone", simulator):
        super().__init__(drone, simulator)
        self.name = "CLO"
    
    def routing(self, depot: "Depot", drones: List["Drone"], cur_step: int):
        """Closest neighbor routing decision."""
        if self.drone.buffer_length() > 0:
            # Find closest neighbor
            closest_drone = None
            min_distance = float('inf')
            
            for other_drone in drones:
                if other_drone.identifier != self.drone.identifier:
                    distance = utilities.euclidean_distance(self.drone.coords, other_drone.coords)
                    if distance <= self.drone.communication_range and distance < min_distance:
                        min_distance = distance
                        closest_drone = other_drone
            
            if closest_drone and not closest_drone.is_full():
                # Forward packets to closest neighbor
                packets_to_forward = self.drone.all_packets()[:min(5, closest_drone.buffer_max_size - closest_drone.buffer_length())]
                closest_drone.accept_packets(packets_to_forward)
                self.drone.remove_packets(packets_to_forward)
            
            # Also consider going to depot
            depot_distance = utilities.euclidean_distance(self.drone.coords, depot.coords)
            if depot_distance <= self.drone.communication_range:
                # Close to depot, go there
                self.drone.move_routing = True
            else:
                # Continue mission
                self.drone.move_routing = False
        else:
            self.drone.move_routing = False


# Placeholder classes for AI routing algorithms
class AIRouting(BaseRouting):
    """Placeholder for AI routing."""
    def __init__(self, drone: "Drone", simulator):
        super().__init__(drone, simulator)
        self.name = "AI"
    
    def routing(self, depot: "Depot", drones: List["Drone"], cur_step: int):
        """AI routing - currently same as geographic."""
        if self.drone.buffer_length() > 0:
            self.drone.move_routing = True
        else:
            self.drone.move_routing = False


class EGreedyNextTargetRouting(BaseRouting):
    """Placeholder for E-greedy next target routing."""
    def __init__(self, drone: "Drone", simulator):
        super().__init__(drone, simulator)
        self.name = "ENT"
    
    def routing(self, depot: "Depot", drones: List["Drone"], cur_step: int):
        """E-greedy routing."""
        if self.drone.buffer_length() > 0:
            self.drone.move_routing = True
        else:
            self.drone.move_routing = False


class EGreedyPositionBasedRouting(BaseRouting):
    """Placeholder for E-greedy position-based routing."""
    def __init__(self, drone: "Drone", simulator):
        super().__init__(drone, simulator)
        self.name = "EPB"
    
    def routing(self, depot: "Depot", drones: List["Drone"], cur_step: int):
        """E-greedy position-based routing."""
        if self.drone.buffer_length() > 0:
            self.drone.move_routing = True
        else:
            self.drone.move_routing = False


class GeoNextTargetRouting(BaseRouting):
    """Placeholder for geographic next target routing."""
    def __init__(self, drone: "Drone", simulator):
        super().__init__(drone, simulator)
        self.name = "GNT"
    
    def routing(self, depot: "Depot", drones: List["Drone"], cur_step: int):
        """Geographic next target routing."""
        if self.drone.buffer_length() > 0:
            self.drone.move_routing = True
        else:
            self.drone.move_routing = False


class GeoPositionBasedRouting(BaseRouting):
    """Placeholder for geographic position-based routing."""
    def __init__(self, drone: "Drone", simulator):
        super().__init__(drone, simulator)
        self.name = "GPB"
    
    def routing(self, depot: "Depot", drones: List["Drone"], cur_step: int):
        """Geographic position-based routing."""
        if self.drone.buffer_length() > 0:
            self.drone.move_routing = True
        else:
            self.drone.move_routing = False
