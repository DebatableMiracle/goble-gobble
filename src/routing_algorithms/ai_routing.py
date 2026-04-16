"""
AI routing algorithm implementations.
These are placeholder implementations for the AI-based routing algorithms.
"""

from src.routing_algorithms.base_routing import BaseRouting
from src.entities.uav_entities import Depot, Drone
from typing import List


class AIRouting(BaseRouting):
    """Placeholder for AI routing."""
    def __init__(self, drone: Drone, simulator):
        super().__init__(drone, simulator)
        self.name = "AI"
    
    def routing(self, depot: Depot, drones: List[Drone], cur_step: int):
        """AI routing - currently same as geographic."""
        if self.drone.buffer_length() > 0:
            self.drone.move_routing = True
        else:
            self.drone.move_routing = False


class EGreedyNextTargetRouting(BaseRouting):
    """Placeholder for E-greedy next target routing."""
    def __init__(self, drone: Drone, simulator):
        super().__init__(drone, simulator)
        self.name = "ENT"
    
    def routing(self, depot: Depot, drones: List[Drone], cur_step: int):
        """E-greedy routing."""
        if self.drone.buffer_length() > 0:
            self.drone.move_routing = True
        else:
            self.drone.move_routing = False


class EGreedyPositionBasedRouting(BaseRouting):
    """Placeholder for E-greedy position-based routing."""
    def __init__(self, drone: Drone, simulator):
        super().__init__(drone, simulator)
        self.name = "EPB"
    
    def routing(self, depot: Depot, drones: List[Drone], cur_step: int):
        """E-greedy position-based routing."""
        if self.drone.buffer_length() > 0:
            self.drone.move_routing = True
        else:
            self.drone.move_routing = False


class GeoNextTargetRouting(BaseRouting):
    """Placeholder for geographic next target routing."""
    def __init__(self, drone: Drone, simulator):
        super().__init__(drone, simulator)
        self.name = "GNT"
    
    def routing(self, depot: Depot, drones: List[Drone], cur_step: int):
        """Geographic next target routing."""
        if self.drone.buffer_length() > 0:
            self.drone.move_routing = True
        else:
            self.drone.move_routing = False


class GeoPositionBasedRouting(BaseRouting):
    """Placeholder for geographic position-based routing."""
    def __init__(self, drone: Drone, simulator):
        super().__init__(drone, simulator)
        self.name = "GPB"
    
    def routing(self, depot: Depot, drones: List[Drone], cur_step: int):
        """Geographic position-based routing."""
        if self.drone.buffer_length() > 0:
            self.drone.move_routing = True
        else:
            self.drone.move_routing = False
