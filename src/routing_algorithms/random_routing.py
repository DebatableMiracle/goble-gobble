"""
Random routing algorithm implementation.
"""

from typing import List, TYPE_CHECKING
from src.routing_algorithms.base_routing import BaseRouting

if TYPE_CHECKING:
    from src.entities.uav_entities import Depot, Drone
import random


class RandomRouting(BaseRouting):
    """
    Random routing algorithm - chooses random actions.
    """
    
    def __init__(self, drone: "Drone", simulator):
        super().__init__(drone, simulator)
        self.name = "RANDOM"
    
    def routing(self, depot: "Depot", drones: List["Drone"], cur_step: int):
        """Random routing decision."""
        if self.drone.buffer_length() > 0:
            # Randomly decide whether to go to depot or continue mission
            if random.random() < 0.3:  # 30% chance to go to depot
                self.drone.move_routing = True
            else:
                self.drone.move_routing = False
        else:
            self.drone.move_routing = False
