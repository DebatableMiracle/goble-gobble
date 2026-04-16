"""
Geographic routing algorithm implementation.
"""

from typing import List, TYPE_CHECKING
from src.routing_algorithms.base_routing import BaseRouting

if TYPE_CHECKING:
    from src.entities.uav_entities import Depot, Drone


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
