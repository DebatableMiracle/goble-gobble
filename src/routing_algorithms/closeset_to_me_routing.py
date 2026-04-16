"""
Closest neighbor routing algorithm implementation.
"""

from src.routing_algorithms.base_routing import BaseRouting
from src.entities.uav_entities import Depot, Drone
from src.utilities import utilities
from typing import List


class CloRouting(BaseRouting):
    """
    Closest routing algorithm - forwards packets to closest neighbor.
    """
    
    def __init__(self, drone: Drone, simulator):
        super().__init__(drone, simulator)
        self.name = "CLO"
    
    def routing(self, depot: Depot, drones: List[Drone], cur_step: int):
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
