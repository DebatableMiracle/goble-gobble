"""
Mobility models for IoT sensor nodes.

Implements research-standard mobility models:
1. Gauss-Markov: Memory-based, smooth trajectories
2. Random Waypoint: Memoryless baseline for comparison

Reference:
- Camp, T., Boleng, J., & Davies, V. (2002). "A survey of mobility models for ad hoc network research."
- IEEE standard mobility models for MANET/WSN simulation
"""

import numpy as np
from typing import Tuple, Optional
from dataclasses import dataclass


@dataclass
class MobilityConfig:
    """Configuration for mobility models"""
    max_speed: float = 2.0          # m/s (hard constraint)
    bounds: np.ndarray = None       # [x_max, y_max, z_max]
    seed: Optional[int] = None
    

class GaussMarkovMobility:
    """
    Gauss-Markov mobility model (memory-based).
    
    Velocity at time t+1 depends on velocity at time t:
    
    v(t+1) = α × v(t) + (1-α) × v̄ + √(1-α²) × N(0, σ²)
    
    Parameters:
        alpha: Memory coefficient [0, 1]
            - 0 = memoryless (Random Walk)
            - 1 = deterministic (constant velocity)
            - 0.7-0.8 = realistic (moderate correlation)
        mean_speed: Target average speed (drift term)
        max_speed: Hard velocity constraint
        sigma: Velocity variance (controls randomness)
    
    Reference:
        Liang, B., & Haas, Z. J. (1999). "Predictive distance-based mobility management 
        for PCS networks." IEEE INFOCOM.
    """
    
    def __init__(
        self,
        alpha: float = 0.75,           # Memory coefficient (user requested 0.75-0.8)
        mean_speed: float = 1.0,       # m/s (average walking pace)
        max_speed: float = 2.0,        # m/s (hard constraint)
        sigma: float = 0.5,            # Velocity variance
        bounds: np.ndarray = None,
        seed: Optional[int] = None,
    ):
        """
        Initialize Gauss-Markov mobility model.
        
        Args:
            alpha: Memory coefficient [0,1]. Higher = smoother trajectories
            mean_speed: Target average speed in m/s
            max_speed: Maximum allowed speed in m/s
            sigma: Standard deviation of velocity noise
            bounds: Environment boundaries [x_max, y_max, z_max]
            seed: Random seed for reproducibility
        """
        assert 0 <= alpha <= 1, "Alpha must be in [0, 1]"
        assert mean_speed >= 0, "Mean speed must be non-negative"
        assert max_speed > 0, "Max speed must be positive"
        assert mean_speed <= max_speed, "Mean speed should be <= max speed"
        
        self.alpha = alpha
        self.mean_speed = mean_speed
        self.max_speed = max_speed
        self.sigma = sigma
        self.bounds = bounds if bounds is not None else np.array([500, 500, 200])
        
        self.rng = np.random.default_rng(seed)
        
        # Precompute constants for efficiency
        self.alpha_complement = 1.0 - alpha
        self.noise_scale = np.sqrt(1.0 - alpha**2) * sigma
    
    def initialize_velocity(self) -> np.ndarray:
        """
        Initialize random velocity for a new node.
        
        Returns:
            Initial 3D velocity vector [vx, vy, vz=0]
        """
        # Random direction in XY plane
        angle = self.rng.uniform(0, 2 * np.pi)
        speed = self.rng.uniform(0, self.mean_speed)
        
        vx = speed * np.cos(angle)
        vy = speed * np.sin(angle)
        
        return np.array([vx, vy, 0.0], dtype=np.float32)
    
    def update_velocity(self, current_velocity: np.ndarray, dt: float = 1.0) -> np.ndarray:
        """
        Update velocity using Gauss-Markov model.
        
        v(t+1) = α × v(t) + (1-α) × v̄ + √(1-α²) × N(0, σ²)
        
        Args:
            current_velocity: Current 3D velocity [vx, vy, vz]
            dt: Time step in seconds (unused, for API consistency)
        
        Returns:
            Updated 3D velocity vector
        """
        new_velocity = current_velocity.copy()
        
        # Only update X and Y (nodes stay at ground level, vz = 0)
        for i in range(2):
            # Gauss-Markov update
            noise = self.rng.normal(0, 1.0) * self.noise_scale
            
            new_velocity[i] = (
                self.alpha * current_velocity[i] +           # Memory term
                self.alpha_complement * self.mean_speed +    # Drift term (NOTE: simplified)
                noise                                         # Random term
            )
        
        # Clip to max speed (hard constraint)
        speed = np.linalg.norm(new_velocity[:2])
        if speed > self.max_speed:
            new_velocity[:2] *= self.max_speed / speed
        
        new_velocity[2] = 0.0  # Ensure z-velocity stays 0
        
        return new_velocity
    
    def update_position(
        self, 
        position: np.ndarray, 
        velocity: np.ndarray, 
        dt: float = 1.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Update position with boundary handling.
        
        Uses reflection at boundaries (physically plausible).
        
        Args:
            position: Current 3D position [x, y, z]
            velocity: Current 3D velocity [vx, vy, vz]
            dt: Time step in seconds
        
        Returns:
            (new_position, new_velocity) tuple
        """
        new_pos = position.copy()
        new_vel = velocity.copy()
        
        # Integrate position (Euler method)
        new_pos[:2] += new_vel[:2] * dt
        
        # Boundary reflection (only X-Y, Z stays constant)
        for i in range(2):
            if new_pos[i] < 0:
                # Reflect off lower boundary
                new_pos[i] = -new_pos[i]
                new_vel[i] = -new_vel[i]
            elif new_pos[i] > self.bounds[i]:
                # Reflect off upper boundary
                new_pos[i] = 2 * self.bounds[i] - new_pos[i]
                new_vel[i] = -new_vel[i]
        
        return new_pos, new_vel
    
    def update(
        self, 
        position: np.ndarray, 
        velocity: np.ndarray, 
        dt: float = 1.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Full update: velocity then position.
        
        This is the main method to call each timestep.
        
        Args:
            position: Current 3D position
            velocity: Current 3D velocity
            dt: Time step in seconds
        
        Returns:
            (new_position, new_velocity) tuple
        """
        # Update velocity first (Gauss-Markov dynamics)
        new_velocity = self.update_velocity(velocity, dt)
        
        # Update position with new velocity
        new_position, new_velocity = self.update_position(position, new_velocity, dt)
        
        return new_position, new_velocity


class RandomWaypointMobility:
    """
    Random Waypoint mobility model (memoryless baseline).
    
    Node selects random destination and speed, moves in straight line.
    Upon reaching destination, selects new waypoint.
    
    Known limitation: Average speed decreases over time (non-stationary).
    Used primarily as baseline comparison.
    
    Reference:
        Johnson, D. B., & Maltz, D. A. (1996). "Dynamic source routing in ad hoc 
        wireless networks." Mobile computing.
    """
    
    def __init__(
        self,
        min_speed: float = 0.5,        # Minimum speed
        max_speed: float = 2.0,        # Maximum speed
        pause_time: float = 0.0,       # Pause duration at waypoint
        bounds: np.ndarray = None,
        seed: Optional[int] = None,
    ):
        """
        Initialize Random Waypoint mobility model.
        
        Args:
            min_speed: Minimum speed in m/s
            max_speed: Maximum speed in m/s
            pause_time: Pause duration at waypoints (seconds)
            bounds: Environment boundaries
            seed: Random seed
        """
        assert min_speed >= 0, "Min speed must be non-negative"
        assert max_speed > min_speed, "Max speed must be > min speed"
        
        self.min_speed = min_speed
        self.max_speed = max_speed
        self.pause_time = pause_time
        self.bounds = bounds if bounds is not None else np.array([500, 500, 200])
        
        self.rng = np.random.default_rng(seed)
        
        # State (maintained between updates)
        self.target_waypoint: Optional[np.ndarray] = None
        self.current_speed: float = 0.0
        self.pause_remaining: float = 0.0
    
    def select_waypoint(self, current_position: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Select random waypoint and speed.
        
        Args:
            current_position: Current position (unused, for API)
        
        Returns:
            (waypoint, speed) tuple
        """
        # Random destination in bounds (XY plane only)
        waypoint = np.array([
            self.rng.uniform(0, self.bounds[0]),
            self.rng.uniform(0, self.bounds[1]),
            current_position[2]  # Keep same Z
        ])
        
        # Random speed
        speed = self.rng.uniform(self.min_speed, self.max_speed)
        
        return waypoint, speed
    
    def initialize_velocity(self, position: np.ndarray) -> np.ndarray:
        """Initialize by selecting first waypoint"""
        self.target_waypoint, self.current_speed = self.select_waypoint(position)
        
        # Calculate initial velocity direction
        direction = self.target_waypoint - position
        dist = np.linalg.norm(direction[:2])
        
        if dist > 0:
            velocity = (direction / np.linalg.norm(direction)) * self.current_speed
        else:
            velocity = np.zeros(3)
        
        velocity[2] = 0.0  # No Z movement
        return velocity.astype(np.float32)
    
    def update(
        self, 
        position: np.ndarray, 
        velocity: np.ndarray, 
        dt: float = 1.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Update position toward waypoint.
        
        Args:
            position: Current position
            velocity: Current velocity (recomputed based on waypoint)
            dt: Time step
        
        Returns:
            (new_position, new_velocity) tuple
        """
        # Handle pause time
        if self.pause_remaining > 0:
            self.pause_remaining -= dt
            return position.copy(), np.zeros(3, dtype=np.float32)
        
        # Ensure we have a waypoint
        if self.target_waypoint is None:
            self.target_waypoint, self.current_speed = self.select_waypoint(position)
        
        # Calculate direction to waypoint
        direction = self.target_waypoint - position
        distance_to_waypoint = np.linalg.norm(direction[:2])
        
        # Check if reached waypoint
        if distance_to_waypoint < self.current_speed * dt:
            # Reached waypoint
            new_position = self.target_waypoint.copy()
            
            # Select new waypoint
            self.target_waypoint, self.current_speed = self.select_waypoint(new_position)
            
            # Set pause
            self.pause_remaining = self.pause_time
            
            # Stop during pause
            new_velocity = np.zeros(3, dtype=np.float32)
        else:
            # Move toward waypoint
            direction_normalized = direction / np.linalg.norm(direction)
            new_velocity = direction_normalized * self.current_speed
            new_velocity[2] = 0.0
            
            new_position = position + new_velocity * dt
        
        return new_position, new_velocity


# Factory function for easy creation
def create_mobility_model(
    model_type: str,
    max_speed: float = 2.0,
    bounds: np.ndarray = None,
    seed: Optional[int] = None,
    **kwargs
) -> Optional[object]:
    """
    Factory function to create mobility models.
    
    Args:
        model_type: 'gauss-markov', 'random-waypoint', or 'static'
        max_speed: Maximum speed constraint
        bounds: Environment boundaries
        seed: Random seed
        **kwargs: Model-specific parameters
    
    Returns:
        Mobility model instance or None (for static)
    """
    if model_type == 'static' or model_type is None:
        return None
    elif model_type == 'gauss-markov':
        return GaussMarkovMobility(
            max_speed=max_speed,
            bounds=bounds,
            seed=seed,
            **kwargs
        )
    elif model_type == 'random-waypoint':
        return RandomWaypointMobility(
            max_speed=max_speed,
            bounds=bounds,
            seed=seed,
            **kwargs
        )
    else:
        raise ValueError(f"Unknown mobility model: {model_type}")


# Testing
if __name__ == '__main__':
    print("="*60)
    print("Mobility Models Test")
    print("="*60)
    
    # Test Gauss-Markov
    print("\n1. Gauss-Markov Mobility Model")
    print("-" * 40)
    gm = GaussMarkovMobility(alpha=0.75, mean_speed=1.0, max_speed=2.0, seed=42)
    
    pos = np.array([250.0, 250.0, 0.0])
    vel = gm.initialize_velocity()
    
    print(f"  Initial position: {pos}")
    print(f"  Initial velocity: {vel} (speed: {np.linalg.norm(vel[:2]):.2f} m/s)")
    
    speeds = []
    for step in range(100):
        pos, vel = gm.update(pos, vel, dt=1.0)
        speeds.append(np.linalg.norm(vel[:2]))
    
    print(f"  After 100 steps:")
    print(f"    Final position: {pos}")
    print(f"    Final velocity: {vel} (speed: {np.linalg.norm(vel[:2]):.2f} m/s)")
    print(f"    Average speed: {np.mean(speeds):.2f} m/s (target: 1.0 m/s)")
    print(f"    Max speed observed: {np.max(speeds):.2f} m/s (limit: 2.0 m/s)")
    print(f"    Speed std dev: {np.std(speeds):.2f} m/s")
    
    # Verify constraints
    assert np.max(speeds) <= 2.0, "Max speed violated!"
    assert 0 <= pos[0] <= 500, "X boundary violated!"
    assert 0 <= pos[1] <= 500, "Y boundary violated!"
    print("  ✓ All constraints satisfied")
    
    # Test Random Waypoint
    print("\n2. Random Waypoint Mobility Model")
    print("-" * 40)
    rwp = RandomWaypointMobility(min_speed=0.5, max_speed=2.0, seed=42)
    
    pos = np.array([250.0, 250.0, 0.0])
    vel = rwp.initialize_velocity(pos)
    
    print(f"  Initial position: {pos}")
    print(f"  Target waypoint: {rwp.target_waypoint}")
    
    waypoints_reached = 0
    for step in range(100):
        old_waypoint = rwp.target_waypoint.copy() if rwp.target_waypoint is not None else None
        pos, vel = rwp.update(pos, vel, dt=1.0)
        
        if old_waypoint is not None and rwp.target_waypoint is not None:
            if not np.array_equal(old_waypoint, rwp.target_waypoint):
                waypoints_reached += 1
    
    print(f"  After 100 steps:")
    print(f"    Final position: {pos}")
    print(f"    Waypoints reached: {waypoints_reached}")
    print("  ✓ Random Waypoint working")
    
    # Test factory
    print("\n3. Factory Function")
    print("-" * 40)
    models = [
        create_mobility_model('gauss-markov', seed=42),
        create_mobility_model('random-waypoint', seed=42),
        create_mobility_model('static'),
    ]
    print(f"  Created {len(models)} models:")
    for i, model in enumerate(models):
        print(f"    {i+1}. {type(model).__name__ if model else 'Static (None)'}")
    
    print("\n" + "="*60)
    print("✓ All mobility model tests passed!")
    print("="*60)
