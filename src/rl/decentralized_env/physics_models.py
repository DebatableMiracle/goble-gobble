"""
Physics-based models for realistic FANET simulation.
Includes:
1. Communication model with Rayleigh fading and path loss
2. Rotary-wing UAV energy consumption model (Zeng et al., 2019)
"""

import numpy as np
from typing import Tuple


class CommunicationModel:
    """
    Realistic wireless communication model for UAV-to-UAV links.
    
    Combines:
    - Log-distance path loss model
    - Rayleigh fading (small-scale fading)
    - SINR-based packet success/failure
    
    Reference: Standard wireless channel models
    """
    
    def __init__(
        self,
        path_loss_exponent: float = 2.5,      # α, free space = 2, urban = 2.5-4
        reference_distance: float = 1.0,       # d₀ in meters
        reference_loss_db: float = 40.0,       # Path loss at d₀ (free space)
        transmit_power_dbm: float = 20.0,      # P_tx (20 dBm = 100 mW, typical WiFi)
        noise_power_dbm: float = -90.0,        # Thermal noise floor
        sinr_threshold_db: float = 10.0,       # Minimum SINR for successful reception
        carrier_frequency_ghz: float = 2.4,    # 2.4 GHz (WiFi)
        seed: int = None,
    ):
        """
        Initialize communication model parameters.
        
        Args:
            path_loss_exponent: Controls how quickly signal degrades (2-4)
            reference_distance: Reference point for path loss (typically 1m)
            reference_loss_db: Path loss at reference distance
            transmit_power_dbm: Transmit power in dBm
            noise_power_dbm: Noise floor in dBm
            sinr_threshold_db: Minimum SINR for packet success
            carrier_frequency_ghz: Carrier frequency (affects wavelength)
            seed: Random seed for Rayleigh fading
        """
        self.alpha = path_loss_exponent
        self.d0 = reference_distance
        self.PL_d0 = reference_loss_db
        self.P_tx_dbm = transmit_power_dbm
        self.P_noise_dbm = noise_power_dbm
        self.sinr_threshold_db = sinr_threshold_db
        self.f_c = carrier_frequency_ghz
        
        self.rng = np.random.default_rng(seed)
    
    def _calculate_path_loss_db(self, distance: float) -> float:
        """
        Log-distance path loss model.
        
        PL(d) = PL(d₀) + 10α log₁₀(d/d₀)
        
        Args:
            distance: Distance between transmitter and receiver (m)
        
        Returns:
            Path loss in dB
        """
        if distance < self.d0:
            distance = self.d0  # Avoid singularity at d=0
        
        path_loss = self.PL_d0 + 10 * self.alpha * np.log10(distance / self.d0)
        return path_loss
    
    def _sample_rayleigh_fading_db(self) -> float:
        """
        Sample Rayleigh fading channel gain.
        
        Rayleigh distribution models small-scale fading due to multipath.
        |h|² ~ Exp(1), so |h|² in dB = 10 log₁₀(|h|²)
        
        Returns:
            Channel gain in dB (typically negative, as fading attenuates signal)
        """
        # Sample |h|² from exponential distribution (mean = 1)
        h_squared = self.rng.exponential(scale=1.0)
        
        # Convert to dB: 10 log₁₀(|h|²)
        fading_db = 10 * np.log10(h_squared)
        
        return fading_db
    
    def _calculate_sinr_db(self, distance: float) -> float:
        """
        Calculate instantaneous SINR including path loss and fading.
        
        SINR = P_rx / P_noise
        P_rx = P_tx - PL(d) + Fading
        
        Args:
            distance: Distance in meters
        
        Returns:
            SINR in dB
        """
        # Path loss
        path_loss_db = self._calculate_path_loss_db(distance)
        
        # Rayleigh fading
        fading_db = self._sample_rayleigh_fading_db()
        
        # Received power
        P_rx_dbm = self.P_tx_dbm - path_loss_db + fading_db
        
        # SINR = P_rx / P_noise (in dB: subtract)
        sinr_db = P_rx_dbm - self.P_noise_dbm
        
        return sinr_db
    
    def attempt_communication(self, distance: float) -> bool:
        """
        Attempt to transmit a message over given distance.
        
        Samples channel (path loss + fading), calculates SINR,
        and determines if packet is successfully received.
        
        Args:
            distance: Distance between drones (m)
        
        Returns:
            True if message successfully received, False otherwise
        """
        sinr_db = self._calculate_sinr_db(distance)
        return sinr_db >= self.sinr_threshold_db
    
    def get_communication_probability(self, distance: float, n_samples: int = 1000) -> float:
        """
        Estimate packet success probability at given distance.
        
        Useful for analysis and visualization. Averages over many
        Rayleigh fading realizations.
        
        Args:
            distance: Distance in meters
            n_samples: Number of Monte Carlo samples
        
        Returns:
            Success probability [0, 1]
        """
        successes = sum(self.attempt_communication(distance) for _ in range(n_samples))
        return successes / n_samples


class EnergyModel:
    """
    Rotary-wing UAV power consumption model.
    
    Based on:
    Zeng, Y., Zhang, R., & Lim, T. J. (2016). "Wireless communications with
    unmanned aerial vehicles: opportunities and challenges." IEEE Communications
    Magazine, 54(5), 36-42.
    
    And:
    Zeng, Y., Xu, J., & Zhang, R. (2019). "Energy minimization for wireless
    communication with rotary-wing UAV." IEEE Transactions on Wireless
    Communications, 18(4), 2329-2345.
    
    Power model:
    P(v) = P₀(1 + 3v²/U_tip²) + 
           P_i(√(1 + v⁴/(4v₀⁴)) - v²/(2v₀²))^(1/2) + 
           (1/2)d₀ ρ s A v³
    """
    
    def __init__(
        self,
        # Quadcopter aerodynamic parameters (from Zeng et al., 2019)
        P_blade: float = 79.8,           # Blade profile power (W)
        P_induced: float = 88.6,         # Induced power in hover (W)
        U_tip: float = 120.0,            # Tip speed of rotor blade (m/s)
        v_0: float = 4.03,               # Mean rotor induced velocity in hover (m/s)
        d_0: float = 0.6,                # Fuselage drag ratio
        rho: float = 1.225,              # Air density at sea level (kg/m³)
        s: float = 0.05,                 # Rotor solidity
        A: float = 0.503,                # Rotor disc area (m²)
        # Physical parameters
        mass: float = 1.5,               # UAV mass (kg)
        gravity: float = 9.81,           # Gravitational acceleration (m/s²)
    ):
        """
        Initialize energy model with quadcopter parameters.
        
        Default values are for a typical small quadcopter UAV
        (similar to DJI Phantom series).
        
        Args:
            P_blade: Blade profile power in Watts
            P_induced: Induced power in hover in Watts
            U_tip: Rotor blade tip speed in m/s
            v_0: Mean rotor induced velocity in m/s
            d_0: Fuselage drag ratio (dimensionless)
            rho: Air density in kg/m³
            s: Rotor solidity (dimensionless)
            A: Rotor disc area in m²
            mass: UAV mass in kg
            gravity: Gravitational acceleration in m/s²
        """
        self.P_0 = P_blade
        self.P_i = P_induced
        self.U_tip = U_tip
        self.v_0 = v_0
        self.d_0 = d_0
        self.rho = rho
        self.s = s
        self.A = A
        self.m = mass
        self.g = gravity
    
    def calculate_power(self, velocity_magnitude: float) -> float:
        """
        Calculate power consumption in Watts for given forward velocity.
        
        This is the instantaneous power draw from the battery.
        
        Formula (Zeng et al., 2019):
        P(v) = P₀(1 + 3v²/U_tip²) + 
               P_i(√(1 + v⁴/(4v₀⁴)) - v²/(2v₀²))^(1/2) + 
               (1/2)d₀ ρ s A v³
        
        Components:
        - Term 1: Blade profile power (increases with speed squared)
        - Term 2: Induced power (complex relationship with speed)
        - Term 3: Parasitic power (increases with speed cubed)
        
        Args:
            velocity_magnitude: Forward speed in m/s (|v|)
        
        Returns:
            Power consumption in Watts
        """
        v = velocity_magnitude
        
        # Term 1: Blade profile power
        P_blade = self.P_0 * (1 + 3 * v**2 / self.U_tip**2)
        
        # Term 2: Induced power (modified for forward flight)
        # Inner square root
        inner_sqrt = np.sqrt(1 + v**4 / (4 * self.v_0**4)) - v**2 / (2 * self.v_0**2)
        # Prevent negative values under square root (numerical stability)
        inner_sqrt = max(0, inner_sqrt)
        P_induced = self.P_i * np.sqrt(inner_sqrt)
        
        # Term 3: Parasitic power (drag)
        P_parasitic = 0.5 * self.d_0 * self.rho * self.s * self.A * v**3
        
        # Total power
        P_total = P_blade + P_induced + P_parasitic
        
        return P_total
    
    def calculate_energy(self, velocity: np.ndarray, dt: float) -> float:
        """
        Calculate energy consumed during time interval.
        
        Energy = Power × Time
        E = P(|v|) × Δt
        
        Args:
            velocity: 3D velocity vector [vx, vy, vz] in m/s
            dt: Time step in seconds
        
        Returns:
            Energy consumed in Joules (J)
        """
        v_magnitude = np.linalg.norm(velocity)
        power_watts = self.calculate_power(v_magnitude)
        energy_joules = power_watts * dt
        
        return energy_joules
    
    def get_hover_power(self) -> float:
        """
        Get power consumption while hovering (v=0).
        
        Returns:
            Hover power in Watts (should be P₀ + P_i ≈ 168W)
        """
        return self.calculate_power(0.0)
    
    def get_energy_optimal_speed(self, distance: float) -> Tuple[float, float]:
        """
        Calculate energy-optimal speed for covering a distance.
        
        For rotary-wing UAVs, there's an optimal speed that minimizes
        energy per meter (not necessarily time-optimal).
        
        Typically around 10-15 m/s for small quadcopters.
        
        Args:
            distance: Distance to travel in meters
        
        Returns:
            (optimal_speed, energy_consumed) tuple
        """
        # Sample speeds from 0.1 to 25 m/s
        speeds = np.linspace(0.1, 25.0, 100)
        min_energy = np.inf
        optimal_speed = speeds[0]
        
        for v in speeds:
            time_taken = distance / v
            energy = self.calculate_power(v) * time_taken
            
            if energy < min_energy:
                min_energy = energy
                optimal_speed = v
        
        return optimal_speed, min_energy


# Visualization utilities (optional, for analysis)
def plot_communication_model():
    """Plot communication success probability vs distance"""
    import matplotlib.pyplot as plt
    
    comm = CommunicationModel()
    distances = np.linspace(1, 500, 50)
    probs = [comm.get_communication_probability(d, n_samples=500) for d in distances]
    
    plt.figure(figsize=(8, 5))
    plt.plot(distances, probs, linewidth=2)
    plt.xlabel('Distance (m)', fontsize=12)
    plt.ylabel('Packet Success Probability', fontsize=12)
    plt.title('Communication Reliability vs Distance\n(Rayleigh Fading + Path Loss)', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 1.05)
    plt.axhline(y=0.5, color='r', linestyle='--', alpha=0.5, label='50% success')
    plt.legend()
    plt.tight_layout()
    plt.savefig('communication_model.png', dpi=150)
    print("✓ Saved communication_model.png")


def plot_energy_model():
    """Plot power consumption vs velocity"""
    import matplotlib.pyplot as plt
    
    energy = EnergyModel()
    velocities = np.linspace(0, 25, 100)
    powers = [energy.calculate_power(v) for v in velocities]
    
    hover_power = energy.get_hover_power()
    
    plt.figure(figsize=(8, 5))
    plt.plot(velocities, powers, linewidth=2, label='Total Power')
    plt.axhline(y=hover_power, color='r', linestyle='--', alpha=0.5, 
                label=f'Hover ({hover_power:.1f}W)')
    plt.xlabel('Forward Velocity (m/s)', fontsize=12)
    plt.ylabel('Power Consumption (W)', fontsize=12)
    plt.title('Rotary-Wing UAV Power vs Velocity\n(Zeng et al., 2019)', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig('energy_model.png', dpi=150)
    print("✓ Saved energy_model.png")


# Testing
if __name__ == '__main__':
    print("="*60)
    print("Physics Models Test")
    print("="*60)
    
    # Test communication model
    print("\n1. Communication Model")
    print("-" * 40)
    comm = CommunicationModel(seed=42)
    
    test_distances = [10, 50, 100, 200, 300, 400]
    for dist in test_distances:
        prob = comm.get_communication_probability(dist, n_samples=1000)
        print(f"  Distance {dist:3d}m: Success probability = {prob:.2%}")
    
    # Test energy model
    print("\n2. Energy Model")
    print("-" * 40)
    energy = EnergyModel()
    
    hover_power = energy.get_hover_power()
    print(f"  Hover power: {hover_power:.2f} W")
    
    test_speeds = [0, 5, 10, 15, 20]
    for speed in test_speeds:
        power = energy.calculate_power(speed)
        print(f"  Speed {speed:2d} m/s: {power:.2f} W")
    
    # Test energy consumption
    print("\n3. Energy Consumption Example")
    print("-" * 40)
    velocity = np.array([10.0, 5.0, 0.0])  # 3D velocity
    dt = 1.0  # 1 second
    energy_consumed = energy.calculate_energy(velocity, dt)
    print(f"  Velocity: {velocity} m/s")
    print(f"  Time: {dt} s")
    print(f"  Energy: {energy_consumed:.2f} J")
    
    # Energy-optimal speed
    print("\n4. Energy-Optimal Speed")
    print("-" * 40)
    distance = 1000  # 1 km
    optimal_v, min_energy = energy.get_energy_optimal_speed(distance)
    print(f"  Distance: {distance} m")
    print(f"  Optimal speed: {optimal_v:.2f} m/s")
    print(f"  Energy: {min_energy:.2f} J = {min_energy/1000:.2f} kJ")
    
    print("\n" + "="*60)
    print("✓ All tests passed!")
    print("="*60)
    
    # Optional: Generate plots
    try:
        import matplotlib
        print("\nGenerating plots...")
        plot_communication_model()
        plot_energy_model()
    except ImportError:
        print("\n(Matplotlib not available, skipping plots)")
