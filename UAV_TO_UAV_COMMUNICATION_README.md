
# UAV-to-UAV Communication Model Documentation
**Version:** v4 Environment (`decentralized_env_v4.py`)

## Overview

v4 implements a probabilistic communication model based on Signal-to-Interference-plus-Noise Ratio (SINR), incorporating both large-scale path loss and small-scale fading.

## Communication Model Specifications

The communication model determines whether a packet sent by one UAV is successfully received by another. This is governed by the `CommunicationModel` class in `physics_models.py`.

### 1. Path Loss Model (Large-Scale Fading)
The signal attenuation due to distance is modeled using the **Log-Distance Path Loss Model**:

$$ PL(d) = PL(d_0) + 10 \cdot \alpha \cdot \log_{10}\left(\frac{d}{d_0}\right) $$

**Parameters:**
- $d$: Distance between transmitter and receiver (meters)
- $d_0$: Reference distance (default: 1.0 m)
- $PL(d_0)$: Path loss at reference distance (default: 40.0 dB, corresponding to Free Space Path Loss at 2.4 GHz)
- $\alpha$: Path loss exponent (default: 2.5).
    - $\alpha = 2.0$: Free space (Line-of-Sight)
    - $\alpha = 2.7 - 3.5$: Urban areas (Non-Line-of-Sight)

### 2. Multipath Fading (Small-Scale Fading)
To account for signal fluctuations due to multipath propagation (scattering, reflection), the model adds **Rayleigh Fading**:

- The channel gain $|h|^2$ is sampled from an Exponential distribution: $|h|^2 \sim \text{Exp}(1)$.
- In dB, this is represented as: $F_{dB} = 10 \log_{10}(|h|^2)$.

*Note: Rayleigh fading is a standard model for environments without a strong Line-of-Sight (LoS) component, typical in dense urban FANET scenarios.*

### 3. Signal-to-Interference-plus-Noise Ratio (SINR)
The instantaneous received power ($P_{rx}$) is calculated as:

$$ P_{rx, dBm} = P_{tx, dBm} - PL(d)_{dB} + F_{dB} $$

The SINR is then derived using the thermal noise floor ($P_{noise}$):

$$ SINR_{dB} = P_{rx, dBm} - P_{noise, dBm} $$

**Parameters:**
- $P_{tx}$: Transmit power (default: 20 dBm $\approx$ 100 mW)
- $P_{noise}$: Noise floor (default: -90 dBm)

### 4. Packet Reception Condition
A message is essentially defined as "successfully received" if the SINR exceeds a required threshold:

$$ \text{Success} \iff SINR_{dB} \ge \gamma_{th} $$

- $\gamma_{th}$: SINR Threshold (default: 10.0 dB)

## Scope & Usage in Simulation

### Where is this applied?
This model is applied **exclusively to UAV-to-UAV (Inter-Drone) communication**. 
- **UAV-to-UAV Link:** Subject to Rayleigh Fading + Path Loss. Drones may fail to receive messages from neighbors if the signal is too weak.
- **UAV-to-Node (Ground) Link:** Modeled as a reliable link within a fixed radius (`collection_range`). The physics model does not currently apply to the data collection phase, only to the coordination phase.

### What is communicated? (The "Parameters")
When the $k=5$ drones communicate, they are attempting to broadcast a `DroneMessage` containing their state to coordinate and avoid conflicts. If the communication succeeds (based on the physics model above), the receiving drone gets:
1.  **Sender ID:** Who is sending.
2.  **Position:** Current $(x, y, z)$ coordinates.
3.  **Energy Level:** Current battery state.
4.  **Target Node:** ID of the IoT node the sender is currently planning to visit.
5.  **ETA:** Estimated time of arrival at that target.
6.  **Visit History:** List of recently visited nodes (to avoid redundant visits).


---

## Energy Consumption Model

While not strictly "communication," the `decentralized_env_v4` also couples movement with a realistic rotary-wing energy model derived specifically from research literature.

**Derived From:**
> **Zeng, Y., Xu, J., & Zhang, R. (2019). "Energy minimization for wireless communication with rotary-wing UAV." *IEEE Transactions on Wireless Communications*, 18(4), 2329-2345.**

**Power Consumption Formula:**
The instantaneous power $P(v)$ for a UAV flying at speed $v$ is modeled as:

$$ P(v) = \underbrace{P_0 \left(1 + \frac{3v^2}{U_{tip}^2}\right)}_{\text{Blade Profile Power}} + \underbrace{P_i \left(\sqrt{1 + \frac{v^4}{4v_0^4}} - \frac{v^2}{2v_0^2}\right)^{1/2}}_{\text{Induced Power}} + \underbrace{\frac{1}{2} d_0 \rho s A v^3}_{\text{Parasitic Power}} $$

Where:
- $P_0$: Blade profile power in hover
- $U_{tip}$: Rotor tip speed
- $v_0$: Mean rotor induced velocity
- $d_0$: Fuselage drag ratio
- $\rho$: Air density
- $A$: Rotor disc area

---

## research Context & References

### Communication Model
The communication model is derived from **standard wireless channel modeling texts** rather than a single specific paper. It aggregates:
1.  **Friis Transmission Equation** (for the reference path loss).
2.  **Log-Normal Shadowing / Log-distance Law** (standard generalized path loss).
3.  **Rayleigh Fading** (standard stochastic fading model).

**Standard References:**
- *T. S. Rappaport, "Wireless Communications: Principles and Practice," Prentice Hall, 2002.*
- *A. Goldsmith, "Wireless Communications," Cambridge University Press, 2005.*

### Energy Model
The energy model is an **exact implementation** of the theoretical model proposed by Zeng et al., which is a seminal work in the field of UAV-assisted communications.

- **Primary Source:** Zeng, Y., Xu, J., & Zhang, R. (2019).
- **Secondary Source:** Zeng, Y., Zhang, R., & Lim, T. J. (2016). "Wireless communications with unmanned aerial vehicles: opportunities and challenges." *IEEE Communications Magazine*.
