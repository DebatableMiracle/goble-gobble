# V6 System Parameters Reference

## Quick Reference: All Numerical Specifications for Reproducibility

### UAV (Drone) Parameters

| Parameter | Value | Unit |
|-----------|-------|------|
| Max speed | 20.0 | m/s |
| Battery capacity | 10,000 | J (10 kJ) |
| Collection range | 100.0 | m |
| Communication range | 300.0 | m |
| Number of drones | 5 | (default) |

### IoT Node Parameters  

| Parameter | Value | Unit |
|-----------|-------|------|
| Packet generation rate λ | 0.5 | packets/step |
| Time-to-live (TTL) | 100 | steps |
| Buffer capacity | 20 | packets |
| Number of nodes | 30 | (default) |
| Max speed (mobile) | 2.0 | m/s |
| Gauss-Markov α | 0.75 | - |
| Gauss-Markov mean speed | 1.0 | m/s |
| Gauss-Markov σ | 0.5 | m/s |

### Environment Bounds

| Dimension | Range | Unit |
|-----------|-------|------|
| X (length) | [0, 500] | m |
| Y (width) | [0, 500] | m |
| Z (altitude) | [0, 200] | m |

### SINR Communication Parameters

| Parameter | Value | Unit |
|-----------|-------|------|
| Transmit power | 20 | dBm (100 mW) |
| Carrier frequency | 2.4 | GHz |
| Path loss exponent α | 2.5 | - |
| Noise power | -90 | dBm |
| SINR threshold | 10 | dB |
| Reference distance | 1.0 | m |
| Reference loss | 40.0 | dB |

### Rotary-Wing Energy Parameters

| Parameter | Value | Unit |
|-----------|-------|------|
| Blade profile power P_0 | 79.8 | W |
| Induced power P_i | 88.6 | W |
| Rotor tip speed | 120 | m/s |
| Induced velocity v_0 | 4.03 | m/s |
| Drag ratio d_0 | 0.6 | - |
| Air density ρ | 1.225 | kg/m³ |
| Rotor solidity s | 0.05 | - |
| Rotor disc area A | 0.503 | m² |
| UAV mass m | 1.5 | kg |
| Hover power | 168.4 | W |

**Battery Life with Rotary Model**:
- Hovering: ~59 steps
- @ 10 m/s: ~45 steps  
- @ 20 m/s: ~28 steps

⚠️ **IMPORTANT**: Episodes typically terminate at 50-70 steps with rotary energy, NOT the full 500 steps.

---

_For detailed explanations, see ARCHITECTURE.md Section 3_
