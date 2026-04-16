"""
decentralized_env_v4plus.py
FANET-style decentralized drone coordination — V4+ (Enhanced Logging Edition)

Built on top of V4.5 with the following additions:
  - Per-step metric accumulators exposed via get_metrics() / get_episode_metrics()
  - IL-Min tracking (minimum information-loss packets remaining = TTL-critical packets)
  - Per-node AoI tracking (proper AoI = time since last collection per node)
  - Buffer-fill % per step (for TensorBoard step-level graphs)
  - Energy efficiency: J/packet
  - Communication: success rate, failure count
  - Critical-node count (nodes >80% full) per step
  - All metrics reset cleanly on episode reset

Physics:
  - Rayleigh fading + path loss (V4)
  - Rotary-wing UAV energy consumption — Zeng et al. 2019 (V4)
  - Probabilistic UAV-to-Node data collection via fading (V4.5)

Observation space: 115-dim (identical to V4/V4.5 — drop-in replacement)
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional

# Physics models — same as V4
try:
    from physics_models import CommunicationModel, EnergyModel
except ImportError:
    from src.rl.decentralized_env.physics_models import CommunicationModel, EnergyModel


# ---------------------------------------------------------------------------
# Data Classes
# ---------------------------------------------------------------------------

@dataclass
class IoTNode:
    """Single IoT sensor node."""
    id: int
    pos: np.ndarray          # (x, y, z)
    buffer: List[int]        # List of packet timestamps
    gen_rate: float          # packets per step  (Poisson λ)
    priority: float = 1.0
    max_buffer: int = 20     # buffer capacity (packets)
    last_visited_by: int = -1
    last_visited_time: int = 0
    total_generated: int = 0
    total_overflowed: int = 0
    total_expired: int = 0
    total_collected: int = 0

    def step(self, current_time: int, ttl: int) -> Tuple[int, int, int]:
        """Generate packets, expire old ones.
        Returns: (generated, expired, overflowed)"""
        n_gen = np.random.poisson(self.gen_rate)
        generated = 0
        overflowed = 0

        for _ in range(n_gen):
            if len(self.buffer) < self.max_buffer:
                self.buffer.append(current_time)
                generated += 1
            else:
                overflowed += 1   # Buffer overflow → information loss

        before = len(self.buffer)
        self.buffer = [t for t in self.buffer if current_time - t < ttl]
        expired = before - len(self.buffer)

        # Track per-node lifetime counters
        self.total_generated  += generated
        self.total_overflowed += overflowed
        self.total_expired    += expired

        return generated, expired, overflowed

    def collect(self, current_time: int, drone_id: int) -> Tuple[int, float]:
        """Collect all packets. Returns (count, avg_age)."""
        if not self.buffer:
            return 0, 0.0

        n_collected = len(self.buffer)
        avg_age = sum(current_time - t for t in self.buffer) / n_collected

        self.buffer = []
        self.last_visited_by   = drone_id
        self.last_visited_time = current_time
        self.total_collected   += n_collected
        return n_collected, avg_age

    @property
    def urgency(self) -> float:
        """Buffer fill ratio [0, 1]."""
        return len(self.buffer) / self.max_buffer if self.max_buffer > 0 else 0.0

    @property
    def oldest_packet_age(self) -> int:
        """Timestamp of the oldest packet (for AoI)."""
        return self.buffer[0] if self.buffer else 0


@dataclass
class DroneMessage:
    """Broadcast message shared between drones."""
    sender_id: int
    pos: np.ndarray
    energy: float
    target_node_id: int
    target_node_pos: Optional[np.ndarray]
    eta_to_target: float
    recently_visited: List[int] = field(default_factory=list)


@dataclass
class Drone:
    """Single drone agent."""
    id: int
    pos: np.ndarray
    energy: float = 200_000.0       # Joules  (200 kJ  ≈ DJI Phantom)
    max_energy: float = 200_000.0
    speed: float = 20.0             # m/s
    collection_range: float = 100.0
    comm_range: float = 300.0
    target_node_id: int = -1
    target_node_pos: Optional[np.ndarray] = None
    visited_history: List[int] = field(default_factory=list)
    total_energy_consumed: float = 0.0
    total_packets_collected: int = 0

    def move(self, velocity: np.ndarray, dt: float, energy_model):
        self.pos += velocity * dt
        cost = energy_model.calculate_energy(velocity, dt)
        self.energy -= cost
        self.total_energy_consumed += cost

    def distance_to(self, point: np.ndarray) -> float:
        return float(np.linalg.norm(self.pos - point))

    def broadcast_message(self) -> DroneMessage:
        eta = np.inf
        if self.target_node_id >= 0 and self.target_node_pos is not None:
            dist = self.distance_to(self.target_node_pos)
            eta  = dist / self.speed if self.speed > 0 else np.inf

        return DroneMessage(
            sender_id      = self.id,
            pos            = self.pos.copy(),
            energy         = self.energy,
            target_node_id = self.target_node_id,
            target_node_pos= self.target_node_pos.copy() if self.target_node_pos is not None else None,
            eta_to_target  = eta,
            recently_visited = self.visited_history[-5:].copy()
        )

    def record_visit(self, node_id: int):
        self.visited_history.append(node_id)
        if len(self.visited_history) > 10:
            self.visited_history.pop(0)

    @property
    def alive(self) -> bool:
        return self.energy > 0


# ---------------------------------------------------------------------------
# Main Environment
# ---------------------------------------------------------------------------

class NetworkAwareIoTEnv:
    """
    V4+ Environment — identical behaviour to V4.5 but with a rich
    per-step metrics dictionary and a ``get_metrics()`` helper so that
    training scripts can log to TensorBoard at any frequency.

    Key extra tracking vs V4.5
    --------------------------
    step_metrics  : updated every call to step()
    episode_metrics: cumulative counters, reset on reset()

    Observation space: 115-dim (same as V4/V4.5)
    """

    def __init__(
        self,
        n_drones: int = 5,
        n_nodes:  int = 30,
        bounds:   Tuple[float, float, float] = (500, 500, 200),
        max_steps: int = 600,
        packet_ttl: int = 150,
        comm_range:  float = 300.0,
        collection_range: float = 100.0,
        seed: int = 0,
        enable_communication_failures: bool = True,
        enable_realistic_energy:      bool = True,
    ):
        self.n_drones  = n_drones
        self.n_nodes   = n_nodes
        self.bounds    = np.array(bounds, dtype=np.float32)
        self.max_steps = max_steps
        self.packet_ttl = packet_ttl
        self.comm_range  = comm_range
        self.collection_range = collection_range
        self.rng = np.random.default_rng(seed)

        self.comm_model   = CommunicationModel(seed=seed) if enable_communication_failures else None
        self.energy_model = EnergyModel() if enable_realistic_energy else None
        self.enable_comm_failures     = enable_communication_failures
        self.enable_realistic_energy  = enable_realistic_energy

        self.drones: List[Drone]   = []
        self.nodes:  List[IoTNode] = []
        self.step_count = 0

        # Will be populated by reset()
        self.network_stats: Dict = {}
        self.step_metrics:  Dict = {}

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def reset(self) -> List[np.ndarray]:
        self.step_count = 0

        self.network_stats = {
            # Cumulative packet counters
            'total_generated':  0,
            'total_collected':  0,
            'total_expired':    0,
            'total_overflow':   0,
            # Per-step averages (updated each step)
            'avg_buffer_fill':  0.0,
            'avg_aoi':          0.0,
            'collection_rate':  0.0,
            'critical_nodes':   [],
            # Energy
            'total_energy_consumed': 0.0,
            'avg_energy_remaining':  1.0,
            'drones_alive':          self.n_drones,
            # Communication
            'comm_success_rate':     1.0,
            'comm_failed_count':     0,
            # V4.5 collection fading failures
            'failed_collection_attempts': 0,
            # IL-Min: packets with age > 80% of TTL (about to expire)
            'il_min_count': 0,
            # Energy efficiency
            'energy_per_packet_j':   0.0,
        }

        # Spawn drones in a circle around the centre
        center = self.bounds / 2
        self.drones = []
        for i in range(self.n_drones):
            angle = 2 * np.pi * i / self.n_drones
            pos   = center + np.array([100 * np.cos(angle), 100 * np.sin(angle), 50.0])
            self.drones.append(Drone(
                id=i, pos=pos,
                comm_range=self.comm_range,
                collection_range=self.collection_range
            ))

        # Spawn IoT nodes
        self.nodes = []
        for i in range(self.n_nodes):
            pos = self.rng.uniform([50, 50, 0], self.bounds - [50, 50, 150])
            self.nodes.append(IoTNode(
                id=i, pos=pos, buffer=[],
                gen_rate=self.rng.uniform(0.3, 0.7),
                priority=self.rng.uniform(0.5, 2.0)
            ))

        return [self._get_obs(d) for d in self.drones]

    # ------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------

    def step(self, actions: np.ndarray) -> Tuple[List[np.ndarray], List[float], bool, Dict]:
        """
        actions : array of shape (n_drones, 3) — normalised velocities in [-1, 1]
        Returns : (obs_list, rewards, done, info)
        """
        self.step_count += 1

        # ----------------------------------------------------------------
        # 1. IoT node update — generate / expire / overflow
        # ----------------------------------------------------------------
        step_gen = step_exp = step_ovf = 0
        for node in self.nodes:
            g, e, o = node.step(self.step_count, self.packet_ttl)
            step_gen += g
            step_exp += e
            step_ovf += o

        self.network_stats['total_generated'] += step_gen
        self.network_stats['total_expired']   += step_exp
        self.network_stats['total_overflow']  += step_ovf

        # ----------------------------------------------------------------
        # 2. Communication phase (with optional Rayleigh fading)
        # ----------------------------------------------------------------
        messages, comm_attempted, comm_successful = self._exchange_messages()

        if comm_attempted > 0:
            self.network_stats['comm_success_rate'] = comm_successful / comm_attempted
            self.network_stats['comm_failed_count'] += (comm_attempted - comm_successful)

        # ----------------------------------------------------------------
        # 3. Drone move + collect
        # ----------------------------------------------------------------
        rewards = []
        for i, drone in enumerate(self.drones):
            if not drone.alive:
                rewards.append(-10.0)
                continue

            velocity = np.clip(actions[i], -1, 1) * drone.speed

            if self.enable_realistic_energy:
                drone.move(velocity, 1.0, self.energy_model)
            else:
                drone.pos += velocity * 1.0
                speed = np.linalg.norm(velocity)
                drone.energy -= 0.1 * speed + 0.5
                drone.total_energy_consumed += 0.1 * speed + 0.5

            drone.pos = np.clip(drone.pos, 0, self.bounds)

            reward = self._collect_with_enhanced_reward(drone, messages, step_exp, step_ovf)
            rewards.append(reward)

        # ----------------------------------------------------------------
        # 4. Update network statistics
        # ----------------------------------------------------------------
        self._update_network_stats()

        # AoI: time since last collection per node (proper definition)
        total_aoi = sum(self.step_count - n.last_visited_time for n in self.nodes)
        avg_aoi   = total_aoi / self.n_nodes if self.n_nodes > 0 else 0.0
        self.network_stats['avg_aoi'] = avg_aoi

        # Collection rate
        gen = self.network_stats['total_generated']
        if gen > 0:
            self.network_stats['collection_rate'] = (
                self.network_stats['total_collected'] / gen
            )

        # IL-Min: packets approaching TTL expiry (age > 80% of TTL)
        il_min = sum(
            1 for n in self.nodes
            for t in n.buffer
            if (self.step_count - t) > 0.8 * self.packet_ttl
        )
        self.network_stats['il_min_count'] = il_min

        # Energy efficiency
        total_e   = self.network_stats['total_energy_consumed']
        total_col = self.network_stats['total_collected']
        self.network_stats['energy_per_packet_j'] = (
            total_e / max(1, total_col)
        )

        # ----------------------------------------------------------------
        # 5. Build observations
        # ----------------------------------------------------------------
        obs  = [self._get_obs(d, messages) for d in self.drones]
        done = (self.step_count >= self.max_steps) or all(not d.alive for d in self.drones)

        info = {
            'step': self.step_count,
            # Per-step slice (useful for step-level logging)
            'step_generated': step_gen,
            'step_expired':   step_exp,
            'step_overflow':  step_ovf,
            **self.network_stats,
        }

        return obs, rewards, done, info

    # ------------------------------------------------------------------
    # Communication
    # ------------------------------------------------------------------

    def _exchange_messages(self) -> Tuple[Dict[int, List[DroneMessage]], int, int]:
        messages = {}
        total_attempted = total_successful = 0

        for drone in self.drones:
            if not drone.alive:
                messages[drone.id] = []
                continue

            received = []
            for other in self.drones:
                if other.id == drone.id or not other.alive:
                    continue
                dist = drone.distance_to(other.pos)
                if self.enable_comm_failures:
                    total_attempted += 1
                    if dist <= self.comm_range and self.comm_model.attempt_communication(dist):
                        received.append(other.broadcast_message())
                        total_successful += 1
                else:
                    total_attempted += 1
                    if dist <= self.comm_range:
                        received.append(other.broadcast_message())
                        total_successful += 1

            messages[drone.id] = received

        return messages, total_attempted, total_successful

    # ------------------------------------------------------------------
    # Reward
    # ------------------------------------------------------------------

    def _collect_with_enhanced_reward(
        self,
        drone: Drone,
        messages: Dict,
        step_expired: int,
        step_overflow: int
    ) -> float:

        if not drone.alive:
            return 0.0

        total_reward = 0.0
        drone_messages = messages.get(drone.id, [])

        # Shaping: approach nearest urgent node
        nearest_urgent_dist    = np.inf
        nearest_urgent_urgency = 0.0

        for node in self.nodes:
            dist = drone.distance_to(node.pos)

            if node.urgency > 0.3 and dist < nearest_urgent_dist:
                nearest_urgent_dist    = dist
                nearest_urgent_urgency = node.urgency

            if dist <= drone.collection_range:
                # V4.5 probabilistic collection (Rayleigh fading)
                if self.enable_comm_failures and not self.comm_model.attempt_communication(dist):
                    self.network_stats['failed_collection_attempts'] += 1
                    continue

                # Conflict detection
                conflict = any(
                    msg.target_node_id == node.id and
                    msg.eta_to_target < dist / drone.speed
                    for msg in drone_messages
                )

                n_collected, avg_age = node.collect(self.step_count, drone.id)

                if n_collected > 0:
                    base_reward     = n_collected * 10.0
                    priority_bonus  = node.priority * n_collected * 5.0
                    urgency_bonus   = node.urgency  * n_collected * 3.0
                    aoi_penalty     = -avg_age * 0.05

                    recently_by_others = any(
                        node.id in msg.recently_visited for msg in drone_messages
                    )
                    coord_bonus    = 2.0 if not recently_by_others else -1.0
                    conflict_pen   = -2.0 if conflict else 0.0

                    total_reward += (
                        base_reward + priority_bonus + urgency_bonus +
                        aoi_penalty + coord_bonus + conflict_pen
                    )

                    self.network_stats['total_collected'] += n_collected
                    drone.total_packets_collected          += n_collected
                    drone.record_visit(node.id)

                    if drone.target_node_id == node.id:
                        drone.target_node_id  = -1
                        drone.target_node_pos = None

        # Approach shaping
        if nearest_urgent_dist < np.inf:
            approach_bonus = (1.0 - nearest_urgent_dist / 300.0) * nearest_urgent_urgency * 0.5
            total_reward  += approach_bonus

        # Network-wide penalties (shared equally among drones)
        total_reward += -(step_expired  / max(1, self.n_drones)) * 0.5
        total_reward += -(step_overflow / max(1, self.n_drones)) * 0.3

        # Alive bonus
        total_reward += 0.2

        return total_reward

    # ------------------------------------------------------------------
    # Network stats update
    # ------------------------------------------------------------------

    def _update_network_stats(self):
        if self.nodes:
            fills = [n.urgency for n in self.nodes]
            self.network_stats['avg_buffer_fill']  = float(np.mean(fills))
            self.network_stats['critical_nodes']   = [n.id for n in self.nodes if n.urgency > 0.8]

        alive_drones = [d for d in self.drones if d.alive]
        if alive_drones:
            self.network_stats['total_energy_consumed'] = sum(
                d.total_energy_consumed for d in alive_drones
            )
            self.network_stats['avg_energy_remaining'] = float(np.mean(
                [d.energy / d.max_energy for d in alive_drones]
            ))
            self.network_stats['drones_alive'] = len(alive_drones)
        else:
            self.network_stats['drones_alive']         = 0
            self.network_stats['avg_energy_remaining'] = 0.0

    # ------------------------------------------------------------------
    # Public metric helpers (used by training scripts for logging)
    # ------------------------------------------------------------------

    def get_metrics(self) -> Dict:
        """
        Return a flat dict of all current metrics, ready to be logged.
        Call after step() at any frequency you like.
        """
        ns  = self.network_stats
        gen = max(1, ns['total_generated'])
        col = max(1, ns['total_collected'])

        return {
            # --- Packet counters ---
            'packets/generated':    ns['total_generated'],
            'packets/collected':    ns['total_collected'],
            'packets/expired_ttl':  ns['total_expired'],
            'packets/overflow':     ns['total_overflow'],
            'packets/lost_total':   ns['total_expired'] + ns['total_overflow'],

            # --- Information Loss ---
            'IL/IL_buffer_overflow':  ns['total_overflow'],
            'IL/IL_ttl_expiration':   ns['total_expired'],
            'IL/IL_total':            ns['total_expired'] + ns['total_overflow'],
            'IL/IL_rate_percent':     ((ns['total_expired'] + ns['total_overflow']) / gen) * 100.0,
            'IL/IL_min_count':        ns['il_min_count'],   # packets near TTL expiry

            # --- Collection ---
            'performance/collection_rate':        ns['collection_rate'],
            'performance/packet_delivery_ratio':  (ns['total_collected'] / gen) * 100.0,

            # --- Age of Information ---
            'AoI/avg_aoi_steps': ns['avg_aoi'],

            # --- Buffer ---
            'buffer/avg_fill_percent':      ns['avg_buffer_fill'] * 100.0,
            'buffer/critical_nodes_count':  len(ns['critical_nodes']),
            'buffer/overflow_rate_percent': (ns['total_overflow'] / gen) * 100.0,

            # --- Energy ---
            'energy/total_consumed_joules':    ns['total_energy_consumed'],
            'energy/avg_remaining_percent':    ns['avg_energy_remaining'] * 100.0,
            'energy/drones_alive':             ns['drones_alive'],
            'energy/energy_per_packet_joules': ns['energy_per_packet_j'],

            # --- Communication ---
            'communication/success_rate_percent': ns['comm_success_rate'] * 100.0,
            'communication/failed_messages':      ns['comm_failed_count'],
            'communication/failed_collections':   ns['failed_collection_attempts'],

            # --- Step ---
            'env/step': self.step_count,
        }

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------

    def _get_obs(self, drone: Drone, messages: Optional[Dict] = None) -> np.ndarray:
        """
        115-dimensional observation — identical structure to V4/V4.5.
        Own(10) + Drones(5×6=30) + Nodes(10×7=70) + Network(5) = 115
        """
        obs = []

        # 1. Own state (10)
        norm_pos = (drone.pos - self.bounds / 2) / (self.bounds / 2)
        obs.extend([
            norm_pos[0], norm_pos[1], norm_pos[2],
            drone.energy / drone.max_energy,
            self.step_count / self.max_steps,
            1.0 if drone.alive else 0.0,
            float(drone.target_node_id) / max(1, self.n_nodes) if drone.target_node_id >= 0 else -1.0,
            drone.total_energy_consumed / drone.max_energy,
            0.0, 0.0   # padding
        ])

        # 2. Nearby drones (5 × 6 = 30)
        drone_messages = messages.get(drone.id, []) if messages else []
        drone_feats = []
        for msg in drone_messages:
            rel_pos = (msg.pos - drone.pos) / 200.0
            dist    = float(np.linalg.norm(rel_pos))
            drone_feats.append((dist, [
                rel_pos[0], rel_pos[1], rel_pos[2],
                msg.energy / drone.max_energy,
                float(msg.target_node_id) / max(1, self.n_nodes) if msg.target_node_id >= 0 else -1.0,
                min(msg.eta_to_target / 10.0, 1.0)
            ]))
        drone_feats.sort(key=lambda x: x[0])
        for _, feats in drone_feats[:5]:
            obs.extend(feats)
        for _ in range(5 - len(drone_feats[:5])):
            obs.extend([0, 0, 0, 0, 0, 0])

        # 3. Nearby nodes (10 × 7 = 70)
        node_feats = []
        for node in self.nodes:
            rel_pos = (node.pos - drone.pos) / 200.0
            dist    = float(np.linalg.norm(rel_pos))
            others_targeting = sum(
                1 for msg in drone_messages if msg.target_node_id == node.id
            )
            score = dist / max(0.1, node.urgency + 0.1)
            node_feats.append((score, [
                rel_pos[0], rel_pos[1], rel_pos[2],
                node.urgency,
                node.priority / 2.0,
                float(self.step_count - node.last_visited_time) / max(1, self.step_count),
                float(others_targeting) / max(1, self.n_drones)
            ]))
        node_feats.sort(key=lambda x: x[0])
        for _, feats in node_feats[:10]:
            obs.extend(feats)
        for _ in range(10 - len(node_feats[:10])):
            obs.extend([0, 0, 0, 0, 0, 0, 0])

        # 4. Network stats (5)
        obs.extend([
            self.network_stats['avg_buffer_fill'],
            len(self.network_stats['critical_nodes']) / max(1, self.n_nodes),
            self.network_stats['collection_rate'],
            float(self.network_stats['total_expired']) / max(1, self.network_stats['total_generated']),
            self.network_stats['avg_energy_remaining'],
        ])

        return np.array(obs, dtype=np.float32)


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    print("=" * 60)
    print("V4+ Environment Smoke Test")
    print("=" * 60)

    env = NetworkAwareIoTEnv(n_drones=3, n_nodes=10, max_steps=100)
    obs = env.reset()
    print(f"Obs shape : {obs[0].shape}")   # should be (115,)

    total_r = 0.0
    for step in range(100):
        actions = np.random.uniform(-1, 1, (3, 3))
        obs, rewards, done, info = env.step(actions)
        total_r += sum(rewards)

        if step % 25 == 0:
            m = env.get_metrics()
            print(f"\nStep {step:3d}  CR={m['performance/collection_rate']:.2%}"
                  f"  IL%={m['IL/IL_rate_percent']:.1f}%"
                  f"  AoI={m['AoI/avg_aoi_steps']:.1f}"
                  f"  E_rem={m['energy/avg_remaining_percent']:.1f}%"
                  f"  IL-Min={m['IL/IL_min_count']}")
        if done:
            break

    print(f"\nTotal reward: {total_r:.2f}")
    print("=" * 60)
