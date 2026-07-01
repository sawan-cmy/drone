"""
Immutable data models for the Certifiable Autonomous Drone System.

DESIGN RATIONALE:
  All models are frozen dataclasses. This guarantees that state cannot be
  silently mutated between pipeline stages, which is critical for:
    1. Auditability — what was logged is what was used
    2. Reproducibility — same input always produces same output
    3. Thread safety — if we ever parallelize

CERTIFICATION NOTE:
  Every field has a documented purpose. Adding or removing fields
  requires updating the audit serializer and all downstream consumers.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from enum import Enum, auto
from typing import List, Optional, Tuple


# ──────────────────────────────────────────────
# ENUMERATIONS
# ──────────────────────────────────────────────

class ActionType(Enum):
    """Possible high-level actions the control module can execute."""
    TRACK = auto()        # Follow a target
    HOVER = auto()        # Hold current position
    RETURN_TO_HOME = auto()  # Navigate back to launch point
    EMERGENCY_LAND = auto()  # Immediate descent to ground
    IDLE = auto()         # No active task


class IntentType(Enum):
    """Types of intent the LLM proposer can generate."""
    TRACK = "TRACK"
    OBSERVE = "OBSERVE"
    PATROL = "PATROL"
    RETURN = "RETURN"
    HOLD = "HOLD"


class GeofenceStatus(Enum):
    """Drone's position relative to the geofence boundary."""
    INSIDE = "INSIDE"
    BUFFER_ZONE = "BUFFER_ZONE"  # Inside but near edge
    OUTSIDE = "OUTSIDE"          # Violation!


# ──────────────────────────────────────────────
# SPATIAL PRIMITIVES
# ──────────────────────────────────────────────

@dataclass(frozen=True)
class Position3D:
    """3D position in meters (NED or ENU, simulation-local frame)."""
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0  # altitude (positive = up)

    def distance_to(self, other: Position3D) -> float:
        """Euclidean distance to another position."""
        return (
            (self.x - other.x) ** 2
            + (self.y - other.y) ** 2
            + (self.z - other.z) ** 2
        ) ** 0.5

    def distance_2d(self, other: Position3D) -> float:
        """Horizontal distance only (ignoring altitude)."""
        return (
            (self.x - other.x) ** 2
            + (self.y - other.y) ** 2
        ) ** 0.5


@dataclass(frozen=True)
class Velocity3D:
    """3D velocity in m/s."""
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0

    @property
    def speed(self) -> float:
        """Scalar speed magnitude."""
        return (self.vx ** 2 + self.vy ** 2 + self.vz ** 2) ** 0.5

    @property
    def horizontal_speed(self) -> float:
        """Horizontal speed only."""
        return (self.vx ** 2 + self.vy ** 2) ** 0.5


# ──────────────────────────────────────────────
# TRACKED OBJECTS
# ──────────────────────────────────────────────

@dataclass(frozen=True)
class TrackedObject:
    """
    An object detected by the perception pipeline.

    Attributes:
        id: Unique identifier for this object.
        type: Classification (vehicle, human, animal, drone, unknown).
        position: Estimated position (may be noisy).
        velocity: Estimated velocity (may be noisy).
        confidence: Detection confidence [0.0, 1.0]. Lower values mean
                     the perception system is less certain this object
                     is real or correctly classified.
    """
    id: str
    type: str
    position: Position3D
    velocity: Velocity3D
    confidence: float  # 0.0 to 1.0


# ──────────────────────────────────────────────
# DRONE STATE
# ──────────────────────────────────────────────

@dataclass(frozen=True)
class DroneState:
    """
    Complete state of the drone at a single point in time.

    SAFETY NOTE:
      battery and geofence_status are the two most critical fields.
      Both are checked by the symbolic verifier AND the runtime shield
      independently.
    """
    position: Position3D
    velocity: Velocity3D
    altitude: float          # Redundant with position.z for clarity
    battery: float           # Percentage [0.0, 100.0]
    geofence_status: GeofenceStatus
    heading: float = 0.0     # Degrees, 0 = North


# ──────────────────────────────────────────────
# ENVIRONMENT
# ──────────────────────────────────────────────

@dataclass(frozen=True)
class Environment:
    """
    Environmental conditions affecting drone operations.

    Attributes:
        visibility: [0.0, 1.0] where 1.0 is perfect visibility.
        wind_speed: Current wind speed in m/s.
        wind_direction: Wind direction in degrees.
        gps_health: [0.0, 1.0] where 1.0 is perfect GPS signal.
    """
    visibility: float = 1.0
    wind_speed: float = 0.0
    wind_direction: float = 0.0
    gps_health: float = 1.0


# ──────────────────────────────────────────────
# WORLD STATE (aggregated snapshot)
# ──────────────────────────────────────────────

@dataclass(frozen=True)
class WorldState:
    """
    Complete snapshot of the world at a single simulation tick.
    This is the primary input to the LLM intent proposer.
    """
    objects: Tuple[TrackedObject, ...]
    drone_state: DroneState
    environment: Environment
    timestamp: float  # Simulation time in seconds
    tick: int         # Simulation tick number


# ──────────────────────────────────────────────
# INTENT (LLM output, advisory only)
# ──────────────────────────────────────────────

@dataclass(frozen=True)
class IntentConstraints:
    """Constraints proposed by the LLM alongside the intent."""
    avoid_types: Tuple[str, ...] = ("human",)
    max_altitude: float = 120.0
    min_battery_return: float = 20.0


@dataclass(frozen=True)
class Intent:
    """
    A proposed intent from the LLM.

    SAFETY NOTE:
      This is ADVISORY ONLY. The symbolic verifier will independently
      check all constraints. The LLM's self-reported constraints are
      logged for auditability but not trusted.
    """
    intent_type: IntentType
    target_id: Optional[str]
    constraints: IntentConstraints
    time_horizon: float      # Seconds
    confidence: float        # LLM's self-reported confidence [0.0, 1.0]
    raw_output: str = ""     # Original LLM output string for audit


# ──────────────────────────────────────────────
# SAFETY VERDICT (from symbolic verifier)
# ──────────────────────────────────────────────

@dataclass(frozen=True)
class SafetyVerdict:
    """
    Result of the symbolic verifier's constraint checking.

    CERTIFICATION NOTE:
      - `allowed` is the final decision. If False, the intent MUST be rejected.
      - `violations` lists every constraint that was violated, not just the first.
      - `rationale` is a human-readable explanation for the audit trail.
    """
    allowed: bool
    violations: Tuple[str, ...] = ()
    rationale: str = ""


# ──────────────────────────────────────────────
# CONTROL COMMAND (final output to drone)
# ──────────────────────────────────────────────

@dataclass(frozen=True)
class ControlCommand:
    """
    The actual command sent to the drone's flight controller.

    This is produced AFTER the symbolic verifier and safety shield
    have both approved or overridden the LLM's intent.
    """
    action_type: ActionType
    target_position: Optional[Position3D] = None
    max_speed: float = 5.0
    rationale: str = ""  # Why this command was chosen


# ──────────────────────────────────────────────
# AUDIT RECORD
# ──────────────────────────────────────────────

@dataclass(frozen=True)
class AuditRecord:
    """
    Complete record of one decision cycle.

    Every tick produces one AuditRecord. This is the primary
    artifact for post-flight review and certification evidence.
    """
    tick: int
    timestamp: float
    world_state: WorldState
    proposed_intent: Optional[Intent]
    safety_verdict: Optional[SafetyVerdict]
    shield_override: Optional[str]  # None if no override
    final_command: ControlCommand
    rationale_chain: Tuple[str, ...]  # Ordered list of decision reasons


# ──────────────────────────────────────────────
# SERIALIZATION HELPERS
# ──────────────────────────────────────────────

def _serialize(obj) -> dict:
    """Recursively serialize dataclasses and enums to JSON-safe dicts."""
    if hasattr(obj, '__dataclass_fields__'):
        result = {}
        for k, v in asdict(obj).items():
            result[k] = v
        return result
    elif isinstance(obj, Enum):
        return obj.value
    elif isinstance(obj, (tuple, list)):
        return [_serialize(item) for item in obj]
    elif isinstance(obj, frozenset):
        return sorted(list(obj))
    return obj


def serialize_record(record: AuditRecord) -> str:
    """Serialize an AuditRecord to a JSON string for logging."""
    data = _serialize(record)
    return json.dumps(data, default=str, separators=(",", ":"))
