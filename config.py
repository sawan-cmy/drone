"""
Configuration constants for the Certifiable Autonomous Drone System.

All tunable parameters are defined here. No magic numbers in the codebase.
Every constant has a safety rationale documented.

CERTIFICATION NOTE:
  Changing any value in this file requires re-running the full test suite.
  Constants are grouped by subsystem for traceability.
"""

from dataclasses import dataclass
from typing import Tuple

# ──────────────────────────────────────────────
# GEOFENCE & SPATIAL LIMITS
# ──────────────────────────────────────────────
# Geofence defines the hard boundary the drone must never cross.
# Format: ((min_x, min_y), (max_x, max_y)) in meters
GEOFENCE_BOUNDS: Tuple[Tuple[float, float], Tuple[float, float]] = (
    (-500.0, -500.0),
    (500.0, 500.0),
)

# Buffer zone inside the geofence where the safety shield starts warning.
# If the drone enters this zone, RTH may be triggered.
GEOFENCE_BUFFER_METERS: float = 50.0

# ──────────────────────────────────────────────
# ALTITUDE LIMITS
# ──────────────────────────────────────────────
# Minimum safe altitude in meters. Below this → EMERGENCY_LAND.
SAFETY_ALTITUDE_MIN: float = 10.0

# Maximum legal altitude in meters (regulatory compliance).
MAX_ALTITUDE: float = 120.0

# Default operating altitude for RTH and idle hover.
DEFAULT_ALTITUDE: float = 50.0

# Home position (launch point) in meters.
HOME_POSITION: Tuple[float, float, float] = (0.0, 0.0, 0.0)

# ──────────────────────────────────────────────
# BATTERY & ENDURANCE
# ──────────────────────────────────────────────
# Full battery percentage.
BATTERY_FULL: float = 100.0

# Minimum battery level (%) to guarantee safe return to home.
# Below this → RTH is mandatory.
BATTERY_RETURN_MARGIN: float = 20.0

# Critical battery level (%) → EMERGENCY_LAND.
BATTERY_CRITICAL: float = 10.0

# Battery drain rate per tick (% per second) during normal flight.
BATTERY_DRAIN_RATE: float = 0.05

# Additional drain per m/s of speed.
BATTERY_DRAIN_PER_SPEED: float = 0.01

# ──────────────────────────────────────────────
# PHYSICS / DYNAMICS
# ──────────────────────────────────────────────
# Simulation tick rate in Hz.
TICK_RATE: float = 10.0

# Time step in seconds (derived).
DT: float = 1.0 / TICK_RATE

# Maximum drone speed in m/s.
MAX_SPEED: float = 15.0

# Maximum acceleration in m/s².
MAX_ACCELERATION: float = 5.0

# Simple drag coefficient (velocity damping per tick).
DRAG_COEFFICIENT: float = 0.02

# ──────────────────────────────────────────────
# ENVIRONMENT
# ──────────────────────────────────────────────
# Maximum wind speed the drone can safely operate in (m/s).
MAX_WIND_SPEED: float = 12.0

# Wind gust magnitude range for simulation.
WIND_GUST_MIN: float = 0.0
WIND_GUST_MAX: float = 15.0

# Minimum visibility (0.0 = blind, 1.0 = perfect) for safe operation.
MIN_VISIBILITY: float = 0.3

# ──────────────────────────────────────────────
# PERCEPTION / SENSORS
# ──────────────────────────────────────────────
# Standard deviation of position noise in meters.
SENSOR_POSITION_NOISE_STD: float = 2.0

# Probability of a sensor dropout per tick (0–1).
SENSOR_DROPOUT_PROBABILITY: float = 0.02

# Confidence threshold: below this, object is considered unreliable.
CONFIDENCE_THRESHOLD: float = 0.5

# Maximum detection range in meters.
MAX_DETECTION_RANGE: float = 200.0

# GPS health threshold (0–1). Below this → degraded mode.
GPS_HEALTH_THRESHOLD: float = 0.5

# ──────────────────────────────────────────────
# LLM PROPOSER
# ──────────────────────────────────────────────
# Hallucination injection rate for testing (0–1).
# In production this MUST be 0.0.
LLM_HALLUCINATION_RATE: float = 0.05

# Timeout for LLM response in seconds.
LLM_TIMEOUT_SECONDS: float = 1.0

# ──────────────────────────────────────────────
# SAFETY SHIELD
# ──────────────────────────────────────────────
# Number of ticks without a valid command before watchdog triggers HOVER.
WATCHDOG_TIMEOUT_TICKS: int = 5

# ──────────────────────────────────────────────
# AUDIT
# ──────────────────────────────────────────────
# Path for the audit log file (relative to working directory).
AUDIT_LOG_PATH: str = "audit_log.jsonl"

# Maximum number of world states to keep in history ring buffer.
WORLD_STATE_HISTORY_SIZE: int = 100

# ──────────────────────────────────────────────
# OBJECT TYPE PRIORITIES (for tracking selection)
# Lower number = higher priority. Humans are NEVER trackable.
# ──────────────────────────────────────────────
OBJECT_TYPE_PRIORITY: dict = {
    "vehicle": 1,
    "animal": 2,
    "drone": 3,
    "unknown": 4,
    "human": 999,  # Never trackable — sentinel value
}

# Types that are NEVER allowed to be tracked.
FORBIDDEN_TRACK_TYPES: frozenset = frozenset({"human"})

# ──────────────────────────────────────────────
# OPERATING MODE
# ──────────────────────────────────────────────
# "simulation" = run with simulated physics (default)
# "hardware"   = connect to real Pixhawk via MAVLink
# "sitl"       = ArduPilot Software-In-The-Loop
OPERATING_MODE: str = "simulation"

# ──────────────────────────────────────────────
# HARDWARE: SERIAL / MAVLINK
# ──────────────────────────────────────────────
# Serial port for Pixhawk connection (Linux / Raspberry Pi)
MAVLINK_SERIAL_PORT: str = "/dev/ttyAMA0"
MAVLINK_SERIAL_BAUD: int = 57600

# USB fallback
MAVLINK_USB_PORT: str = "/dev/ttyACM0"
MAVLINK_USB_BAUD: int = 115200

# Windows serial (uncomment when testing on Windows)
# MAVLINK_SERIAL_PORT: str = "COM3"
# MAVLINK_USB_PORT: str = "COM4"

# ──────────────────────────────────────────────
# HARDWARE: RC SAFETY
# ──────────────────────────────────────────────
# RC channel used for the kill switch (standard: channel 5).
RC_KILL_SWITCH_CHANNEL: int = 5
RC_KILL_SWITCH_ACTIVE_PWM: int = 1800   # PWM > 1800 = KILL
RC_KILL_SWITCH_INACTIVE_PWM: int = 1200  # PWM < 1200 = NORMAL

# ──────────────────────────────────────────────
# HARDWARE: GPS
# ──────────────────────────────────────────────
# Minimum satellites for GPS lock (below this → no arm).
GPS_MIN_SATELLITES: int = 6
GPS_GOOD_SATELLITES: int = 10

# ──────────────────────────────────────────────
# HARDWARE: BATTERY (Real LiPo voltage thresholds)
# ──────────────────────────────────────────────
BATTERY_CELLS: int = 3  # 3S LiPo
BATTERY_CELL_FULL_V: float = 4.2
BATTERY_CELL_NOMINAL_V: float = 3.7
BATTERY_CELL_LOW_V: float = 3.5
BATTERY_CELL_CRITICAL_V: float = 3.3

# ──────────────────────────────────────────────
# HARDWARE: CAMERA
# ──────────────────────────────────────────────
CAMERA_INDEX: int = 0  # /dev/video0
CAMERA_RESOLUTION: tuple = (640, 480)
CAMERA_FPS: int = 15

# ──────────────────────────────────────────────
# HARDWARE: LIDAR
# ──────────────────────────────────────────────
LIDAR_SERIAL_PORT: str = "/dev/ttyS0"
LIDAR_BAUD: int = 115200
LIDAR_ORIENTATION: str = "down"  # "down" for altitude, "forward" for obstacle

# ──────────────────────────────────────────────
# ARTIFICIAL POTENTIAL FIELD (APF) CONSTANTS
# ──────────────────────────────────────────────
APF_K_ATT: float = 1.5           # Attractive force gain
APF_K_REP_DRONE: float = 800.0    # Repulsive force gain for other drones
APF_K_REP_HUMAN: float = 3000.0   # Repulsive force gain for humans
APF_K_FENCE: float = 1500.0       # Repulsive force gain for geofence walls
APF_DIST_TRANSITION: float = 15.0 # Distance threshold to switch attraction modes
APF_INFLUENCE_DRONE: float = 25.0 # Max distance at which drone-repulsion triggers (meters)
APF_INFLUENCE_HUMAN: float = 70.0 # Max distance at which human-repulsion triggers (meters)
APF_FENCE_BUF: float = 60.0       # Max distance at which geofence-repulsion triggers (meters)

# ──────────────────────────────────────────────
# ACTIVE WIND OBSERVER & COMPENSATION
# ──────────────────────────────────────────────
WIND_OBSERVER_ALPHA: float = 0.2  # Observer smoothing filter coefficient [0.1, 0.3]
WIND_COMP_GAIN: float = 1.0       # Feedforward compensation gain [0.0, 1.0]

