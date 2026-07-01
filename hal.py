"""
Hardware Abstraction Layer (HAL) for the Certifiable Autonomous Drone System.

DESIGN RATIONALE:
  The HAL defines abstract interfaces that both the simulation engine
  and real hardware drivers implement. This allows the SAME safety
  pipeline (Verifier → Shield → Control) to run identically regardless
  of whether data comes from simulation or real sensors.

  Swap the backend by changing one config flag:
    MODE = "simulation"  →  SimulationBackend
    MODE = "hardware"    →  HardwareBackend (MAVLink + sensors)

CERTIFICATION NOTE:
  The safety pipeline code NEVER changes between sim and hardware.
  Only the HAL backend changes. This means all safety tests remain
  valid for the real system.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum, auto
from typing import List, Optional, Tuple

from .models import (
    Position3D,
    Velocity3D,
    TrackedObject,
    DroneState,
    Environment,
    ControlCommand,
)


# ──────────────────────────────────────────────
# OPERATING MODE
# ──────────────────────────────────────────────

class OperatingMode(Enum):
    SIMULATION = "simulation"
    HARDWARE = "hardware"
    HARDWARE_SITL = "sitl"  # Software-in-the-loop (ArduPilot SITL)


# ──────────────────────────────────────────────
# SENSOR INTERFACE
# ──────────────────────────────────────────────

class SensorInterface(ABC):
    """
    Abstract interface for all sensor systems.
    
    Implementations:
      - SimulationSensors (from simulation.py + perception.py)
      - HardwareSensors (from MAVLink + camera + LiDAR)
    """

    @abstractmethod
    def get_drone_state(self) -> DroneState:
        """Read current drone state from sensors."""
        ...

    @abstractmethod
    def get_environment(self) -> Environment:
        """Read current environmental conditions."""
        ...

    @abstractmethod
    def get_detected_objects(self) -> List[TrackedObject]:
        """Get objects detected by the perception system."""
        ...

    @abstractmethod
    def is_healthy(self) -> bool:
        """Check if all sensors are operational."""
        ...

    @abstractmethod
    def get_health_report(self) -> dict:
        """Get detailed health status per sensor."""
        ...


# ──────────────────────────────────────────────
# ACTUATOR INTERFACE
# ──────────────────────────────────────────────

class ActuatorInterface(ABC):
    """
    Abstract interface for drone actuation.
    
    Implementations:
      - SimulationActuator (updates SimulationEngine)
      - HardwareActuator (sends MAVLink commands to Pixhawk)
    """

    @abstractmethod
    def send_command(self, command: ControlCommand) -> bool:
        """
        Send a control command to the drone.
        
        Returns True if command was acknowledged.
        """
        ...

    @abstractmethod
    def arm(self) -> bool:
        """Arm the motors. Returns True on success."""
        ...

    @abstractmethod
    def disarm(self) -> bool:
        """Disarm the motors. Returns True on success."""
        ...

    @abstractmethod
    def is_armed(self) -> bool:
        """Check if motors are currently armed."""
        ...

    @abstractmethod
    def emergency_stop(self) -> None:
        """
        IMMEDIATELY disarm motors.
        
        This is the software kill switch. Hardware RC kill switch
        is independent and takes priority.
        """
        ...


# ──────────────────────────────────────────────
# RC SAFETY INTERFACE
# ──────────────────────────────────────────────

class RCSafetyInterface(ABC):
    """
    Abstract interface for RC safety systems.
    
    The RC kill switch is the ULTIMATE safety authority.
    It operates at the hardware level, independent of all software.
    """

    @abstractmethod
    def is_rc_connected(self) -> bool:
        """Check if RC transmitter is connected."""
        ...

    @abstractmethod
    def is_kill_switch_active(self) -> bool:
        """
        Check if the RC kill switch has been activated.
        
        When active: ALL motors must stop IMMEDIATELY.
        """
        ...

    @abstractmethod
    def get_rc_channels(self) -> dict:
        """Get current RC channel values."""
        ...

    @abstractmethod
    def get_flight_mode(self) -> str:
        """Get the current flight mode set by RC."""
        ...


# ──────────────────────────────────────────────
# TELEMETRY INTERFACE
# ──────────────────────────────────────────────

class TelemetryInterface(ABC):
    """
    Abstract interface for ground station communication.
    """

    @abstractmethod
    def send_status(self, status: dict) -> bool:
        """Send status update to ground station."""
        ...

    @abstractmethod
    def is_connected(self) -> bool:
        """Check if ground station link is active."""
        ...


# ──────────────────────────────────────────────
# DRONE BACKEND (COMBINES ALL INTERFACES)
# ──────────────────────────────────────────────

class DroneBackend(ABC):
    """
    Combined interface for a complete drone backend.
    
    This is what the main pipeline uses. It wraps sensors,
    actuators, RC safety, and telemetry into one interface.
    """

    @abstractmethod
    def initialize(self) -> bool:
        """
        Initialize all hardware. Returns True on success.
        
        For hardware: open serial ports, connect MAVLink, etc.
        For simulation: set up the simulation engine.
        """
        ...

    @abstractmethod
    def shutdown(self) -> None:
        """Safely shut down all systems."""
        ...

    @abstractmethod
    def step(self, dt: float) -> None:
        """
        Advance one time step.
        
        For simulation: run physics step.
        For hardware: read latest sensor data.
        """
        ...

    @property
    @abstractmethod
    def sensors(self) -> SensorInterface:
        ...

    @property
    @abstractmethod
    def actuator(self) -> ActuatorInterface:
        ...

    @property
    @abstractmethod
    def rc_safety(self) -> Optional[RCSafetyInterface]:
        """RC safety — None for simulation."""
        ...

    @property
    @abstractmethod
    def telemetry(self) -> Optional[TelemetryInterface]:
        """Telemetry — None if not available."""
        ...

    @property
    @abstractmethod
    def mode(self) -> OperatingMode:
        """Current operating mode."""
        ...


# ──────────────────────────────────────────────
# SIMULATION BACKEND (wraps existing code)
# ──────────────────────────────────────────────

class SimulationBackend(DroneBackend):
    """
    Backend for simulation mode.
    
    Wraps the existing SimulationEngine + PerceptionPipeline
    into the DroneBackend interface.
    """

    def __init__(self, seed: int = 42):
        from .simulation import SimulationEngine
        from .perception import PerceptionPipeline

        self._sim = SimulationEngine(seed=seed)
        self._perception = PerceptionPipeline(seed=seed + 1)
        self._sensors = _SimSensors(self._sim, self._perception)
        self._actuator = _SimActuator(self._sim)
        self._armed = False

    def initialize(self) -> bool:
        return True

    def shutdown(self) -> None:
        pass

    def step(self, dt: float = None) -> None:
        self._sim.step(dt)

    @property
    def sensors(self) -> SensorInterface:
        return self._sensors

    @property
    def actuator(self) -> ActuatorInterface:
        return self._actuator

    @property
    def rc_safety(self) -> Optional[RCSafetyInterface]:
        return None  # No RC in simulation

    @property
    def telemetry(self) -> Optional[TelemetryInterface]:
        return None

    @property
    def mode(self) -> OperatingMode:
        return OperatingMode.SIMULATION

    # Expose simulation engine for scenario setup
    @property
    def engine(self):
        return self._sim


class _SimSensors(SensorInterface):
    """Simulation sensor wrapper."""

    def __init__(self, sim, perception):
        self._sim = sim
        self._perception = perception

    def get_drone_state(self) -> DroneState:
        return self._sim.get_drone_state()

    def get_environment(self) -> Environment:
        return self._sim.get_environment()

    def get_detected_objects(self) -> List[TrackedObject]:
        gt = self._sim.get_ground_truth_objects()
        ds = self._sim.get_drone_state()
        env = self._sim.get_environment()
        return self._perception.process(gt, ds, env)

    def is_healthy(self) -> bool:
        return True

    def get_health_report(self) -> dict:
        return {"gps": "OK", "imu": "OK", "camera": "OK", "battery": "OK"}


class _SimActuator(ActuatorInterface):
    """Simulation actuator wrapper."""

    def __init__(self, sim):
        self._sim = sim
        self._armed = False

    def send_command(self, command: ControlCommand) -> bool:
        self._sim.apply_command(command)
        return True

    def arm(self) -> bool:
        self._armed = True
        return True

    def disarm(self) -> bool:
        self._armed = False
        return True

    def is_armed(self) -> bool:
        return self._armed

    def emergency_stop(self) -> None:
        self._armed = False
