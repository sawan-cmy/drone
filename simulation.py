"""
Simulation environment for the Certifiable Autonomous Drone System.

DESIGN RATIONALE:
  This module provides the ground-truth physics simulation. It is the
  ONLY source of truth — all other modules (perception, world model)
  derive their data from this via the sensor model.

  The simulation is deliberately simple (no quaternion dynamics, no
  aerodynamic modelling) because the focus of this system is on the
  SAFETY ARCHITECTURE, not on flight physics fidelity.

FAILURE MODES SIMULATED:
  - Battery drain (proportional to speed + base rate)
  - Wind disturbance (random gusts)
  - GPS degradation (configurable)
  - Sensor noise (applied in perception module, not here)
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Tuple

from . import config
from .models import (
    Position3D,
    Velocity3D,
    TrackedObject,
    DroneState,
    Environment,
    GeofenceStatus,
    ControlCommand,
    ActionType,
)


class SimulatedObject:
    """
    A ground-truth object in the simulation world.
    
    These are the TRUE positions — the perception module adds noise.
    """

    def __init__(
        self,
        obj_id: str,
        obj_type: str,
        position: Position3D,
        velocity: Velocity3D,
    ):
        self.id = obj_id
        self.type = obj_type
        self.position = position
        self.velocity = velocity

    def step(self, dt: float) -> None:
        """Advance object position by one time step."""
        self.position = Position3D(
            x=self.position.x + self.velocity.vx * dt,
            y=self.position.y + self.velocity.vy * dt,
            z=max(0.0, self.position.z + self.velocity.vz * dt),
        )

    def to_tracked_object(self, confidence: float = 1.0) -> TrackedObject:
        """Convert to a TrackedObject (ground truth, full confidence)."""
        return TrackedObject(
            id=self.id,
            type=self.type,
            position=self.position,
            velocity=self.velocity,
            confidence=confidence,
        )


class SimulationEngine:
    """
    Core physics simulation engine.
    
    Manages the ground-truth state of the drone and all objects.
    Applies simplified physics each tick.
    
    IMPORTANT: This is a SIMULATION. In a real system, this would be
    replaced by actual sensor hardware. The rest of the pipeline
    (perception → LLM → verifier → shield → control) is designed
    to work identically with real or simulated data.
    """

    def __init__(self, seed: Optional[int] = None):
        """
        Initialize the simulation.
        
        Args:
            seed: Random seed for reproducibility. Critical for
                  deterministic test replay.
        """
        self._rng = random.Random(seed)

        # Drone ground-truth state
        self._drone_position = Position3D(
            x=0.0,
            y=0.0,
            z=config.DEFAULT_ALTITUDE,
        )
        self._drone_velocity = Velocity3D(0.0, 0.0, 0.0)
        self._battery = config.BATTERY_FULL
        self._heading = 0.0

        # Environment state
        self._wind_speed = 0.0
        self._wind_direction = 0.0
        self._visibility = 1.0
        self._gps_health = 1.0

        # Tracked objects in the world
        self._objects: Dict[str, SimulatedObject] = {}

        # Time tracking
        self._time = 0.0
        self._tick = 0

    # ── Object management ──

    def add_object(
        self,
        obj_id: str,
        obj_type: str,
        position: Position3D,
        velocity: Velocity3D = Velocity3D(),
    ) -> None:
        """Add a ground-truth object to the simulation."""
        self._objects[obj_id] = SimulatedObject(
            obj_id, obj_type, position, velocity
        )

    def remove_object(self, obj_id: str) -> None:
        """Remove an object from the simulation."""
        self._objects.pop(obj_id, None)

    def get_objects(self) -> List[SimulatedObject]:
        """Get all ground-truth objects."""
        return list(self._objects.values())

    # ── Environment control ──

    def set_wind(self, speed: float, direction: float = 0.0) -> None:
        """Set the current wind conditions."""
        self._wind_speed = speed
        self._wind_direction = direction

    def set_visibility(self, visibility: float) -> None:
        """Set visibility [0.0, 1.0]."""
        self._visibility = max(0.0, min(1.0, visibility))

    def set_gps_health(self, health: float) -> None:
        """Set GPS health [0.0, 1.0]."""
        self._gps_health = max(0.0, min(1.0, health))

    def set_battery(self, level: float) -> None:
        """Override battery level (for scenario setup)."""
        self._battery = max(0.0, min(100.0, level))

    def set_drone_position(self, position: Position3D) -> None:
        """Override drone position (for scenario setup)."""
        self._drone_position = position

    # ── Physics step ──

    def step(self, dt: Optional[float] = None) -> None:
        """
        Advance the simulation by one time step.
        
        1. Move all objects
        2. Apply wind disturbance to drone
        3. Drain battery
        4. Update time counters
        """
        if dt is None:
            dt = config.DT

        # Move all tracked objects
        for obj in self._objects.values():
            obj.step(dt)

        # Apply wind disturbance to drone velocity
        wind_effect_x = 0.0
        wind_effect_y = 0.0
        if self._wind_speed > 0:
            wind_rad = math.radians(self._wind_direction)
            wind_effect_x = (
                self._wind_speed * math.cos(wind_rad) * 0.1 * dt
            )
            wind_effect_y = (
                self._wind_speed * math.sin(wind_rad) * 0.1 * dt
            )

        # Update drone position based on velocity + wind
        new_x = (
            self._drone_position.x
            + self._drone_velocity.vx * dt
            + wind_effect_x
        )
        new_y = (
            self._drone_position.y
            + self._drone_velocity.vy * dt
            + wind_effect_y
        )
        new_z = max(
            0.0,
            self._drone_position.z + self._drone_velocity.vz * dt,
        )
        self._drone_position = Position3D(new_x, new_y, new_z)

        # Apply drag to drone velocity
        drag = 1.0 - config.DRAG_COEFFICIENT
        self._drone_velocity = Velocity3D(
            self._drone_velocity.vx * drag,
            self._drone_velocity.vy * drag,
            self._drone_velocity.vz * drag,
        )

        # Battery drain
        speed = self._drone_velocity.speed
        drain = (
            config.BATTERY_DRAIN_RATE
            + config.BATTERY_DRAIN_PER_SPEED * speed
        ) * dt
        self._battery = max(0.0, self._battery - drain)

        # Random wind gusts
        if self._rng.random() < 0.05:  # 5% chance of gust per tick
            gust = self._rng.uniform(
                config.WIND_GUST_MIN, config.WIND_GUST_MAX * 0.3
            )
            self._wind_speed = min(
                config.WIND_GUST_MAX,
                self._wind_speed + gust,
            )
            self._wind_direction = self._rng.uniform(0, 360)

        # Tick counters
        self._time += dt
        self._tick += 1

    # ── Command application ──

    def apply_command(self, command: ControlCommand) -> None:
        """
        Apply a control command to the drone.
        
        This translates high-level commands to velocity changes.
        The actual physics happen in step().
        """
        if command.action_type == ActionType.HOVER:
            # Zero out velocity → hold position
            self._drone_velocity = Velocity3D(0.0, 0.0, 0.0)

        elif command.action_type == ActionType.EMERGENCY_LAND:
            # Descend at controlled rate, zero horizontal
            self._drone_velocity = Velocity3D(0.0, 0.0, -3.0)

        elif command.action_type == ActionType.RETURN_TO_HOME:
            # Navigate toward home position
            home = Position3D(*config.HOME_POSITION)
            target = Position3D(home.x, home.y, config.DEFAULT_ALTITUDE)
            self._set_velocity_toward(target, command.max_speed)

        elif command.action_type == ActionType.TRACK:
            if command.target_position:
                self._set_velocity_toward(
                    command.target_position, command.max_speed
                )

        elif command.action_type == ActionType.IDLE:
            self._drone_velocity = Velocity3D(0.0, 0.0, 0.0)

    def _set_velocity_toward(
        self, target: Position3D, max_speed: float
    ) -> None:
        """Compute velocity vector toward a target, capped by max speed."""
        dx = target.x - self._drone_position.x
        dy = target.y - self._drone_position.y
        dz = target.z - self._drone_position.z
        dist = (dx ** 2 + dy ** 2 + dz ** 2) ** 0.5

        if dist < 0.1:
            self._drone_velocity = Velocity3D(0.0, 0.0, 0.0)
            return

        # Normalize and scale by max speed (with acceleration cap)
        scale = min(max_speed, config.MAX_ACCELERATION * config.DT + self._drone_velocity.speed)
        scale = min(scale, max_speed)
        factor = scale / dist

        new_vx = dx * factor
        new_vy = dy * factor
        new_vz = dz * factor

        self._drone_velocity = Velocity3D(new_vx, new_vy, new_vz)
        self._heading = math.degrees(math.atan2(dy, dx))

    # ── State getters ──

    def _compute_geofence_status(self) -> GeofenceStatus:
        """Determine drone's position relative to the geofence."""
        (min_x, min_y), (max_x, max_y) = config.GEOFENCE_BOUNDS
        x = self._drone_position.x
        y = self._drone_position.y
        buf = config.GEOFENCE_BUFFER_METERS

        if x < min_x or x > max_x or y < min_y or y > max_y:
            return GeofenceStatus.OUTSIDE

        if (
            x < min_x + buf
            or x > max_x - buf
            or y < min_y + buf
            or y > max_y - buf
        ):
            return GeofenceStatus.BUFFER_ZONE

        return GeofenceStatus.INSIDE

    def get_drone_state(self) -> DroneState:
        """Get the current ground-truth drone state."""
        return DroneState(
            position=self._drone_position,
            velocity=self._drone_velocity,
            altitude=self._drone_position.z,
            battery=self._battery,
            geofence_status=self._compute_geofence_status(),
            heading=self._heading,
        )

    def get_environment(self) -> Environment:
        """Get the current environment conditions."""
        return Environment(
            visibility=self._visibility,
            wind_speed=self._wind_speed,
            wind_direction=self._wind_direction,
            gps_health=self._gps_health,
        )

    def get_ground_truth_objects(self) -> List[TrackedObject]:
        """Get all objects at ground-truth positions (confidence=1.0)."""
        return [obj.to_tracked_object(1.0) for obj in self._objects.values()]

    @property
    def time(self) -> float:
        return self._time

    @property
    def tick(self) -> int:
        return self._tick
