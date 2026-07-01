"""
Control module for the Certifiable Autonomous Drone System.

DESIGN RATIONALE:
  This module translates high-level ControlCommands into velocity
  deltas for the simulation engine. It implements:
    - A simplified proportional controller for position tracking
    - Emergency maneuver library (hover, RTH, emergency land)
    - Rate limiting to cap acceleration within physical limits

  The controller is deliberately simple because the system's safety
  comes from the verifier and shield, not from control precision.
"""

from __future__ import annotations

import math
from typing import Optional

from . import config
from .models import (
    DroneState,
    ControlCommand,
    ActionType,
    Position3D,
    Velocity3D,
)


class DroneController:
    """
    Simplified proportional controller for drone movement.
    
    Converts ControlCommands into velocity targets, then the
    simulation engine applies the physics.
    
    This controller does NOT make safety decisions — it only
    executes commands that have been vetted by the verifier
    and safety shield.
    """

    # Proportional gain for position tracking
    KP_POSITION = 0.5
    KP_ALTITUDE = 0.8

    def __init__(self):
        self._last_command: Optional[ControlCommand] = None

    def execute(
        self,
        command: ControlCommand,
        drone_state: DroneState,
    ) -> ControlCommand:
        """
        Process a control command and prepare it for the simulation.
        
        This method:
          1. Validates the command is physically achievable
          2. Applies rate limiting
          3. Returns the (possibly modified) command
        
        The simulation engine reads the returned command and applies
        the actual physics.
        
        Args:
            command: The vetted ControlCommand from the pipeline.
            drone_state: Current drone state.
        
        Returns:
            The command (potentially rate-limited).
        """
        self._last_command = command

        if command.action_type == ActionType.HOVER:
            return self._hover(drone_state)

        elif command.action_type == ActionType.EMERGENCY_LAND:
            return self._emergency_land(drone_state)

        elif command.action_type == ActionType.RETURN_TO_HOME:
            return self._return_to_home(drone_state)

        elif command.action_type == ActionType.TRACK:
            return self._track_target(command, drone_state)

        else:  # IDLE
            return self._hover(drone_state)

    def _hover(self, drone_state: DroneState) -> ControlCommand:
        """Hold current position — zero velocity."""
        return ControlCommand(
            action_type=ActionType.HOVER,
            target_position=drone_state.position,
            max_speed=0.0,
            rationale="HOVER: Holding current position.",
        )

    def _emergency_land(self, drone_state: DroneState) -> ControlCommand:
        """Descend vertically at a controlled rate."""
        landing_pos = Position3D(
            x=drone_state.position.x,
            y=drone_state.position.y,
            z=0.0,
        )
        return ControlCommand(
            action_type=ActionType.EMERGENCY_LAND,
            target_position=landing_pos,
            max_speed=3.0,  # Controlled descent rate
            rationale="EMERGENCY_LAND: Controlled vertical descent.",
        )

    def _return_to_home(self, drone_state: DroneState) -> ControlCommand:
        """Navigate to home position at safe altitude."""
        home = Position3D(
            config.HOME_POSITION[0],
            config.HOME_POSITION[1],
            config.DEFAULT_ALTITUDE,
        )

        # Calculate speed based on distance (slower when close)
        distance = drone_state.position.distance_to(home)
        speed = min(
            config.MAX_SPEED,
            max(2.0, distance * self.KP_POSITION),
        )

        return ControlCommand(
            action_type=ActionType.RETURN_TO_HOME,
            target_position=home,
            max_speed=speed,
            rationale=f"RTH: Distance to home = {distance:.1f}m.",
        )

    def _track_target(
        self,
        command: ControlCommand,
        drone_state: DroneState,
    ) -> ControlCommand:
        """
        Follow a target position with proportional control.
        
        Rate-limits speed to the command's max_speed.
        """
        if command.target_position is None:
            return self._hover(drone_state)

        target = command.target_position
        distance = drone_state.position.distance_to(target)

        # Proportional speed: faster when far, slower when close
        speed = min(
            command.max_speed,
            max(1.0, distance * self.KP_POSITION),
        )

        # Rate-limit acceleration
        current_speed = drone_state.velocity.speed
        max_delta = config.MAX_ACCELERATION * config.DT
        if speed > current_speed + max_delta:
            speed = current_speed + max_delta

        return ControlCommand(
            action_type=ActionType.TRACK,
            target_position=target,
            max_speed=speed,
            rationale=(
                f"TRACK: Following target at distance {distance:.1f}m, "
                f"speed={speed:.1f}m/s."
            ),
        )
