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
    WorldState,
)


class DroneController:
    """
    Advanced reactive controller for drone movement.
    
    Implements:
      - Discrete-time Wind Observer for active feedforward compensation.
      - Artificial Potential Field (APF) reactive collision avoidance
        against other drones, humans, and geofence boundaries.
    """

    # Proportional gain for fallback position tracking
    KP_POSITION = 0.5
    KP_ALTITUDE = 0.8

    def __init__(self):
        self._last_command: Optional[ControlCommand] = None
        self._prev_position: Optional[Position3D] = None
        self._prev_cmd_vel: Optional[Velocity3D] = None
        self._wind_est_x = 0.0
        self._wind_est_y = 0.0
        self._wind_est_z = 0.0

    def execute(
        self,
        command: ControlCommand,
        drone_state: DroneState,
        world_state: WorldState,
    ) -> ControlCommand:
        """
        Process a control command and prepare it for the simulation.
        
        Args:
            command: The vetted ControlCommand from the pipeline.
            drone_state: Current drone state.
            world_state: Full WorldState (for dynamic obstacles).
        
        Returns:
            The rate-limited, wind-compensated, obstacle-avoiding ControlCommand.
        """
        # 1. Update Wind Observer
        self._update_wind_observer(drone_state)

        self._last_command = command

        # 2. Execute Action
        if command.action_type == ActionType.HOVER:
            cmd = self._hover(drone_state)
        elif command.action_type == ActionType.EMERGENCY_LAND:
            cmd = self._emergency_land(drone_state)
        elif command.action_type == ActionType.RETURN_TO_HOME:
            cmd = self._return_to_home(drone_state, world_state)
        elif command.action_type == ActionType.TRACK:
            cmd = self._track_target(command, drone_state, world_state)
        else:  # IDLE
            cmd = self._hover(drone_state)

        # 3. Store states for next tick
        self._prev_position = drone_state.position
        if cmd.action_type in (ActionType.TRACK, ActionType.RETURN_TO_HOME) and cmd.target_position:
            dt = config.DT
            vx = (cmd.target_position.x - drone_state.position.x) / dt
            vy = (cmd.target_position.y - drone_state.position.y) / dt
            vz = (cmd.target_position.z - drone_state.position.z) / dt
            self._prev_cmd_vel = Velocity3D(vx, vy, vz)
        else:
            if cmd.action_type == ActionType.HOVER:
                self._prev_cmd_vel = Velocity3D(0.0, 0.0, 0.0)
            elif cmd.action_type == ActionType.EMERGENCY_LAND:
                self._prev_cmd_vel = Velocity3D(0.0, 0.0, -3.0)
            else:
                self._prev_cmd_vel = Velocity3D(0.0, 0.0, 0.0)

        return cmd

    def _update_wind_observer(self, drone_state: DroneState) -> None:
        """Estimate wind disturbance using velocity tracking error."""
        if self._prev_position is not None and self._prev_cmd_vel is not None:
            dt = config.DT
            # Calculate actual velocity achieved in the last tick
            v_act_x = (drone_state.position.x - self._prev_position.x) / dt
            v_act_y = (drone_state.position.y - self._prev_position.y) / dt
            v_act_z = (drone_state.position.z - self._prev_position.z) / dt

            # Tracking error = actual - expected (commanded)
            err_x = v_act_x - self._prev_cmd_vel.vx
            err_y = v_act_y - self._prev_cmd_vel.vy
            err_z = v_act_z - self._prev_cmd_vel.vz

            # Low-pass filter update
            alpha = config.WIND_OBSERVER_ALPHA
            self._wind_est_x = (1 - alpha) * self._wind_est_x + alpha * err_x
            self._wind_est_y = (1 - alpha) * self._wind_est_y + alpha * err_y
            self._wind_est_z = (1 - alpha) * self._wind_est_z + alpha * err_z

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

    def _return_to_home(self, drone_state: DroneState, world_state: WorldState) -> ControlCommand:
        """Navigate to home position with active collision avoidance."""
        home = Position3D(
            config.HOME_POSITION[0],
            config.HOME_POSITION[1],
            config.DEFAULT_ALTITUDE,
        )
        distance = drone_state.position.distance_to(home)
        speed = min(
            config.MAX_SPEED,
            max(2.0, distance * self.KP_POSITION),
        )
        rth_cmd = ControlCommand(
            action_type=ActionType.RETURN_TO_HOME,
            target_position=home,
            max_speed=speed,
            rationale=f"RTH: Distance to home = {distance:.1f}m.",
        )
        return self._track_target(rth_cmd, drone_state, world_state)

    def _track_target(
        self,
        command: ControlCommand,
        drone_state: DroneState,
        world_state: WorldState,
    ) -> ControlCommand:
        """
        Follow target using Artificial Potential Fields and Wind Observer.
        """
        if command.target_position is None:
            return self._hover(drone_state)

        target = command.target_position
        pos = drone_state.position

        # ── 1. ATTRACTIVE FORCE ──
        dx = target.x - pos.x
        dy = target.y - pos.y
        dz = target.z - pos.z
        dist_2d = (dx**2 + dy**2)**0.5

        F_att_x = 0.0
        F_att_y = 0.0

        if dist_2d > 0.1:
            # Switch to linear boundary to prevent infinite force at distance
            d_trans = config.APF_DIST_TRANSITION
            att_mag = config.APF_K_ATT * (d_trans if dist_2d > d_trans else dist_2d)
            F_att_x = (dx / dist_2d) * att_mag
            F_att_y = (dy / dist_2d) * att_mag

        F_att_z = dz * self.KP_ALTITUDE

        # ── 2. REPULSIVE FORCES (Obstacles) ──
        F_rep_x = 0.0
        F_rep_y = 0.0

        for obj in world_state.objects:
            if obj.id == command.rationale.split("target=")[-1].strip() or (
                hasattr(command, "target_position") and command.target_position == obj.position
            ):
                continue  # Skip tracking target itself

            # Direction from obstacle to drone
            odx = pos.x - obj.position.x
            ody = pos.y - obj.position.y

            # Break collinearity symmetry to allow lateral steering
            if abs(ody) < 0.1 and abs(odx) > 0.1:
                ody = 0.5  # Positive nudge sideways

            dist_obs = (odx**2 + ody**2)**0.5

            if dist_obs < 0.1:
                dist_obs = 0.1

            # Select parameters based on obstacle type
            if obj.type == "human":
                rho_0 = config.APF_INFLUENCE_HUMAN
                k_rep = config.APF_K_REP_HUMAN
            else:
                rho_0 = config.APF_INFLUENCE_DRONE
                k_rep = config.APF_K_REP_DRONE

            if dist_obs <= rho_0:
                # F_rep = k_rep * (1/d - 1/rho_0) * (1/d^2) * unit_vector
                rep_mag = k_rep * (1.0 / dist_obs - 1.0 / rho_0) * (1.0 / (dist_obs**2))
                F_rep_x += rep_mag * (odx / dist_obs)
                F_rep_y += rep_mag * (ody / dist_obs)

        # ── 3. REPULSIVE FORCES (Geofence Boundaries) ──
        (min_x, min_y), (max_x, max_y) = config.GEOFENCE_BOUNDS
        buf = config.APF_FENCE_BUF
        k_fence = config.APF_K_FENCE

        # Left Boundary
        dist_left = pos.x - min_x
        if dist_left <= buf:
            dist_left = max(0.1, dist_left)
            F_rep_x += k_fence * (1.0 / dist_left - 1.0 / buf) * (1.0 / (dist_left**2))

        # Right Boundary
        dist_right = max_x - pos.x
        if dist_right <= buf:
            dist_right = max(0.1, dist_right)
            F_rep_x -= k_fence * (1.0 / dist_right - 1.0 / buf) * (1.0 / (dist_right**2))

        # Bottom Boundary
        dist_bottom = pos.y - min_y
        if dist_bottom <= buf:
            dist_bottom = max(0.1, dist_bottom)
            F_rep_y += k_fence * (1.0 / dist_bottom - 1.0 / buf) * (1.0 / (dist_bottom**2))

        # Top Boundary
        dist_top = max_y - pos.y
        if dist_top <= buf:
            dist_top = max(0.1, dist_top)
            F_rep_y -= k_fence * (1.0 / dist_top - 1.0 / buf) * (1.0 / (dist_top**2))

        # ── 4. VELOCITY SUMMATION & WIND COMPENSATION ──
        v_des_x = F_att_x + F_rep_x
        v_des_y = F_att_y + F_rep_y
        v_des_z = F_att_z

        v_cmd_x = v_des_x - config.WIND_COMP_GAIN * self._wind_est_x
        v_cmd_y = v_des_y - config.WIND_COMP_GAIN * self._wind_est_y
        v_cmd_z = v_des_z - config.WIND_COMP_GAIN * self._wind_est_z

        # ── 5. LIMITS AND ACCELERATION RATE LIMITING ──
        speed = (v_cmd_x**2 + v_cmd_y**2 + v_cmd_z**2)**0.5
        max_speed = command.max_speed

        if speed > max_speed and speed > 0:
            v_cmd_x = (v_cmd_x / speed) * max_speed
            v_cmd_y = (v_cmd_y / speed) * max_speed
            v_cmd_z = (v_cmd_z / speed) * max_speed
            speed = max_speed

        current_speed = drone_state.velocity.speed
        max_delta = config.MAX_ACCELERATION * config.DT
        if speed > current_speed + max_delta:
            scale = (current_speed + max_delta) / speed
            v_cmd_x *= scale
            v_cmd_y *= scale
            v_cmd_z *= scale
            speed = current_speed + max_delta

        # Virtual steering waypoint formulation
        virtual_target = Position3D(
            x=pos.x + v_cmd_x * config.DT,
            y=pos.y + v_cmd_y * config.DT,
            z=pos.z + v_cmd_z * config.DT,
        )

        return ControlCommand(
            action_type=command.action_type,
            target_position=virtual_target,
            max_speed=speed,
            rationale=(
                f"{command.action_type.name}: APF avoidance active. "
                f"Wind correction: ({self._wind_est_x:.1f}, {self._wind_est_y:.1f}) m/s."
            ),
        )

