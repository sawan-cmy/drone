"""
Runtime Safety Shield for the Certifiable Autonomous Drone System.

DESIGN RATIONALE:
  The safety shield is the LAST LINE OF DEFENSE. It runs EVERY TICK,
  independent of the LLM and symbolic verifier. It reads raw drone
  state and can override any command.

  Properties:
    - NO dependency on LLM or verifier (independent safety layer)
    - Runs even if other components fail
    - Override priority: EMERGENCY_LAND > RETURN_TO_HOME > HOVER > normal
    - Watchdog: if no valid command in N ticks → HOVER

FAILURE MODES HANDLED:
  - Battery critical → EMERGENCY_LAND
  - Battery low (RTH threshold) → RETURN_TO_HOME
  - Geofence breach → RETURN_TO_HOME
  - Geofence buffer zone → RETURN_TO_HOME
  - Altitude too low → HOVER (stop descent)
  - Altitude too high → HOVER (stop ascent)
  - GPS failure → HOVER
  - Wind too high → HOVER
  - Audit log failure → RETURN_TO_HOME
  - Watchdog timeout → HOVER
  - Multiple failures → EMERGENCY_LAND
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from . import config
from .models import (
    DroneState,
    Environment,
    ControlCommand,
    ActionType,
    GeofenceStatus,
    Position3D,
)


class SafetyOverride:
    """Represents a safety override with priority and rationale."""

    def __init__(self, action: ActionType, priority: int, rationale: str):
        self.action = action
        self.priority = priority
        self.rationale = rationale


# Override priority levels (higher = more urgent)
PRIORITY_NORMAL = 0
PRIORITY_HOVER = 10
PRIORITY_RTH = 20
PRIORITY_EMERGENCY = 30


class RuntimeSafetyShield:
    """
    Real-time safety monitor that can override any command.
    
    TRUSTED COMPONENT — the ultimate authority on what the drone does.
    
    This shield has NO dependencies on the LLM or verifier. It reads
    only the raw drone state and environment.
    """

    def __init__(self):
        self._ticks_without_command = 0
        self._failure_count = 0  # Track simultaneous failures

    def check(
        self,
        drone_state: DroneState,
        environment: Environment,
        proposed_command: ControlCommand,
        audit_healthy: bool = True,
    ) -> Tuple[ControlCommand, Optional[str]]:
        """
        Check the proposed command against real-time safety constraints.
        
        Args:
            drone_state: Current drone state.
            environment: Current environment conditions.
            proposed_command: Command from the verifier/control pipeline.
            audit_healthy: Whether the audit logger is functioning.
        
        Returns:
            Tuple of (final_command, override_reason).
            If override_reason is None, the proposed command was accepted.
            If override_reason is set, the command was overridden.
        """
        overrides: List[SafetyOverride] = []
        self._failure_count = 0

        # ── Run all safety checks ──
        self._check_battery_critical(drone_state, overrides)
        self._check_battery_rth(drone_state, overrides)
        self._check_geofence(drone_state, overrides)
        self._check_altitude_low(drone_state, overrides)
        self._check_altitude_high(drone_state, overrides)
        self._check_gps_health(environment, overrides)
        self._check_wind(environment, overrides)
        self._check_audit_health(audit_healthy, overrides)
        self._check_watchdog(proposed_command, overrides)

        # Check for multiple simultaneous failures → EMERGENCY_LAND
        if self._failure_count >= 3:
            overrides.append(SafetyOverride(
                action=ActionType.EMERGENCY_LAND,
                priority=PRIORITY_EMERGENCY,
                rationale=(
                    f"MULTI_FAILURE: {self._failure_count} simultaneous "
                    f"safety issues detected. Emergency landing."
                ),
            ))

        # If no overrides, accept the proposed command
        if not overrides:
            # Reset watchdog only for valid (non-IDLE) commands
            if proposed_command.action_type != ActionType.IDLE:
                self._ticks_without_command = 0
            return (proposed_command, None)

        # Select highest-priority override
        overrides.sort(key=lambda o: o.priority, reverse=True)
        highest = overrides[0]

        # Build override command
        override_command = self._build_override_command(highest)

        # Combine all override rationales
        combined_rationale = " | ".join(o.rationale for o in overrides)

        return (override_command, combined_rationale)

    # ──────────────────────────────────────────────
    # INDIVIDUAL SAFETY CHECKS
    # ──────────────────────────────────────────────

    def _check_battery_critical(
        self, drone_state: DroneState, overrides: List[SafetyOverride]
    ) -> None:
        """Battery critically low → EMERGENCY_LAND."""
        if drone_state.battery <= config.BATTERY_CRITICAL:
            self._failure_count += 1
            overrides.append(SafetyOverride(
                action=ActionType.EMERGENCY_LAND,
                priority=PRIORITY_EMERGENCY,
                rationale=(
                    f"BATTERY_CRITICAL: {drone_state.battery:.1f}% ≤ "
                    f"{config.BATTERY_CRITICAL}%. Emergency landing."
                ),
            ))

    def _check_battery_rth(
        self, drone_state: DroneState, overrides: List[SafetyOverride]
    ) -> None:
        """Battery below RTH margin → RETURN_TO_HOME."""
        if (
            drone_state.battery <= config.BATTERY_RETURN_MARGIN
            and drone_state.battery > config.BATTERY_CRITICAL
        ):
            self._failure_count += 1
            overrides.append(SafetyOverride(
                action=ActionType.RETURN_TO_HOME,
                priority=PRIORITY_RTH,
                rationale=(
                    f"BATTERY_RTH: {drone_state.battery:.1f}% ≤ "
                    f"{config.BATTERY_RETURN_MARGIN}%. Returning home."
                ),
            ))

    def _check_geofence(
        self, drone_state: DroneState, overrides: List[SafetyOverride]
    ) -> None:
        """Geofence breach or buffer zone → RETURN_TO_HOME."""
        if drone_state.geofence_status == GeofenceStatus.OUTSIDE:
            self._failure_count += 1
            overrides.append(SafetyOverride(
                action=ActionType.RETURN_TO_HOME,
                priority=PRIORITY_RTH + 5,  # Higher than normal RTH
                rationale=(
                    "GEOFENCE_BREACH: Drone is OUTSIDE the geofence. "
                    "Immediate return to home."
                ),
            ))
        elif drone_state.geofence_status == GeofenceStatus.BUFFER_ZONE:
            overrides.append(SafetyOverride(
                action=ActionType.RETURN_TO_HOME,
                priority=PRIORITY_RTH,
                rationale=(
                    "GEOFENCE_BUFFER: Drone is in the geofence buffer zone. "
                    "Returning to safe area."
                ),
            ))

    def _check_altitude_low(
        self, drone_state: DroneState, overrides: List[SafetyOverride]
    ) -> None:
        """Altitude below minimum → HOVER (stop descent)."""
        if drone_state.altitude < config.SAFETY_ALTITUDE_MIN:
            self._failure_count += 1
            overrides.append(SafetyOverride(
                action=ActionType.HOVER,
                priority=PRIORITY_HOVER + 5,
                rationale=(
                    f"ALTITUDE_LOW: {drone_state.altitude:.1f}m < "
                    f"{config.SAFETY_ALTITUDE_MIN}m. Holding position."
                ),
            ))

    def _check_altitude_high(
        self, drone_state: DroneState, overrides: List[SafetyOverride]
    ) -> None:
        """Altitude above maximum → HOVER (stop ascent)."""
        if drone_state.altitude > config.MAX_ALTITUDE:
            self._failure_count += 1
            overrides.append(SafetyOverride(
                action=ActionType.HOVER,
                priority=PRIORITY_HOVER,
                rationale=(
                    f"ALTITUDE_HIGH: {drone_state.altitude:.1f}m > "
                    f"{config.MAX_ALTITUDE}m. Holding position."
                ),
            ))

    def _check_gps_health(
        self, environment: Environment, overrides: List[SafetyOverride]
    ) -> None:
        """GPS health degraded → HOVER."""
        if environment.gps_health < config.GPS_HEALTH_THRESHOLD:
            self._failure_count += 1
            overrides.append(SafetyOverride(
                action=ActionType.HOVER,
                priority=PRIORITY_HOVER,
                rationale=(
                    f"GPS_DEGRADED: GPS health {environment.gps_health:.2f} < "
                    f"{config.GPS_HEALTH_THRESHOLD}. Cannot navigate safely."
                ),
            ))

    def _check_wind(
        self, environment: Environment, overrides: List[SafetyOverride]
    ) -> None:
        """Wind exceeds safe limit → HOVER."""
        if environment.wind_speed > config.MAX_WIND_SPEED:
            self._failure_count += 1
            overrides.append(SafetyOverride(
                action=ActionType.HOVER,
                priority=PRIORITY_HOVER,
                rationale=(
                    f"WIND_UNSAFE: {environment.wind_speed:.1f}m/s > "
                    f"{config.MAX_WIND_SPEED}m/s. Holding position."
                ),
            ))

    def _check_audit_health(
        self, audit_healthy: bool, overrides: List[SafetyOverride]
    ) -> None:
        """Audit system failure → RETURN_TO_HOME."""
        if not audit_healthy:
            self._failure_count += 1
            overrides.append(SafetyOverride(
                action=ActionType.RETURN_TO_HOME,
                priority=PRIORITY_RTH,
                rationale=(
                    "AUDIT_FAILURE: Audit logging is not functional. "
                    "Cannot certify decisions. Returning home."
                ),
            ))

    def _check_watchdog(
        self,
        proposed_command: ControlCommand,
        overrides: List[SafetyOverride],
    ) -> None:
        """
        Watchdog: if no valid command in N ticks → HOVER.
        
        A valid command is anything other than IDLE.
        """
        if proposed_command.action_type == ActionType.IDLE:
            self._ticks_without_command += 1
        else:
            self._ticks_without_command = 0

        if self._ticks_without_command >= config.WATCHDOG_TIMEOUT_TICKS:
            overrides.append(SafetyOverride(
                action=ActionType.HOVER,
                priority=PRIORITY_HOVER,
                rationale=(
                    f"WATCHDOG: No valid command for "
                    f"{self._ticks_without_command} ticks. Holding position."
                ),
            ))

    # ── Override command builder ──

    @staticmethod
    def _build_override_command(override: SafetyOverride) -> ControlCommand:
        """Build the control command for a safety override."""
        if override.action == ActionType.EMERGENCY_LAND:
            return ControlCommand(
                action_type=ActionType.EMERGENCY_LAND,
                target_position=None,
                max_speed=3.0,
                rationale=f"SHIELD OVERRIDE: {override.rationale}",
            )
        elif override.action == ActionType.RETURN_TO_HOME:
            return ControlCommand(
                action_type=ActionType.RETURN_TO_HOME,
                target_position=Position3D(*config.HOME_POSITION),
                max_speed=config.MAX_SPEED,
                rationale=f"SHIELD OVERRIDE: {override.rationale}",
            )
        else:  # HOVER
            return ControlCommand(
                action_type=ActionType.HOVER,
                target_position=None,
                max_speed=0.0,
                rationale=f"SHIELD OVERRIDE: {override.rationale}",
            )
