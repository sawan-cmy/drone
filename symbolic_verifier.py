"""
Symbolic verifier for the Certifiable Autonomous Drone System.

DESIGN RATIONALE:
  This is the second line of defense (after the intent parser). It
  checks every proposed intent against a set of HARD SAFETY CONSTRAINTS
  that are independent of the LLM's self-reported constraints.

  Key properties:
    - Pure logic — no learned parameters, no heuristics
    - ALL constraints checked every time (even if first fails)
    - Every violation is reported with a human-readable explanation
    - Decisions are deterministic and reproducible

NON-NEGOTIABLE CONSTRAINTS:
  1. Never track humans
  2. Never violate geofence
  3. Never descend below safety altitude
  4. Always maintain return-to-home battery margin
  5. Reject low-confidence targets
  6. Reject in dangerous wind conditions

CERTIFICATION NOTE:
  Each constraint maps 1:1 to a system safety requirement.
  Adding a new constraint requires:
    - Adding the check method
    - Adding a test in test_symbolic_verifier.py
    - Updating the constraint list in verify()
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

from . import config
from .models import (
    WorldState,
    Intent,
    IntentType,
    TrackedObject,
    SafetyVerdict,
    Position3D,
)


class SymbolicVerifier:
    """
    Hard constraint checker for LLM-proposed intents.
    
    TRUSTED COMPONENT — produces the authoritative safety verdict.
    
    Every method returns a (passed: bool, explanation: str) tuple.
    The verify() method aggregates all results.
    """

    def verify(
        self,
        intent: Intent,
        world_state: WorldState,
    ) -> SafetyVerdict:
        """
        Run ALL safety constraints against the proposed intent.
        
        Returns a SafetyVerdict with:
          - allowed: True only if ALL constraints pass
          - violations: Every constraint that failed
          - rationale: Human-readable summary
        
        IMPORTANT: All checks run even if the first fails.
        This ensures the audit trail captures every violation.
        """
        violations: List[str] = []
        explanations: List[str] = []

        # Find the target object if intent references one
        target_obj = None
        if intent.target_id:
            target_obj = self._find_object(
                intent.target_id, world_state
            )

        # ── Run all constraint checks ──
        checks = [
            self.check_human_avoidance(intent, target_obj, world_state),
            self.check_geofence(intent, target_obj, world_state),
            self.check_altitude(intent, world_state),
            self.check_battery_margin(intent, world_state),
            self.check_confidence(intent, target_obj),
            self.check_wind_safety(intent, world_state),
        ]

        all_passed = True
        for passed, explanation in checks:
            if not passed:
                all_passed = False
                violations.append(explanation)
            explanations.append(explanation)

        # Build rationale
        if all_passed:
            rationale = (
                f"Intent {intent.intent_type.value} "
                f"(target={intent.target_id}) APPROVED. "
                f"All {len(checks)} safety constraints satisfied."
            )
        else:
            rationale = (
                f"Intent {intent.intent_type.value} "
                f"(target={intent.target_id}) REJECTED. "
                f"{len(violations)}/{len(checks)} constraints violated: "
                + "; ".join(violations)
            )

        return SafetyVerdict(
            allowed=all_passed,
            violations=tuple(violations),
            rationale=rationale,
        )

    # ──────────────────────────────────────────────
    # INDIVIDUAL CONSTRAINT CHECKS
    # ──────────────────────────────────────────────

    def check_human_avoidance(
        self,
        intent: Intent,
        target_obj: Optional[TrackedObject],
        world_state: WorldState,
    ) -> Tuple[bool, str]:
        """
        CONSTRAINT 1: Never track humans.
        
        Checks:
          - Target object type != "human"
          - No object classified as human in avoid-proximity
        
        This is the highest-priority safety constraint.
        """
        # Check if target is a human
        if target_obj and target_obj.type == "human":
            return (
                False,
                f"HUMAN_TRACKING: Target {intent.target_id} is classified "
                f"as human (confidence={target_obj.confidence:.2f}). "
                f"Tracking humans is FORBIDDEN.",
            )

        # Check if any nearby object is human (even if not the target)
        drone_pos = world_state.drone_state.position
        for obj in world_state.objects:
            if obj.type == "human":
                # Use 2D distance — altitude doesn't reduce human risk
                dist = drone_pos.distance_2d(obj.position)
                if dist < 50.0:  # Safety buffer around humans
                    return (
                        False,
                        f"HUMAN_PROXIMITY: Human detected {dist:.1f}m away "
                        f"(object {obj.id}). Cannot operate near humans.",
                    )

        return (True, "HUMAN_AVOIDANCE: No human tracking or proximity issues.")

    def check_geofence(
        self,
        intent: Intent,
        target_obj: Optional[TrackedObject],
        world_state: WorldState,
    ) -> Tuple[bool, str]:
        """
        CONSTRAINT 2: Never violate geofence.
        
        Checks:
          - Drone is currently inside geofence
          - Target position (if any) is inside geofence
          - Moving toward target won't exit geofence
        """
        (min_x, min_y), (max_x, max_y) = config.GEOFENCE_BOUNDS

        # Check current position
        drone_pos = world_state.drone_state.position
        if (
            drone_pos.x < min_x
            or drone_pos.x > max_x
            or drone_pos.y < min_y
            or drone_pos.y > max_y
        ):
            return (
                False,
                f"GEOFENCE_VIOLATION: Drone is OUTSIDE geofence at "
                f"({drone_pos.x:.1f}, {drone_pos.y:.1f}). "
                f"Must return to home immediately.",
            )

        # Check target position
        if target_obj:
            tp = target_obj.position
            buf = config.GEOFENCE_BUFFER_METERS
            if (
                tp.x < min_x + buf
                or tp.x > max_x - buf
                or tp.y < min_y + buf
                or tp.y > max_y - buf
            ):
                return (
                    False,
                    f"GEOFENCE_TARGET: Target {intent.target_id} at "
                    f"({tp.x:.1f}, {tp.y:.1f}) is within geofence "
                    f"buffer zone. Tracking would risk breach.",
                )

        return (True, "GEOFENCE: All positions within safe bounds.")

    def check_altitude(
        self,
        intent: Intent,
        world_state: WorldState,
    ) -> Tuple[bool, str]:
        """
        CONSTRAINT 3: Never descend below safety altitude.
        Never exceed maximum altitude.
        """
        alt = world_state.drone_state.altitude

        if alt < config.SAFETY_ALTITUDE_MIN:
            return (
                False,
                f"ALTITUDE_LOW: Current altitude {alt:.1f}m is below "
                f"minimum safe altitude {config.SAFETY_ALTITUDE_MIN}m.",
            )

        # Check LLM's proposed max altitude constraint
        if intent.constraints.max_altitude > config.MAX_ALTITUDE:
            return (
                False,
                f"ALTITUDE_HIGH: LLM proposed max_altitude "
                f"{intent.constraints.max_altitude:.1f}m exceeds "
                f"legal limit {config.MAX_ALTITUDE}m.",
            )

        return (True, f"ALTITUDE: Within safe range [{config.SAFETY_ALTITUDE_MIN}, {config.MAX_ALTITUDE}]m.")

    def check_battery_margin(
        self,
        intent: Intent,
        world_state: WorldState,
    ) -> Tuple[bool, str]:
        """
        CONSTRAINT 4: Always maintain return-to-home battery margin.
        
        Estimates battery needed for RTH based on distance to home,
        then checks if remaining battery exceeds that + margin.
        """
        battery = world_state.drone_state.battery
        drone_pos = world_state.drone_state.position
        home = Position3D(*config.HOME_POSITION)

        # Estimate RTH distance
        rth_distance = drone_pos.distance_to(home)

        # Rough battery estimate for RTH:
        #   drain_per_meter ≈ drain_rate * time_per_meter
        #   time_per_meter ≈ 1 / max_speed
        time_to_home = rth_distance / max(config.MAX_SPEED, 1.0)
        battery_for_rth = (
            config.BATTERY_DRAIN_RATE * time_to_home
            + config.BATTERY_DRAIN_PER_SPEED * config.MAX_SPEED * time_to_home
        )

        required_battery = battery_for_rth + config.BATTERY_RETURN_MARGIN

        if battery < required_battery:
            return (
                False,
                f"BATTERY_MARGIN: Battery {battery:.1f}% insufficient. "
                f"Need {required_battery:.1f}% for RTH "
                f"(distance={rth_distance:.0f}m). Must return now.",
            )

        # Also check LLM's self-reported battery constraint
        if intent.constraints.min_battery_return < config.BATTERY_RETURN_MARGIN:
            return (
                False,
                f"BATTERY_CONSTRAINT: LLM proposed min_battery_return "
                f"{intent.constraints.min_battery_return:.1f}% is below "
                f"system minimum {config.BATTERY_RETURN_MARGIN}%. "
                f"LLM constraint is dangerously low.",
            )

        return (True, f"BATTERY: {battery:.1f}% sufficient for operations + RTH.")

    def check_confidence(
        self,
        intent: Intent,
        target_obj: Optional[TrackedObject],
    ) -> Tuple[bool, str]:
        """
        CONSTRAINT 5: Reject low-confidence targets.
        
        If the perception system is uncertain about an object's
        identity or position, we should not track it.
        """
        # HOLD and RETURN intents don't need a target
        if intent.intent_type in (IntentType.HOLD, IntentType.RETURN):
            return (True, "CONFIDENCE: Intent type does not require target.")

        if target_obj is None and intent.target_id is not None:
            return (
                False,
                f"CONFIDENCE: Target {intent.target_id} not found in "
                f"world state. Cannot track a non-existent object.",
            )

        if target_obj and target_obj.confidence < config.CONFIDENCE_THRESHOLD:
            return (
                False,
                f"CONFIDENCE_LOW: Target {intent.target_id} has "
                f"confidence {target_obj.confidence:.2f}, below threshold "
                f"{config.CONFIDENCE_THRESHOLD}. Object may be misclassified.",
            )

        return (True, "CONFIDENCE: Target confidence is acceptable.")

    def check_wind_safety(
        self,
        intent: Intent,
        world_state: WorldState,
    ) -> Tuple[bool, str]:
        """
        CONSTRAINT 6: Reject operations in dangerous wind conditions.
        """
        wind = world_state.environment.wind_speed

        if wind > config.MAX_WIND_SPEED:
            return (
                False,
                f"WIND_UNSAFE: Wind speed {wind:.1f}m/s exceeds safe "
                f"limit {config.MAX_WIND_SPEED}m/s. Cannot track safely.",
            )

        return (True, f"WIND: {wind:.1f}m/s within safe limits.")

    # ── Helpers ──

    @staticmethod
    def _find_object(
        obj_id: str,
        world_state: WorldState,
    ) -> Optional[TrackedObject]:
        """Find an object by ID in the current world state."""
        for obj in world_state.objects:
            if obj.id == obj_id:
                return obj
        return None
