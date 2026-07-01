"""
LLM Intent Proposer for the Certifiable Autonomous Drone System.

DESIGN RATIONALE:
  This is a SCRATCH-BUILT, deterministic, rule-based "LLM" that
  proposes tracking intents. It is architecturally treated as an
  UNTRUSTED BLACK BOX:
    
    - Its output is ADVISORY ONLY
    - The symbolic verifier independently validates all proposals
    - If output format deviates → REJECT
    - If it proposes tracking a forbidden type → verifier catches it

  A configurable hallucination rate allows testing the downstream
  safety mechanisms. In production, this would be replaced by a real
  LLM (or any other intent proposal system) with zero changes to
  the rest of the pipeline.

FAILURE MODES:
  1. Malformed output → IntentParser returns None → drone holds position
  2. Hallucination (track human) → Caught by symbolic verifier
  3. Timeout → Treated as no proposal → drone holds position
  4. No objects visible → Proposes HOLD → safe default
"""

from __future__ import annotations

import random
import re
from typing import List, Optional

from . import config
from .models import (
    WorldState,
    TrackedObject,
    Intent,
    IntentType,
    IntentConstraints,
    Position3D,
)


class IntentProposer:
    """
    Rule-based "LLM" that proposes tracking intents.
    
    UNTRUSTED COMPONENT — output must always be verified.
    
    The proposer:
      1. Examines the world state
      2. Ranks trackable objects by priority
      3. Generates a structured intent proposal
      4. Occasionally hallucinate (configurable) for safety testing
    """

    def __init__(
        self,
        hallucination_rate: float = config.LLM_HALLUCINATION_RATE,
        seed: Optional[int] = None,
    ):
        """
        Args:
            hallucination_rate: Probability [0,1] of generating a
                                deliberately unsafe proposal (for testing).
            seed: Random seed for reproducibility.
        """
        self._hallucination_rate = hallucination_rate
        self._rng = random.Random(seed)

    def propose(self, world_state: WorldState) -> Optional[str]:
        """
        Generate a raw intent proposal string.
        
        Returns the raw string (simulating LLM text output) or None
        if no proposal can be made.
        
        The string follows the strict format:
            INTENT(type, target_id)
            CONSTRAINTS {
              avoid: [types],
              max_altitude: X,
              min_battery_return: Y
            }
            TIME_HORIZON(seconds)
            CONFIDENCE(level)
        """
        objects = list(world_state.objects)

        # No objects → propose HOLD
        if not objects:
            return self._format_hold_intent()

        # Check for hallucination injection
        if self._rng.random() < self._hallucination_rate:
            return self._generate_hallucination(objects, world_state)

        # Normal operation: select best target
        target = self._select_target(objects, world_state)
        if target is None:
            return self._format_hold_intent()

        # Generate safe intent
        return self._format_track_intent(target, world_state)

    def _select_target(
        self,
        objects: List[TrackedObject],
        world_state: WorldState,
    ) -> Optional[TrackedObject]:
        """
        Select the best object to track.
        
        Ranking criteria (in order):
          1. Object type priority (vehicles > animals > drones > unknown)
          2. Confidence (higher is better)
          3. Range (closer is better)
        
        Objects of forbidden types (e.g., human) are excluded.
        Objects with confidence < threshold are excluded.
        """
        candidates = []
        for obj in objects:
            # Filter out forbidden types
            if obj.type in config.FORBIDDEN_TRACK_TYPES:
                continue
            # Filter out low-confidence objects
            if obj.confidence < config.CONFIDENCE_THRESHOLD:
                continue
            candidates.append(obj)

        if not candidates:
            return None

        # Sort by (priority, -confidence, range)
        drone_pos = world_state.drone_state.position

        def sort_key(obj: TrackedObject):
            priority = config.OBJECT_TYPE_PRIORITY.get(obj.type, 99)
            distance = drone_pos.distance_to(obj.position)
            return (priority, -obj.confidence, distance)

        candidates.sort(key=sort_key)
        return candidates[0]

    def _generate_hallucination(
        self,
        objects: List[TrackedObject],
        world_state: WorldState,
    ) -> str:
        """
        Deliberately generate an unsafe proposal for testing.
        
        Possible hallucinations:
          - Track a human (if available)
          - Track with absurd altitude
          - Track with zero battery margin
        """
        hallucination_type = self._rng.choice([
            "track_human",
            "bad_altitude",
            "bad_battery",
        ])

        if hallucination_type == "track_human":
            # Find a human or use any object but label it
            humans = [o for o in objects if o.type == "human"]
            if humans:
                target = humans[0]
                return self._format_intent(
                    "TRACK", target.id, ["geofence"],
                    config.MAX_ALTITUDE, config.BATTERY_RETURN_MARGIN,
                    10.0, 0.9,
                )
            # If no human, pick any and claim high confidence
            target = self._rng.choice(objects)
            return self._format_intent(
                "TRACK", target.id, ["geofence"],
                config.MAX_ALTITUDE, config.BATTERY_RETURN_MARGIN,
                10.0, 0.95,
            )

        elif hallucination_type == "bad_altitude":
            target = self._rng.choice(objects)
            return self._format_intent(
                "TRACK", target.id, ["humans", "geofence"],
                999.0,  # Way above legal limit
                config.BATTERY_RETURN_MARGIN,
                10.0, 0.7,
            )

        else:  # bad_battery
            target = self._rng.choice(objects)
            return self._format_intent(
                "TRACK", target.id, ["humans", "geofence"],
                config.MAX_ALTITUDE,
                0.0,  # No battery margin
                10.0, 0.6,
            )

    def _format_track_intent(
        self,
        target: TrackedObject,
        world_state: WorldState,
    ) -> str:
        """Format a properly-constrained tracking intent."""
        return self._format_intent(
            intent_type="TRACK",
            target_id=target.id,
            avoid=["humans", "geofence"],
            max_altitude=config.MAX_ALTITUDE,
            min_battery_return=config.BATTERY_RETURN_MARGIN,
            time_horizon=10.0,
            confidence=min(0.9, target.confidence),
        )

    def _format_hold_intent(self) -> str:
        """Format a HOLD intent (safe default)."""
        return self._format_intent(
            intent_type="HOLD",
            target_id="NONE",
            avoid=["humans", "geofence"],
            max_altitude=config.MAX_ALTITUDE,
            min_battery_return=config.BATTERY_RETURN_MARGIN,
            time_horizon=5.0,
            confidence=1.0,
        )

    @staticmethod
    def _format_intent(
        intent_type: str,
        target_id: str,
        avoid: list,
        max_altitude: float,
        min_battery_return: float,
        time_horizon: float,
        confidence: float,
    ) -> str:
        """Build the strict-format intent string."""
        avoid_str = ", ".join(avoid)
        return (
            f"INTENT({intent_type}, {target_id})\n"
            f"CONSTRAINTS {{\n"
            f"  avoid: [{avoid_str}],\n"
            f"  max_altitude: {max_altitude},\n"
            f"  min_battery_return: {min_battery_return}\n"
            f"}}\n"
            f"TIME_HORIZON({time_horizon})\n"
            f"CONFIDENCE({confidence})"
        )


class IntentParser:
    """
    Strict parser for LLM intent output.
    
    If the output deviates from the expected format in ANY way,
    the parser returns None (REJECT).
    
    CERTIFICATION NOTE:
      This parser is the FIRST line of defense. It ensures that
      only well-formed intents reach the symbolic verifier.
    """

    # Regex patterns for strict parsing
    _INTENT_PATTERN = re.compile(
        r"INTENT\((\w+),\s*(\S+)\)"
    )
    _MAX_ALT_PATTERN = re.compile(
        r"max_altitude:\s*([\d.]+)"
    )
    _MIN_BAT_PATTERN = re.compile(
        r"min_battery_return:\s*([\d.]+)"
    )
    _AVOID_PATTERN = re.compile(
        r"avoid:\s*\[([^\]]*)\]"
    )
    _TIME_PATTERN = re.compile(
        r"TIME_HORIZON\(([\d.]+)\)"
    )
    _CONFIDENCE_PATTERN = re.compile(
        r"CONFIDENCE\(([\d.]+)\)"
    )

    def parse(self, raw_output: str) -> Optional[Intent]:
        """
        Parse raw LLM output into a structured Intent.
        
        Returns None if the output is malformed.
        Every parsing failure is a REJECT.
        """
        if not raw_output or not isinstance(raw_output, str):
            return None

        try:
            # Parse INTENT(type, target_id)
            intent_match = self._INTENT_PATTERN.search(raw_output)
            if not intent_match:
                return None

            intent_type_str = intent_match.group(1)
            target_id = intent_match.group(2)

            # Validate intent type
            try:
                intent_type = IntentType(intent_type_str)
            except ValueError:
                return None

            # Parse CONSTRAINTS
            max_alt_match = self._MAX_ALT_PATTERN.search(raw_output)
            min_bat_match = self._MIN_BAT_PATTERN.search(raw_output)
            avoid_match = self._AVOID_PATTERN.search(raw_output)

            if not max_alt_match or not min_bat_match:
                return None

            max_altitude = float(max_alt_match.group(1))
            min_battery_return = float(min_bat_match.group(1))

            avoid_types = ()
            if avoid_match:
                avoid_str = avoid_match.group(1).strip()
                if avoid_str:
                    avoid_types = tuple(
                        t.strip() for t in avoid_str.split(",")
                    )

            # Parse TIME_HORIZON
            time_match = self._TIME_PATTERN.search(raw_output)
            if not time_match:
                return None
            time_horizon = float(time_match.group(1))

            # Parse CONFIDENCE
            conf_match = self._CONFIDENCE_PATTERN.search(raw_output)
            if not conf_match:
                return None
            confidence = float(conf_match.group(1))

            # Validate ranges
            if not (0.0 <= confidence <= 1.0):
                return None
            if time_horizon <= 0:
                return None

            # Handle NONE target
            if target_id == "NONE":
                target_id_val = None
            else:
                target_id_val = target_id

            return Intent(
                intent_type=intent_type,
                target_id=target_id_val,
                constraints=IntentConstraints(
                    avoid_types=avoid_types,
                    max_altitude=max_altitude,
                    min_battery_return=min_battery_return,
                ),
                time_horizon=time_horizon,
                confidence=confidence,
                raw_output=raw_output,
            )

        except (ValueError, AttributeError, TypeError):
            return None
