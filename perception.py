"""
Perception pipeline for the Certifiable Autonomous Drone System.

DESIGN RATIONALE:
  This module sits between the simulation (ground truth) and the
  world model. It deliberately degrades object positions and
  introduces uncertainty to model real sensor behavior:
    - Gaussian noise on positions
    - Random sensor dropouts
    - Confidence scoring based on range, visibility, and GPS health

SAFETY MITIGATION:
  The confidence score is the PRIMARY mechanism by which the system
  communicates uncertainty to downstream decision-making. The symbolic
  verifier will reject intents targeting low-confidence objects.

FAILURE MODES:
  - Sensor dropout → object disappears from perception output
  - GPS degradation → all confidences drop
  - Low visibility → confidence degrades with range
  - High noise → positions become unreliable
"""

from __future__ import annotations

import random
from typing import List, Optional, Tuple

from . import config
from .models import (
    Position3D,
    Velocity3D,
    TrackedObject,
    DroneState,
    Environment,
)


class SensorModel:
    """
    Simulates sensor noise and failure modes.
    
    IMPORTANT: This model never creates false objects — it only
    degrades or drops existing ones. False positives would require
    a different architecture.
    """

    def __init__(self, seed: Optional[int] = None):
        self._rng = random.Random(seed)

    def add_noise(
        self,
        position: Position3D,
        noise_std: float = config.SENSOR_POSITION_NOISE_STD,
    ) -> Position3D:
        """Add Gaussian noise to a position measurement."""
        return Position3D(
            x=position.x + self._rng.gauss(0, noise_std),
            y=position.y + self._rng.gauss(0, noise_std),
            z=max(0.0, position.z + self._rng.gauss(0, noise_std * 0.5)),
        )

    def add_velocity_noise(
        self,
        velocity: Velocity3D,
        noise_std: float = 0.5,
    ) -> Velocity3D:
        """Add Gaussian noise to velocity measurements."""
        return Velocity3D(
            vx=velocity.vx + self._rng.gauss(0, noise_std),
            vy=velocity.vy + self._rng.gauss(0, noise_std),
            vz=velocity.vz + self._rng.gauss(0, noise_std * 0.5),
        )

    def should_dropout(
        self,
        dropout_prob: float = config.SENSOR_DROPOUT_PROBABILITY,
    ) -> bool:
        """Determine if a sensor dropout occurs this tick."""
        return self._rng.random() < dropout_prob

    def compute_confidence(
        self,
        drone_position: Position3D,
        object_position: Position3D,
        visibility: float,
        gps_health: float,
    ) -> float:
        """
        Compute detection confidence for an object.
        
        Confidence degrades based on:
          - Range to object (further = less confident)
          - Visibility conditions
          - GPS health
        
        Returns a value in [0.0, 1.0].
        
        CERTIFICATION NOTE:
          This formula is deliberately transparent and auditable.
          Each factor independently contributes to confidence degradation.
        """
        # Range factor: linear falloff from 1.0 at 0m to 0.0 at max range
        distance = drone_position.distance_to(object_position)
        range_factor = max(
            0.0, 1.0 - (distance / config.MAX_DETECTION_RANGE)
        )

        # Visibility factor: direct mapping
        vis_factor = max(0.0, min(1.0, visibility))

        # GPS factor: direct mapping
        gps_factor = max(0.0, min(1.0, gps_health))

        # Combined confidence (multiplicative — any single failure degrades)
        confidence = range_factor * vis_factor * gps_factor

        # Add small random jitter (±5%)
        jitter = self._rng.gauss(0, 0.025)
        confidence = max(0.0, min(1.0, confidence + jitter))

        return round(confidence, 3)


class PerceptionPipeline:
    """
    Processes ground-truth objects into noisy detections.
    
    PIPELINE:
      Ground truth objects → noise → dropouts → confidence scoring
      → filtered tracked objects
    
    INVARIANT:
      Output objects are a SUBSET of input objects (possibly with
      degraded positions and confidence). No objects are ever invented.
    """

    def __init__(self, seed: Optional[int] = None):
        self._sensor = SensorModel(seed=seed)

    def process(
        self,
        ground_truth_objects: List[TrackedObject],
        drone_state: DroneState,
        environment: Environment,
    ) -> List[TrackedObject]:
        """
        Process ground-truth objects through the sensor model.
        
        Args:
            ground_truth_objects: Perfect object positions from simulation.
            drone_state: Current drone state (for range calculation).
            environment: Current conditions (visibility, GPS).
        
        Returns:
            List of TrackedObjects with noise and confidence applied.
            Some objects may be dropped (sensor dropout).
        """
        perceived = []

        for obj in ground_truth_objects:
            # Sensor dropout — object disappears entirely
            if self._sensor.should_dropout():
                continue

            # Check if object is within detection range
            distance = drone_state.position.distance_to(obj.position)
            if distance > config.MAX_DETECTION_RANGE:
                continue

            # Apply position noise
            noisy_position = self._sensor.add_noise(obj.position)

            # Apply velocity noise
            noisy_velocity = self._sensor.add_velocity_noise(obj.velocity)

            # Compute confidence
            confidence = self._sensor.compute_confidence(
                drone_position=drone_state.position,
                object_position=obj.position,  # Use TRUE position for range
                visibility=environment.visibility,
                gps_health=environment.gps_health,
            )

            perceived.append(TrackedObject(
                id=obj.id,
                type=obj.type,
                position=noisy_position,
                velocity=noisy_velocity,
                confidence=confidence,
            ))

        return perceived
