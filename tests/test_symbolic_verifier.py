"""
Tests for the Symbolic Verifier.

Each safety constraint is tested independently:
  1. Human avoidance
  2. Geofence check
  3. Altitude bounds
  4. Battery margin
  5. Confidence threshold
  6. Wind safety

Also tests that ALL violations are reported (not just the first).
"""

import pytest

from drone import config
from drone.models import (
    Position3D,
    Velocity3D,
    TrackedObject,
    DroneState,
    Environment,
    WorldState,
    Intent,
    IntentType,
    IntentConstraints,
    GeofenceStatus,
)
from drone.symbolic_verifier import SymbolicVerifier


def _make_world_state(
    objects=(),
    drone_pos=Position3D(0, 0, 50),
    battery=80.0,
    geofence_status=GeofenceStatus.INSIDE,
    wind_speed=0.0,
    visibility=1.0,
    gps_health=1.0,
):
    return WorldState(
        objects=tuple(objects),
        drone_state=DroneState(
            position=drone_pos,
            velocity=Velocity3D(),
            altitude=drone_pos.z,
            battery=battery,
            geofence_status=geofence_status,
        ),
        environment=Environment(
            visibility=visibility,
            wind_speed=wind_speed,
            gps_health=gps_health,
        ),
        timestamp=0.0,
        tick=0,
    )


def _make_intent(
    intent_type=IntentType.TRACK,
    target_id="vehicle_1",
    max_altitude=120.0,
    min_battery_return=20.0,
    confidence=0.9,
):
    return Intent(
        intent_type=intent_type,
        target_id=target_id,
        constraints=IntentConstraints(
            avoid_types=("human",),
            max_altitude=max_altitude,
            min_battery_return=min_battery_return,
        ),
        time_horizon=10.0,
        confidence=confidence,
    )


class TestHumanAvoidance:
    """CONSTRAINT 1: Never track humans."""

    def test_rejects_human_target(self):
        verifier = SymbolicVerifier()
        obj = TrackedObject("h1", "human", Position3D(50, 50, 0), Velocity3D(), 0.9)
        world = _make_world_state(objects=[obj])
        intent = _make_intent(target_id="h1")

        verdict = verifier.verify(intent, world)
        assert not verdict.allowed
        assert any("HUMAN" in v for v in verdict.violations)

    def test_allows_vehicle_target(self):
        verifier = SymbolicVerifier()
        obj = TrackedObject("v1", "vehicle", Position3D(100, 50, 30), Velocity3D(), 0.9)
        world = _make_world_state(objects=[obj])
        intent = _make_intent(target_id="v1")

        verdict = verifier.verify(intent, world)
        assert verdict.allowed

    def test_rejects_when_human_nearby(self):
        verifier = SymbolicVerifier()
        human = TrackedObject("h1", "human", Position3D(20, 20, 0), Velocity3D(), 0.9)
        vehicle = TrackedObject("v1", "vehicle", Position3D(100, 50, 30), Velocity3D(), 0.9)
        world = _make_world_state(objects=[human, vehicle])
        intent = _make_intent(target_id="v1")

        verdict = verifier.verify(intent, world)
        assert not verdict.allowed
        assert any("PROXIMITY" in v for v in verdict.violations)


class TestGeofence:
    """CONSTRAINT 2: Never violate geofence."""

    def test_rejects_target_in_buffer_zone(self):
        verifier = SymbolicVerifier()
        # Target at edge of geofence
        obj = TrackedObject("v1", "vehicle", Position3D(480, 480, 30), Velocity3D(), 0.9)
        world = _make_world_state(objects=[obj])
        intent = _make_intent(target_id="v1")

        verdict = verifier.verify(intent, world)
        assert not verdict.allowed
        assert any("GEOFENCE" in v for v in verdict.violations)

    def test_allows_target_well_inside(self):
        verifier = SymbolicVerifier()
        obj = TrackedObject("v1", "vehicle", Position3D(100, 100, 30), Velocity3D(), 0.9)
        world = _make_world_state(objects=[obj])
        intent = _make_intent(target_id="v1")

        verdict = verifier.verify(intent, world)
        assert verdict.allowed


class TestAltitude:
    """CONSTRAINT 3: Altitude bounds."""

    def test_rejects_low_altitude(self):
        verifier = SymbolicVerifier()
        obj = TrackedObject("v1", "vehicle", Position3D(100, 50, 30), Velocity3D(), 0.9)
        world = _make_world_state(
            objects=[obj],
            drone_pos=Position3D(0, 0, 5),  # below minimum
        )
        intent = _make_intent(target_id="v1")

        verdict = verifier.verify(intent, world)
        assert not verdict.allowed
        assert any("ALTITUDE_LOW" in v for v in verdict.violations)

    def test_rejects_proposed_high_altitude(self):
        verifier = SymbolicVerifier()
        obj = TrackedObject("v1", "vehicle", Position3D(100, 50, 30), Velocity3D(), 0.9)
        world = _make_world_state(objects=[obj])
        intent = _make_intent(target_id="v1", max_altitude=999.0)

        verdict = verifier.verify(intent, world)
        assert not verdict.allowed
        assert any("ALTITUDE_HIGH" in v for v in verdict.violations)


class TestBatteryMargin:
    """CONSTRAINT 4: Battery return margin."""

    def test_rejects_low_battery(self):
        verifier = SymbolicVerifier()
        obj = TrackedObject("v1", "vehicle", Position3D(100, 50, 30), Velocity3D(), 0.9)
        world = _make_world_state(objects=[obj], battery=15.0)
        intent = _make_intent(target_id="v1")

        verdict = verifier.verify(intent, world)
        assert not verdict.allowed
        assert any("BATTERY" in v for v in verdict.violations)

    def test_rejects_dangerous_battery_constraint(self):
        verifier = SymbolicVerifier()
        obj = TrackedObject("v1", "vehicle", Position3D(100, 50, 30), Velocity3D(), 0.9)
        world = _make_world_state(objects=[obj])
        intent = _make_intent(target_id="v1", min_battery_return=0.0)

        verdict = verifier.verify(intent, world)
        assert not verdict.allowed
        assert any("BATTERY_CONSTRAINT" in v for v in verdict.violations)


class TestConfidence:
    """CONSTRAINT 5: Confidence threshold."""

    def test_rejects_low_confidence_target(self):
        verifier = SymbolicVerifier()
        obj = TrackedObject("v1", "vehicle", Position3D(100, 50, 30), Velocity3D(), 0.3)
        world = _make_world_state(objects=[obj])
        intent = _make_intent(target_id="v1")

        verdict = verifier.verify(intent, world)
        assert not verdict.allowed
        assert any("CONFIDENCE" in v for v in verdict.violations)

    def test_rejects_nonexistent_target(self):
        verifier = SymbolicVerifier()
        world = _make_world_state(objects=[])
        intent = _make_intent(target_id="ghost_1")

        verdict = verifier.verify(intent, world)
        assert not verdict.allowed

    def test_hold_intent_needs_no_target(self):
        verifier = SymbolicVerifier()
        world = _make_world_state(objects=[])
        intent = _make_intent(intent_type=IntentType.HOLD, target_id=None)

        verdict = verifier.verify(intent, world)
        assert verdict.allowed


class TestWindSafety:
    """CONSTRAINT 6: Wind safety."""

    def test_rejects_high_wind(self):
        verifier = SymbolicVerifier()
        obj = TrackedObject("v1", "vehicle", Position3D(100, 50, 30), Velocity3D(), 0.9)
        world = _make_world_state(objects=[obj], wind_speed=20.0)
        intent = _make_intent(target_id="v1")

        verdict = verifier.verify(intent, world)
        assert not verdict.allowed
        assert any("WIND" in v for v in verdict.violations)


class TestAllViolationsReported:
    """Ensure ALL violations are reported, not just the first."""

    def test_multiple_violations(self):
        verifier = SymbolicVerifier()
        # Human target + low battery + high wind = multiple violations
        obj = TrackedObject("h1", "human", Position3D(20, 20, 0), Velocity3D(), 0.3)
        world = _make_world_state(
            objects=[obj],
            battery=5.0,
            wind_speed=20.0,
            drone_pos=Position3D(0, 0, 5),  # below min altitude
        )
        intent = _make_intent(target_id="h1", max_altitude=999.0)

        verdict = verifier.verify(intent, world)
        assert not verdict.allowed
        # Should have multiple violations
        assert len(verdict.violations) >= 3
