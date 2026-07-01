"""
Tests for data models — immutability and serialization.
"""

import json
import pytest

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
    SafetyVerdict,
    ControlCommand,
    ActionType,
    AuditRecord,
    GeofenceStatus,
    serialize_record,
)


class TestPosition3D:
    def test_immutable(self):
        p = Position3D(1.0, 2.0, 3.0)
        with pytest.raises(AttributeError):
            p.x = 5.0

    def test_distance_to(self):
        a = Position3D(0, 0, 0)
        b = Position3D(3, 4, 0)
        assert abs(a.distance_to(b) - 5.0) < 1e-6

    def test_distance_2d(self):
        a = Position3D(0, 0, 100)
        b = Position3D(3, 4, 200)
        assert abs(a.distance_2d(b) - 5.0) < 1e-6


class TestVelocity3D:
    def test_speed(self):
        v = Velocity3D(3, 4, 0)
        assert abs(v.speed - 5.0) < 1e-6

    def test_horizontal_speed(self):
        v = Velocity3D(3, 4, 10)
        assert abs(v.horizontal_speed - 5.0) < 1e-6


class TestTrackedObject:
    def test_immutable(self):
        obj = TrackedObject("t1", "vehicle", Position3D(), Velocity3D(), 0.9)
        with pytest.raises(AttributeError):
            obj.confidence = 0.5


class TestDroneState:
    def test_immutable(self):
        ds = DroneState(
            position=Position3D(),
            velocity=Velocity3D(),
            altitude=50.0,
            battery=100.0,
            geofence_status=GeofenceStatus.INSIDE,
        )
        with pytest.raises(AttributeError):
            ds.battery = 0.0


class TestSerialization:
    def test_audit_record_serializes_to_json(self):
        record = AuditRecord(
            tick=1,
            timestamp=0.1,
            world_state=WorldState(
                objects=(),
                drone_state=DroneState(
                    Position3D(), Velocity3D(), 50.0, 100.0,
                    GeofenceStatus.INSIDE,
                ),
                environment=Environment(),
                timestamp=0.1,
                tick=1,
            ),
            proposed_intent=None,
            safety_verdict=None,
            shield_override=None,
            final_command=ControlCommand(
                action_type=ActionType.HOVER,
                rationale="test",
            ),
            rationale_chain=("test reason",),
        )
        serialized = serialize_record(record)
        parsed = json.loads(serialized)
        assert parsed["tick"] == 1
        assert isinstance(parsed["rationale_chain"], list)
