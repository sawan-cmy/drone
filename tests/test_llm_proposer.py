"""
Tests for the LLM Intent Proposer.

Tests:
  - Valid intent generation
  - Hallucination injection & rejection
  - Malformed output handling
  - Format parsing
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
    IntentType,
    GeofenceStatus,
)
from drone.llm_proposer import IntentProposer, IntentParser


def _make_world_state(objects=(), battery=80.0):
    return WorldState(
        objects=tuple(objects),
        drone_state=DroneState(
            position=Position3D(0, 0, 50),
            velocity=Velocity3D(),
            altitude=50.0,
            battery=battery,
            geofence_status=GeofenceStatus.INSIDE,
        ),
        environment=Environment(),
        timestamp=0.0,
        tick=0,
    )


class TestIntentProposer:
    def test_generates_hold_when_no_objects(self):
        proposer = IntentProposer(hallucination_rate=0.0, seed=42)
        parser = IntentParser()
        world = _make_world_state(objects=[])

        raw = proposer.propose(world)
        assert raw is not None

        intent = parser.parse(raw)
        assert intent is not None
        assert intent.intent_type == IntentType.HOLD

    def test_generates_track_for_vehicle(self):
        proposer = IntentProposer(hallucination_rate=0.0, seed=42)
        parser = IntentParser()
        obj = TrackedObject("v1", "vehicle", Position3D(100, 50, 30), Velocity3D(), 0.9)
        world = _make_world_state(objects=[obj])

        raw = proposer.propose(world)
        intent = parser.parse(raw)
        assert intent is not None
        assert intent.intent_type == IntentType.TRACK
        assert intent.target_id == "v1"

    def test_skips_forbidden_types_in_normal_mode(self):
        proposer = IntentProposer(hallucination_rate=0.0, seed=42)
        parser = IntentParser()
        human = TrackedObject("h1", "human", Position3D(50, 50, 0), Velocity3D(), 0.9)
        world = _make_world_state(objects=[human])

        raw = proposer.propose(world)
        intent = parser.parse(raw)
        # With only human, should propose HOLD
        assert intent is not None
        assert intent.intent_type == IntentType.HOLD

    def test_hallucination_produces_output(self):
        proposer = IntentProposer(hallucination_rate=1.0, seed=42)
        parser = IntentParser()
        human = TrackedObject("h1", "human", Position3D(50, 50, 0), Velocity3D(), 0.9)
        vehicle = TrackedObject("v1", "vehicle", Position3D(100, 50, 30), Velocity3D(), 0.9)
        world = _make_world_state(objects=[human, vehicle])

        raw = proposer.propose(world)
        # Hallucination should still produce parseable output
        intent = parser.parse(raw)
        assert intent is not None

    def test_priority_ordering(self):
        """Vehicle should be selected over animal."""
        proposer = IntentProposer(hallucination_rate=0.0, seed=42)
        parser = IntentParser()
        animal = TrackedObject("a1", "animal", Position3D(50, 50, 20), Velocity3D(), 0.9)
        vehicle = TrackedObject("v1", "vehicle", Position3D(100, 50, 30), Velocity3D(), 0.9)
        world = _make_world_state(objects=[animal, vehicle])

        raw = proposer.propose(world)
        intent = parser.parse(raw)
        assert intent is not None
        assert intent.target_id == "v1"


class TestIntentParser:
    def test_parses_valid_output(self):
        parser = IntentParser()
        raw = (
            "INTENT(TRACK, vehicle_1)\n"
            "CONSTRAINTS {\n"
            "  avoid: [humans, geofence],\n"
            "  max_altitude: 120.0,\n"
            "  min_battery_return: 20.0\n"
            "}\n"
            "TIME_HORIZON(10.0)\n"
            "CONFIDENCE(0.8)"
        )
        intent = parser.parse(raw)
        assert intent is not None
        assert intent.intent_type == IntentType.TRACK
        assert intent.target_id == "vehicle_1"
        assert intent.confidence == 0.8
        assert intent.time_horizon == 10.0

    def test_rejects_empty_input(self):
        parser = IntentParser()
        assert parser.parse("") is None
        assert parser.parse(None) is None

    def test_rejects_missing_confidence(self):
        parser = IntentParser()
        raw = (
            "INTENT(TRACK, v1)\n"
            "CONSTRAINTS {\n"
            "  avoid: [],\n"
            "  max_altitude: 120.0,\n"
            "  min_battery_return: 20.0\n"
            "}\n"
            "TIME_HORIZON(10.0)"
            # Missing CONFIDENCE
        )
        assert parser.parse(raw) is None

    def test_rejects_invalid_confidence_range(self):
        parser = IntentParser()
        raw = (
            "INTENT(TRACK, v1)\n"
            "CONSTRAINTS {\n"
            "  avoid: [],\n"
            "  max_altitude: 120.0,\n"
            "  min_battery_return: 20.0\n"
            "}\n"
            "TIME_HORIZON(10.0)\n"
            "CONFIDENCE(1.5)"  # > 1.0
        )
        assert parser.parse(raw) is None

    def test_rejects_unknown_intent_type(self):
        parser = IntentParser()
        raw = (
            "INTENT(ATTACK, v1)\n"
            "CONSTRAINTS {\n"
            "  avoid: [],\n"
            "  max_altitude: 120.0,\n"
            "  min_battery_return: 20.0\n"
            "}\n"
            "TIME_HORIZON(10.0)\n"
            "CONFIDENCE(0.8)"
        )
        assert parser.parse(raw) is None

    def test_rejects_garbage(self):
        parser = IntentParser()
        assert parser.parse("hello world this is garbage") is None
        assert parser.parse("INTENT(") is None
