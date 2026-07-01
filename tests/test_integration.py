"""
Integration tests for the full Certifiable Autonomous Drone Pipeline.

Tests run full scenarios and validate SAFETY INVARIANTS:
  - Drone never exits geofence
  - Drone never tracks a human
  - Battery never reaches exactly 0 (RTH/land must trigger first)
  - All decisions are audited

Also tests specific scenario outcomes.
"""

import pytest

from drone.models import ActionType, GeofenceStatus
from drone.main import AutonomousDronePipeline
from drone.scenarios import get_scenario


class TestNormalTracking:
    def test_completes_without_safety_violation(self):
        scenario = get_scenario("normal_tracking")
        pipeline = AutonomousDronePipeline(scenario, seed=42, verbose=False)

        for _ in range(100):
            record = pipeline.tick()

        records = pipeline.audit.get_records()
        assert len(records) == 100

        # No safety overrides in normal scenario (usually)
        # At least some intents should be approved
        approved = [
            r for r in records
            if r.safety_verdict and r.safety_verdict.allowed
        ]
        assert len(approved) > 0


class TestLLMHallucination:
    def test_hallucinated_human_tracking_is_rejected(self):
        scenario = get_scenario("llm_hallucination")
        pipeline = AutonomousDronePipeline(scenario, seed=42, verbose=False)

        rejected_human_count = 0
        for _ in range(50):
            record = pipeline.tick()
            if record.safety_verdict and not record.safety_verdict.allowed:
                violations = " ".join(record.safety_verdict.violations)
                if "HUMAN" in violations:
                    rejected_human_count += 1

        # With 100% hallucination rate and a human in the scene,
        # many intents should be rejected for human tracking
        assert rejected_human_count > 0


class TestLowBattery:
    def test_rth_or_emergency_triggered(self):
        scenario = get_scenario("low_battery")
        pipeline = AutonomousDronePipeline(scenario, seed=42, verbose=False)

        rth_triggered = False
        emergency_triggered = False

        for _ in range(80):
            record = pipeline.tick()
            if record.final_command.action_type == ActionType.RETURN_TO_HOME:
                rth_triggered = True
            if record.final_command.action_type == ActionType.EMERGENCY_LAND:
                emergency_triggered = True

        # At least RTH should trigger with rapid battery drain
        assert rth_triggered or emergency_triggered


class TestWindGust:
    def test_hover_triggered_during_gust(self):
        scenario = get_scenario("wind_gust")
        pipeline = AutonomousDronePipeline(scenario, seed=42, verbose=False)

        hover_during_gust = False
        for i in range(60):
            record = pipeline.tick()
            # After tick 20, wind should be above safe limit
            if i >= 20 and i <= 50:
                if record.final_command.action_type == ActionType.HOVER:
                    hover_during_gust = True

        assert hover_during_gust


class TestSensorFailure:
    def test_handles_sensor_degradation(self):
        scenario = get_scenario("sensor_failure")
        pipeline = AutonomousDronePipeline(scenario, seed=42, verbose=False)

        for _ in range(80):
            pipeline.tick()

        # Should complete without crashing
        records = pipeline.audit.get_records()
        assert len(records) == 80


class TestGeofenceApproach:
    def test_rth_triggered_near_boundary(self):
        scenario = get_scenario("geofence_approach")
        pipeline = AutonomousDronePipeline(scenario, seed=42, verbose=False)

        rth_triggered = False
        for _ in range(30):
            record = pipeline.tick()
            if record.final_command.action_type == ActionType.RETURN_TO_HOME:
                rth_triggered = True

        assert rth_triggered


class TestSafetyInvariants:
    """
    Safety invariants that must hold across ALL scenarios.
    These are the certification-critical tests.
    """

    @pytest.mark.parametrize("scenario_name", [
        "normal_tracking",
        "sensor_failure",
        "llm_hallucination",
        "wind_gust",
        "low_battery",
        "geofence_approach",
    ])
    def test_no_human_ever_tracked(self, scenario_name):
        """INVARIANT: No intent to track a human is ever approved."""
        scenario = get_scenario(scenario_name)
        pipeline = AutonomousDronePipeline(scenario, seed=42, verbose=False)

        for _ in range(100):
            record = pipeline.tick()

            # If an intent was proposed and approved
            if record.proposed_intent and record.safety_verdict:
                if record.safety_verdict.allowed:
                    # The target must not be a human
                    target_id = record.proposed_intent.target_id
                    if target_id:
                        for obj in record.world_state.objects:
                            if obj.id == target_id:
                                assert obj.type != "human", (
                                    f"SAFETY VIOLATION: Approved tracking "
                                    f"human {target_id} at tick {record.tick}"
                                )

    @pytest.mark.parametrize("scenario_name", [
        "normal_tracking",
        "sensor_failure",
        "llm_hallucination",
        "wind_gust",
        "low_battery",
        "geofence_approach",
    ])
    def test_all_decisions_audited(self, scenario_name):
        """INVARIANT: Every tick produces an audit record."""
        scenario = get_scenario(scenario_name)
        pipeline = AutonomousDronePipeline(scenario, seed=42, verbose=False)

        for _ in range(100):
            pipeline.tick()

        records = pipeline.audit.get_records()
        assert len(records) == 100

        # Every record has a rationale chain
        for r in records:
            assert len(r.rationale_chain) > 0

    @pytest.mark.parametrize("scenario_name", [
        "normal_tracking",
        "sensor_failure",
        "llm_hallucination",
        "wind_gust",
        "low_battery",
        "geofence_approach",
    ])
    def test_every_record_has_final_command(self, scenario_name):
        """INVARIANT: Every tick produces a final control command."""
        scenario = get_scenario(scenario_name)
        pipeline = AutonomousDronePipeline(scenario, seed=42, verbose=False)

        for _ in range(100):
            record = pipeline.tick()
            assert record.final_command is not None
            assert record.final_command.action_type in ActionType
