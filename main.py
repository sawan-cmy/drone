"""
Main pipeline orchestration for the autonomous drone system.

The pipeline is intentionally backend-driven: simulation and MAVLink hardware
provide the same HAL surface, and the verifier, shield, controller, and audit
path are shared by both modes.
"""

from __future__ import annotations

import argparse
import sys
from typing import Optional

from . import config
from .models import (
    ActionType,
    AuditRecord,
    ControlCommand,
    Intent,
    IntentType,
)
from .world_model import WorldModelAggregator
from .llm_proposer import IntentProposer, IntentParser
from .symbolic_verifier import SymbolicVerifier
from .safety_shield import RuntimeSafetyShield
from .control import DroneController
from .audit import AuditLogger
from .hal import DroneBackend, OperatingMode, SimulationBackend
from .scenarios import get_scenario, list_scenarios, ScenarioDefinition


class AutonomousDronePipeline:
    """Full autonomous decision pipeline for simulation or MAVLink hardware."""

    def __init__(
        self,
        scenario: ScenarioDefinition,
        seed: int = 42,
        verbose: bool = True,
        backend: Optional[DroneBackend] = None,
        initialize_backend: bool = True,
    ):
        self._scenario = scenario
        self._verbose = verbose
        self._seed = seed
        self._tick_count = 0
        self._elapsed_time = 0.0

        self._backend = backend or SimulationBackend(seed=seed)
        if initialize_backend and not self._backend.initialize():
            raise RuntimeError(
                f"Failed to initialize {self._backend.mode.value} backend"
            )

        self._world_model = WorldModelAggregator()
        self._proposer = IntentProposer(
            hallucination_rate=scenario.hallucination_rate,
            seed=seed + 2,
        )
        self._parser = IntentParser()
        self._verifier = SymbolicVerifier()
        self._shield = RuntimeSafetyShield()
        self._controller = DroneController()
        self._audit = AuditLogger()

        if self._backend.mode == OperatingMode.SIMULATION:
            self._setup_scenario(scenario)

    def _setup_scenario(self, scenario: ScenarioDefinition) -> None:
        """Configure the simulation from a scenario definition."""
        sim = getattr(self._backend, "engine", None)
        if sim is None:
            return

        sim.set_drone_position(scenario.drone_position)
        sim.set_battery(scenario.battery_start)
        sim.set_wind(scenario.wind_speed, scenario.wind_direction)
        sim.set_visibility(scenario.visibility)
        sim.set_gps_health(scenario.gps_health)

        for obj in scenario.objects:
            sim.add_object(
                obj_id=obj.obj_id,
                obj_type=obj.obj_type,
                position=obj.position,
                velocity=obj.velocity,
            )

    def tick(self) -> AuditRecord:
        """Execute one complete decision cycle."""
        rationale_chain = []

        self._backend.step(config.DT)
        self._tick_count += 1
        self._elapsed_time += config.DT

        sim = getattr(self._backend, "engine", None)
        current_tick = sim.tick if sim is not None else self._tick_count
        current_time = sim.time if sim is not None else self._elapsed_time

        if self._scenario.fault_injector and sim is not None:
            self._scenario.fault_injector(sim, current_tick)

        drone_state = self._backend.sensors.get_drone_state()
        environment = self._backend.sensors.get_environment()
        perceived_objects = self._backend.sensors.get_detected_objects()
        rationale_chain.append(
            f"Perceived {len(perceived_objects)} objects via "
            f"{self._backend.mode.value} backend"
        )

        world_state = self._world_model.update(
            perceived_objects,
            drone_state,
            environment,
            current_time,
            current_tick,
        )

        raw_intent = self._proposer.propose(world_state)
        proposed_intent: Optional[Intent] = None
        safety_verdict = None
        shield_override = None

        if raw_intent:
            proposed_intent = self._parser.parse(raw_intent)
            if proposed_intent is None:
                rationale_chain.append("LLM output REJECTED: malformed format")
            else:
                rationale_chain.append(
                    f"LLM proposed: {proposed_intent.intent_type.value} "
                    f"target={proposed_intent.target_id}"
                )
                safety_verdict = self._verifier.verify(
                    proposed_intent, world_state
                )
                if safety_verdict.allowed:
                    rationale_chain.append(
                        "Verifier: APPROVED - all constraints satisfied"
                    )
                else:
                    rationale_chain.append(
                        f"Verifier: REJECTED - "
                        f"{len(safety_verdict.violations)} violations"
                    )
                    for violation in safety_verdict.violations:
                        rationale_chain.append(f"  x {violation}")
        else:
            rationale_chain.append("LLM: no proposal generated")

        command = self._build_command(
            proposed_intent, safety_verdict, world_state
        )
        rationale_chain.append(f"Command: {command.action_type.name}")

        final_command, override_reason = self._shield.check(
            drone_state,
            environment,
            command,
            audit_healthy=self._audit.is_healthy,
        )
        if override_reason:
            shield_override = override_reason
            rationale_chain.append(f"Shield OVERRIDE: {override_reason}")
        else:
            rationale_chain.append("Shield: no override")

        final_command = self._controller.execute(
            final_command, drone_state, world_state
        )

        record = AuditRecord(
            tick=current_tick,
            timestamp=current_time,
            world_state=world_state,
            proposed_intent=proposed_intent,
            safety_verdict=safety_verdict,
            shield_override=shield_override,
            final_command=final_command,
            rationale_chain=tuple(rationale_chain),
        )

        if self._audit.log(record):
            ack = self._backend.actuator.send_command(final_command)
            if not ack:
                self._audit.mark_unhealthy("Actuator did not acknowledge command")
        else:
            print(
                "[PIPELINE] Audit failed; autonomous command was not sent.",
                file=sys.stderr,
            )

        if self._verbose:
            print(AuditLogger.explain(record))
            print()

        return record

    def _build_command(
        self,
        intent: Optional[Intent],
        verdict,
        world_state,
    ) -> ControlCommand:
        """Build a control command from a verified intent."""
        if intent is None or verdict is None or not verdict.allowed:
            return ControlCommand(
                action_type=ActionType.HOVER,
                target_position=world_state.drone_state.position,
                max_speed=0.0,
                rationale="No valid intent - holding position.",
            )

        if intent.intent_type in (IntentType.HOLD, IntentType.RETURN):
            return ControlCommand(
                action_type=ActionType.HOVER,
                target_position=world_state.drone_state.position,
                max_speed=0.0,
                rationale=f"Intent {intent.intent_type.value} -> HOVER.",
            )

        if intent.intent_type == IntentType.TRACK and intent.target_id:
            target_obj = self._world_model.get_object_by_id(intent.target_id)
            if target_obj:
                return ControlCommand(
                    action_type=ActionType.TRACK,
                    target_position=target_obj.position,
                    max_speed=config.MAX_SPEED,
                    rationale=(
                        f"Tracking target_id={intent.target_id} "
                        f"type={target_obj.type} "
                        f"conf={target_obj.confidence:.2f}"
                    ),
                )

        return ControlCommand(
            action_type=ActionType.HOVER,
            target_position=world_state.drone_state.position,
            max_speed=0.0,
            rationale="Default - holding position.",
        )

    def run(self, ticks: int) -> None:
        """Run the pipeline for a fixed number of ticks."""
        print(f"SCENARIO: {self._scenario.name}")
        print(f"  {self._scenario.description}")
        print(f"  Backend: {self._backend.mode.value}")
        print(f"  Running for {ticks} ticks...\n")

        for _ in range(ticks):
            self.tick()

        self._print_summary(ticks)

    def _print_summary(self, ticks: int) -> None:
        """Print a summary after a scenario run."""
        records = self._audit.get_records()
        if not records:
            print("[No records]")
            return

        rejected_count = sum(
            1 for r in records
            if r.safety_verdict and not r.safety_verdict.allowed
        )
        override_count = sum(1 for r in records if r.shield_override)
        final_battery = records[-1].world_state.drone_state.battery

        print("\nSCENARIO SUMMARY")
        print(f"  Scenario:          {self._scenario.name}")
        print(f"  Backend:           {self._backend.mode.value}")
        print(f"  Total ticks:       {ticks}")
        print(f"  Intents rejected:  {rejected_count}")
        print(f"  Shield overrides:  {override_count}")
        print(f"  Final battery:     {final_battery:.1f}%")
        print(f"  Audit log:         {self._audit.log_path}")

    @property
    def audit(self) -> AuditLogger:
        """Access the audit logger for testing/review."""
        return self._audit

    @property
    def backend(self) -> DroneBackend:
        """Access the active backend for hardware runners and tests."""
        return self._backend


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Autonomous Drone System",
    )
    parser.add_argument("--scenario", type=str, default="normal_tracking")
    parser.add_argument("--ticks", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--list-scenarios", action="store_true")

    args = parser.parse_args()

    if args.list_scenarios:
        print("Available scenarios:")
        for name in list_scenarios():
            scenario = get_scenario(name)
            print(f"  {name}: {scenario.description}")
        return

    try:
        scenario = get_scenario(args.scenario)
    except KeyError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    pipeline = AutonomousDronePipeline(
        scenario=scenario,
        seed=args.seed,
        verbose=not args.quiet,
    )
    pipeline.run(args.ticks)


if __name__ == "__main__":
    main()
