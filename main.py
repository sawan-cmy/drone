"""
Main pipeline orchestration for the Certifiable Autonomous Drone System.

This is the entry point that connects all modules into the complete
decision pipeline:

  Simulation → Perception → World Model → LLM Proposer
  → Symbolic Verifier → Runtime Safety Shield → Control → Simulation

Every tick produces an AuditRecord that is both logged to disk
and printed to console.

USAGE:
  python -m drone.main --scenario normal_tracking --ticks 200
  python -m drone.main --scenario llm_hallucination --ticks 100
  python -m drone.main --list-scenarios
"""

from __future__ import annotations

import argparse
import sys
from typing import Optional

from . import config
from .models import (
    ActionType,
    ControlCommand,
    AuditRecord,
    Intent,
    IntentType,
    Position3D,
)
from .simulation import SimulationEngine
from .perception import PerceptionPipeline
from .world_model import WorldModelAggregator
from .llm_proposer import IntentProposer, IntentParser
from .symbolic_verifier import SymbolicVerifier
from .safety_shield import RuntimeSafetyShield
from .control import DroneController
from .audit import AuditLogger
from .scenarios import (
    get_scenario,
    list_scenarios,
    ScenarioDefinition,
)


class AutonomousDronePipeline:
    """
    Full autonomous drone decision pipeline.
    
    Orchestrates one decision cycle per call to tick().
    """

    def __init__(
        self,
        scenario: ScenarioDefinition,
        seed: int = 42,
        verbose: bool = True,
    ):
        self._scenario = scenario
        self._verbose = verbose
        self._seed = seed

        # Initialize all components
        self._sim = SimulationEngine(seed=seed)
        self._perception = PerceptionPipeline(seed=seed + 1)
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

        # Setup scenario
        self._setup_scenario(scenario)

    def _setup_scenario(self, scenario: ScenarioDefinition) -> None:
        """Configure the simulation from a scenario definition."""
        # Set drone position
        self._sim.set_drone_position(scenario.drone_position)
        self._sim.set_battery(scenario.battery_start)

        # Set environment
        self._sim.set_wind(scenario.wind_speed, scenario.wind_direction)
        self._sim.set_visibility(scenario.visibility)
        self._sim.set_gps_health(scenario.gps_health)

        # Add objects
        for obj in scenario.objects:
            self._sim.add_object(
                obj_id=obj.obj_id,
                obj_type=obj.obj_type,
                position=obj.position,
                velocity=obj.velocity,
            )

    def tick(self) -> AuditRecord:
        """
        Execute one complete decision cycle.
        
        Pipeline:
          1. Simulation step (physics)
          2. Inject faults (if scenario has fault_injector)
          3. Perception (noisy observations)
          4. World model update
          5. LLM intent proposal (advisory)
          6. Parse intent (reject if malformed)
          7. Symbolic verification (hard constraints)
          8. Build control command
          9. Safety shield check (possible override)
          10. Execute command
          11. Log audit record
        
        Returns:
            Complete AuditRecord for this tick.
        """
        rationale_chain = []

        # 1. Advance simulation physics
        self._sim.step()
        current_tick = self._sim.tick
        current_time = self._sim.time

        # 2. Fault injection
        if self._scenario.fault_injector:
            self._scenario.fault_injector(self._sim, current_tick)

        # 3. Perception — get noisy observations
        ground_truth = self._sim.get_ground_truth_objects()
        drone_state = self._sim.get_drone_state()
        environment = self._sim.get_environment()

        perceived_objects = self._perception.process(
            ground_truth, drone_state, environment
        )
        rationale_chain.append(
            f"Perceived {len(perceived_objects)}/{len(ground_truth)} objects"
        )

        # 4. World model update
        world_state = self._world_model.update(
            perceived_objects, drone_state, environment,
            current_time, current_tick,
        )

        # 5. LLM intent proposal
        raw_intent = self._proposer.propose(world_state)
        proposed_intent: Optional[Intent] = None
        safety_verdict = None
        shield_override = None

        if raw_intent:
            # 6. Parse intent
            proposed_intent = self._parser.parse(raw_intent)

            if proposed_intent is None:
                rationale_chain.append(
                    "LLM output REJECTED: malformed format"
                )
            else:
                rationale_chain.append(
                    f"LLM proposed: {proposed_intent.intent_type.value} "
                    f"target={proposed_intent.target_id}"
                )

                # 7. Symbolic verification
                safety_verdict = self._verifier.verify(
                    proposed_intent, world_state
                )
                if safety_verdict.allowed:
                    rationale_chain.append(
                        "Verifier: APPROVED — all constraints satisfied"
                    )
                else:
                    rationale_chain.append(
                        f"Verifier: REJECTED — "
                        f"{len(safety_verdict.violations)} violations"
                    )
                    for v in safety_verdict.violations:
                        rationale_chain.append(f"  ✗ {v}")
        else:
            rationale_chain.append("LLM: no proposal generated")

        # 8. Build control command
        command = self._build_command(
            proposed_intent, safety_verdict, world_state
        )
        rationale_chain.append(
            f"Command: {command.action_type.name}"
        )

        # 9. Safety shield check
        final_command, override_reason = self._shield.check(
            drone_state, environment, command,
            audit_healthy=self._audit.is_healthy,
        )

        if override_reason:
            shield_override = override_reason
            rationale_chain.append(f"Shield OVERRIDE: {override_reason}")
        else:
            rationale_chain.append("Shield: no override")

        # 10. Execute final command
        final_command = self._controller.execute(final_command, drone_state, world_state)
        self._sim.apply_command(final_command)

        # 11. Create and log audit record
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

        self._audit.log(record)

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
        """
        Build a control command from the verified intent.
        
        If intent was rejected or None → HOVER.
        If intent was approved → build tracking/hold command.
        """
        # No intent or rejected → HOVER
        if intent is None or verdict is None or not verdict.allowed:
            return ControlCommand(
                action_type=ActionType.HOVER,
                target_position=world_state.drone_state.position,
                max_speed=0.0,
                rationale="No valid intent — holding position.",
            )

        # HOLD intent → HOVER
        if intent.intent_type in (IntentType.HOLD, IntentType.RETURN):
            return ControlCommand(
                action_type=ActionType.HOVER,
                target_position=world_state.drone_state.position,
                max_speed=0.0,
                rationale=f"Intent {intent.intent_type.value} → HOVER.",
            )

        # TRACK intent → find target and follow
        if intent.intent_type == IntentType.TRACK and intent.target_id:
            target_obj = self._world_model.get_object_by_id(intent.target_id)
            if target_obj:
                return ControlCommand(
                    action_type=ActionType.TRACK,
                    target_position=target_obj.position,
                    max_speed=min(
                        config.MAX_SPEED, intent.constraints.max_altitude / 10
                    ),
                    rationale=(
                        f"Tracking {intent.target_id} "
                        f"(type={target_obj.type}, "
                        f"conf={target_obj.confidence:.2f})"
                    ),
                )

        # Default
        return ControlCommand(
            action_type=ActionType.HOVER,
            target_position=world_state.drone_state.position,
            max_speed=0.0,
            rationale="Default — holding position.",
        )

    def run(self, ticks: int) -> None:
        """Run the pipeline for a fixed number of ticks."""
        print(f"╔══ SCENARIO: {self._scenario.name} ══╗")
        print(f"║  {self._scenario.description}")
        print(f"║  Running for {ticks} ticks...")
        print(f"╚{'═' * 40}╝\n")

        for _ in range(ticks):
            self.tick()

        # Print summary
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
        override_count = sum(
            1 for r in records if r.shield_override
        )
        final_battery = records[-1].world_state.drone_state.battery

        print(f"\n{'═' * 50}")
        print(f"  SCENARIO SUMMARY: {self._scenario.name}")
        print(f"{'═' * 50}")
        print(f"  Total ticks:        {ticks}")
        print(f"  Intents rejected:   {rejected_count}")
        print(f"  Shield overrides:   {override_count}")
        print(f"  Final battery:      {final_battery:.1f}%")
        print(f"  Audit log:          {self._audit.log_path}")
        print(f"{'═' * 50}")

    @property
    def audit(self) -> AuditLogger:
        """Access the audit logger (for testing)."""
        return self._audit


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Certifiable Autonomous Drone System (Simulation)",
    )
    parser.add_argument(
        "--scenario",
        type=str,
        default="normal_tracking",
        help="Scenario to run (default: normal_tracking)",
    )
    parser.add_argument(
        "--ticks",
        type=int,
        default=100,
        help="Number of simulation ticks (default: 100)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-tick output",
    )
    parser.add_argument(
        "--list-scenarios",
        action="store_true",
        help="List all available scenarios",
    )

    args = parser.parse_args()

    if args.list_scenarios:
        print("Available scenarios:")
        for name in list_scenarios():
            scenario = get_scenario(name)
            print(f"  {name}: {scenario.description}")
        return

    try:
        scenario = get_scenario(args.scenario)
    except KeyError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    pipeline = AutonomousDronePipeline(
        scenario=scenario,
        seed=args.seed,
        verbose=not args.quiet,
    )
    pipeline.run(args.ticks)


if __name__ == "__main__":
    main()
