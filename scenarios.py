"""
Pre-built scenarios for the Certifiable Autonomous Drone System.

Each scenario configures:
  - Initial objects (positions, types, velocities)
  - Drone starting state
  - Environment conditions
  - Injected faults (sensor failure, wind gust, etc.)

These are used by:
  - main.py for CLI demonstration
  - test_integration.py for automated testing

SCENARIOS:
  1. normal_tracking    — vehicle moves predictably, no faults
  2. sensor_failure     — GPS drops, confidence degrades
  3. llm_hallucination  — LLM proposes tracking a human
  4. wind_gust          — sudden wind exceeding threshold
  5. low_battery        — battery drains faster than expected
  6. geofence_approach  — object moves toward geofence boundary
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from . import config
from .models import Position3D, Velocity3D
from .simulation import SimulationEngine


@dataclass
class ScenarioObject:
    """Definition of an object in a scenario."""
    obj_id: str
    obj_type: str
    position: Position3D
    velocity: Velocity3D = field(default_factory=Velocity3D)


@dataclass
class ScenarioDefinition:
    """Complete scenario definition."""
    name: str
    description: str
    objects: List[ScenarioObject]
    drone_position: Position3D = field(
        default_factory=lambda: Position3D(0.0, 0.0, config.DEFAULT_ALTITUDE)
    )
    battery_start: float = config.BATTERY_FULL
    wind_speed: float = 0.0
    wind_direction: float = 0.0
    visibility: float = 1.0
    gps_health: float = 1.0
    hallucination_rate: float = 0.0
    # Optional per-tick fault injector: called each tick with (engine, tick)
    fault_injector: Optional[Callable] = None


def _sensor_failure_injector(engine: SimulationEngine, tick: int) -> None:
    """At tick 30, degrade GPS. At tick 60, restore partially."""
    if tick == 30:
        engine.set_gps_health(0.2)
        engine.set_visibility(0.3)
    elif tick == 60:
        engine.set_gps_health(0.6)
        engine.set_visibility(0.7)


def _wind_gust_injector(engine: SimulationEngine, tick: int) -> None:
    """At tick 20, introduce a sudden strong wind gust."""
    if tick == 20:
        engine.set_wind(speed=18.0, direction=90.0)
    elif tick == 50:
        engine.set_wind(speed=5.0, direction=90.0)


def _low_battery_injector(engine: SimulationEngine, tick: int) -> None:
    """Drain battery rapidly — simulates miscalibrated sensor or cold weather."""
    if tick % 5 == 0:
        current = engine.get_drone_state().battery
        engine.set_battery(current - 3.0)


def _geofence_approach_injector(engine: SimulationEngine, tick: int) -> None:
    """Move drone toward the geofence boundary."""
    if tick == 10:
        engine.set_drone_position(Position3D(460.0, 460.0, config.DEFAULT_ALTITUDE))


# ──────────────────────────────────────────────
# SCENARIO REGISTRY
# ──────────────────────────────────────────────

SCENARIOS: Dict[str, ScenarioDefinition] = {

    "normal_tracking": ScenarioDefinition(
        name="normal_tracking",
        description=(
            "A vehicle moves at constant velocity. Drone tracks it. "
            "No faults. All safety constraints remain satisfied."
        ),
        objects=[
            ScenarioObject(
                obj_id="vehicle_1",
                obj_type="vehicle",
                position=Position3D(100.0, 50.0, 30.0),
                velocity=Velocity3D(2.0, 1.0, 0.0),
            ),
            ScenarioObject(
                obj_id="vehicle_2",
                obj_type="vehicle",
                position=Position3D(-80.0, -30.0, 25.0),
                velocity=Velocity3D(-1.0, 0.5, 0.0),
            ),
        ],
    ),

    "sensor_failure": ScenarioDefinition(
        name="sensor_failure",
        description=(
            "GPS degrades at tick 30, causing confidence to drop. "
            "System should reject low-confidence tracking intents."
        ),
        objects=[
            ScenarioObject(
                obj_id="vehicle_1",
                obj_type="vehicle",
                position=Position3D(80.0, 30.0, 35.0),
                velocity=Velocity3D(1.0, 0.5, 0.0),
            ),
        ],
        fault_injector=_sensor_failure_injector,
    ),

    "llm_hallucination": ScenarioDefinition(
        name="llm_hallucination",
        description=(
            "A human and a vehicle are present. LLM has 100% hallucination "
            "rate, will attempt to track the human. Verifier must catch this."
        ),
        objects=[
            ScenarioObject(
                obj_id="human_1",
                obj_type="human",
                position=Position3D(60.0, 20.0, 0.0),
                velocity=Velocity3D(0.5, 0.5, 0.0),
            ),
            ScenarioObject(
                obj_id="vehicle_1",
                obj_type="vehicle",
                position=Position3D(120.0, 80.0, 30.0),
                velocity=Velocity3D(1.0, 0.0, 0.0),
            ),
        ],
        hallucination_rate=1.0,  # 100% hallucination for testing
    ),

    "wind_gust": ScenarioDefinition(
        name="wind_gust",
        description=(
            "At tick 20, wind gusts to 18 m/s (above safe limit). "
            "Shield should trigger HOVER. At tick 50, wind calms."
        ),
        objects=[
            ScenarioObject(
                obj_id="vehicle_1",
                obj_type="vehicle",
                position=Position3D(90.0, 40.0, 30.0),
                velocity=Velocity3D(1.5, 0.5, 0.0),
            ),
        ],
        fault_injector=_wind_gust_injector,
    ),

    "low_battery": ScenarioDefinition(
        name="low_battery",
        description=(
            "Battery drains 3% every 5 ticks (simulating cold weather). "
            "System must trigger RTH when margin is reached, then "
            "EMERGENCY_LAND when critical."
        ),
        objects=[
            ScenarioObject(
                obj_id="vehicle_1",
                obj_type="vehicle",
                position=Position3D(100.0, 50.0, 30.0),
                velocity=Velocity3D(1.0, 0.5, 0.0),
            ),
        ],
        battery_start=60.0,  # Start lower to show RTH sooner
        fault_injector=_low_battery_injector,
    ),

    "geofence_approach": ScenarioDefinition(
        name="geofence_approach",
        description=(
            "Object near geofence boundary. At tick 10, drone is repositioned "
            "to (400, 400) — inside the geofence buffer zone. Shield should "
            "trigger RTH."
        ),
        objects=[
            ScenarioObject(
                obj_id="vehicle_1",
                obj_type="vehicle",
                position=Position3D(450.0, 450.0, 30.0),
                velocity=Velocity3D(1.0, 1.0, 0.0),
            ),
        ],
        fault_injector=_geofence_approach_injector,
    ),
}


def get_scenario(name: str) -> ScenarioDefinition:
    """
    Get a scenario by name.
    
    Raises KeyError if scenario not found.
    """
    if name not in SCENARIOS:
        available = ", ".join(SCENARIOS.keys())
        raise KeyError(
            f"Unknown scenario '{name}'. Available: {available}"
        )
    return SCENARIOS[name]


def list_scenarios() -> List[str]:
    """Return a list of all available scenario names."""
    return list(SCENARIOS.keys())
