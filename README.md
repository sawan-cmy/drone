# Certifiable Autonomous Drone System

A safety-first autonomous drone simulation pipeline built for verification and auditability.

## Overview

This project simulates a certifiable autonomous drone system with a staged decision pipeline:

- **Simulation** of drone dynamics, environment, and objects
- **Perception** with sensor noise and object detection
- **World model** aggregation of trackable objects and drone state
- **LLM intent proposer** generating advisory mission intents
- **Intent parser** validating LLM output format
- **Symbolic verifier** checking hard safety constraints
- **Runtime safety shield** enforcing last-resort overrides
- **Control** converting approved intents into drone commands
- **Audit logging** recording every decision tick

The system is designed so untrusted LLM output is never trusted directly. Every proposed intent is independently verified and can be overridden by a runtime shield.

## Key Features

- Modular autonomous drone decision pipeline
- Safety-critical symbolic verification layer
- Runtime safety shield with prioritized overrides
- Scenario-driven simulation and fault injection
- Full audit trail per simulation tick
- Unit and integration tests for safety invariants

## Getting Started

### Requirements

- Python 3.8+ (or compatible interpreter)
- `pytest` for running tests

If you do not have a virtual environment yet, create one:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install pytest
```

### Running the project

You can run the system either through the interactive runner or directly from the package entry point.

#### Interactive runner

```bash
python run.py
```

#### Run a specific scenario

```bash
python run.py --scenario normal_tracking
python run.py --scenario llm_hallucination -t 50
```

#### Run the package entry point directly

```bash
python -m drone.main --scenario normal_tracking --ticks 200
python -m drone.main --scenario llm_hallucination --ticks 100
python -m drone.main --list-scenarios
```

## Available Scenarios

The repository includes several pre-built scenarios in `drone/scenarios.py`:

- `normal_tracking` — no faults, stable vehicle tracking
- `sensor_failure` — GPS degradation and visibility drop
- `llm_hallucination` — LLM hallucination attempts to track a human
- `wind_gust` — sudden unsafe wind gusts
- `low_battery` — rapid battery drain triggering RTH/land
- `geofence_approach` — drone moves into geofence buffer zone

## Project Structure

- `main.py` — orchestrates the full pipeline per tick
- `run.py` — interactive command-line runner
- `config.py` — safety constants and operating parameters
- `simulation.py` — simulated physics and environment state
- `perception.py` — sensor model and object detection
- `world_model.py` — world state aggregation
- `llm_proposer.py` — intent generation and parser
- `symbolic_verifier.py` — hard safety constraint checks
- `safety_shield.py` — runtime overrides and emergency logic
- `control.py` — command generation for the drone
- `audit.py` — audit logging of decision records
- `scenarios.py` — scenario definitions and fault injectors
- `models.py` — immutable data models and serialization
- `drivers/` — hardware driver stubs for camera, lidar, MAVLink
- `tests/` — automated tests and safety invariant validation

## Testing

Run the test suite with `pytest`:

```bash
python -m pytest tests
```

Sample assertions cover:

- full pipeline integration
- LLM proposer and parser behavior
- symbolic verifier safety checks
- safety shield overrides
- scenario-specific outcomes

## Notes

- This repository is built around a simulation-first architecture.
- The LLM proposer is advisory and may intentionally hallucinate in test scenarios.
- The symbolic verifier and runtime safety shield are the trusted safety layers.
- Audit logs are written to `audit_log.jsonl` by default.

## License

Add license information here if applicable.
