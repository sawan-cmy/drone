"""Tests for the hardware/HAL execution path without real MAVLink hardware."""

from drone.hal import (
    ActuatorInterface,
    DroneBackend,
    OperatingMode,
    RCSafetyInterface,
    SensorInterface,
)
from drone.main import AutonomousDronePipeline
from drone.models import (
    ActionType,
    ControlCommand,
    DroneState,
    Environment,
    GeofenceStatus,
    Position3D,
    TrackedObject,
    Velocity3D,
)
from drone.preflight import CheckStatus, PreflightChecklist
from drone.scenarios import get_scenario


class FakeHardwareSensors(SensorInterface):
    def __init__(self, objects=None):
        self.objects = list(objects or [])

    def get_drone_state(self):
        return DroneState(
            position=Position3D(0, 0, 50),
            velocity=Velocity3D(),
            altitude=50,
            battery=80,
            geofence_status=GeofenceStatus.INSIDE,
            heading=0,
        )

    def get_environment(self):
        return Environment(visibility=1.0, wind_speed=0.0, gps_health=1.0)

    def get_detected_objects(self):
        return list(self.objects)

    def is_healthy(self):
        return True

    def get_health_report(self):
        return {
            "gps_satellites": 10,
            "gps_fix_type": 3,
            "gps_status": "OK",
            "battery_percent": "80%",
            "battery_status": "OK",
            "heartbeat_status": "OK",
            "connection": "OK",
            "armed": False,
            "flight_mode": "GUIDED",
        }


class FakeHardwareActuator(ActuatorInterface):
    def __init__(self, ack=True):
        self.ack = ack
        self.commands = []
        self.armed = False
        self.shutdown_stopped = False

    def send_command(self, command: ControlCommand) -> bool:
        self.commands.append(command)
        return self.ack

    def arm(self) -> bool:
        self.armed = True
        return True

    def disarm(self) -> bool:
        self.armed = False
        return True

    def is_armed(self) -> bool:
        return self.armed

    def emergency_stop(self) -> None:
        self.armed = False
        self.shutdown_stopped = True


class FakeRCSafety(RCSafetyInterface):
    def is_rc_connected(self) -> bool:
        return True

    def is_kill_switch_active(self) -> bool:
        return False

    def get_rc_channels(self) -> dict:
        return {5: 1200, 6: 1500}

    def get_flight_mode(self) -> str:
        return "GUIDED"


class FakeHardwareBackend(DroneBackend):
    def __init__(self, ack=True, objects=None):
        self._sensors = FakeHardwareSensors(objects=objects)
        self._actuator = FakeHardwareActuator(ack=ack)
        self._rc = FakeRCSafety()
        self.steps = 0
        self.initialized = False
        self.shutdown_called = False

    def initialize(self) -> bool:
        self.initialized = True
        return True

    def shutdown(self) -> None:
        self.shutdown_called = True

    def step(self, dt: float) -> None:
        self.steps += 1

    @property
    def sensors(self) -> SensorInterface:
        return self._sensors

    @property
    def actuator(self) -> ActuatorInterface:
        return self._actuator

    @property
    def rc_safety(self):
        return self._rc

    @property
    def telemetry(self):
        return None

    @property
    def mode(self) -> OperatingMode:
        return OperatingMode.HARDWARE


def test_pipeline_uses_hardware_backend_actuator():
    backend = FakeHardwareBackend()
    pipeline = AutonomousDronePipeline(
        get_scenario("normal_tracking"),
        backend=backend,
        initialize_backend=False,
        verbose=False,
    )

    record = pipeline.tick()

    assert backend.steps == 1
    assert len(backend.actuator.commands) == 1
    assert backend.actuator.commands[0] == record.final_command
    assert record.final_command.action_type == ActionType.HOVER
    assert any("hardware backend" in item for item in record.rationale_chain)


def test_failed_hardware_ack_marks_audit_unhealthy():
    backend = FakeHardwareBackend(ack=False)
    pipeline = AutonomousDronePipeline(
        get_scenario("normal_tracking"),
        backend=backend,
        initialize_backend=False,
        verbose=False,
    )

    pipeline.tick()

    assert len(backend.actuator.commands) == 1
    assert pipeline.audit.is_healthy is False


def test_hardware_preflight_passes_with_status_fields_ok():
    backend = FakeHardwareBackend()
    passed, results = PreflightChecklist().run(backend)

    assert passed is True
    failed = [r for r in results if r.status == CheckStatus.FAIL]
    assert failed == []
