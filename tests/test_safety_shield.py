"""
Tests for the Runtime Safety Shield.

Tests:
  - Override priority (EMERGENCY > RTH > HOVER > normal)
  - Individual safety checks
  - Watchdog trigger
  - Multi-failure detection
"""

import pytest

from drone import config
from drone.models import (
    Position3D,
    Velocity3D,
    DroneState,
    Environment,
    ControlCommand,
    ActionType,
    GeofenceStatus,
)
from drone.safety_shield import RuntimeSafetyShield


def _make_drone_state(
    pos=Position3D(0, 0, 50),
    battery=80.0,
    geofence=GeofenceStatus.INSIDE,
):
    return DroneState(
        position=pos,
        velocity=Velocity3D(),
        altitude=pos.z,
        battery=battery,
        geofence_status=geofence,
    )


def _make_env(wind=0.0, gps=1.0):
    return Environment(wind_speed=wind, gps_health=gps)


def _make_normal_command():
    return ControlCommand(action_type=ActionType.TRACK, max_speed=5.0)


class TestBattery:
    def test_critical_battery_triggers_emergency_land(self):
        shield = RuntimeSafetyShield()
        ds = _make_drone_state(battery=5.0)
        cmd, reason = shield.check(ds, _make_env(), _make_normal_command())
        assert cmd.action_type == ActionType.EMERGENCY_LAND
        assert reason is not None

    def test_low_battery_triggers_rth(self):
        shield = RuntimeSafetyShield()
        ds = _make_drone_state(battery=18.0)
        cmd, reason = shield.check(ds, _make_env(), _make_normal_command())
        assert cmd.action_type == ActionType.RETURN_TO_HOME
        assert reason is not None

    def test_normal_battery_no_override(self):
        shield = RuntimeSafetyShield()
        ds = _make_drone_state(battery=80.0)
        cmd, reason = shield.check(ds, _make_env(), _make_normal_command())
        assert reason is None


class TestGeofenceShield:
    def test_outside_triggers_rth(self):
        shield = RuntimeSafetyShield()
        ds = _make_drone_state(geofence=GeofenceStatus.OUTSIDE)
        cmd, reason = shield.check(ds, _make_env(), _make_normal_command())
        assert cmd.action_type == ActionType.RETURN_TO_HOME
        assert "GEOFENCE" in reason

    def test_buffer_triggers_rth(self):
        shield = RuntimeSafetyShield()
        ds = _make_drone_state(geofence=GeofenceStatus.BUFFER_ZONE)
        cmd, reason = shield.check(ds, _make_env(), _make_normal_command())
        assert cmd.action_type == ActionType.RETURN_TO_HOME


class TestAltitudeShield:
    def test_low_altitude_triggers_hover(self):
        shield = RuntimeSafetyShield()
        ds = _make_drone_state(pos=Position3D(0, 0, 5))
        cmd, reason = shield.check(ds, _make_env(), _make_normal_command())
        assert cmd.action_type == ActionType.HOVER

    def test_high_altitude_triggers_hover(self):
        shield = RuntimeSafetyShield()
        ds = _make_drone_state(pos=Position3D(0, 0, 200))
        cmd, reason = shield.check(ds, _make_env(), _make_normal_command())
        assert cmd.action_type == ActionType.HOVER


class TestWind:
    def test_high_wind_triggers_hover(self):
        shield = RuntimeSafetyShield()
        ds = _make_drone_state()
        env = _make_env(wind=20.0)
        cmd, reason = shield.check(ds, env, _make_normal_command())
        assert cmd.action_type == ActionType.HOVER
        assert "WIND" in reason


class TestGPS:
    def test_bad_gps_triggers_hover(self):
        shield = RuntimeSafetyShield()
        ds = _make_drone_state()
        env = _make_env(gps=0.2)
        cmd, reason = shield.check(ds, env, _make_normal_command())
        assert cmd.action_type == ActionType.HOVER


class TestWatchdog:
    def test_watchdog_triggers_after_timeout(self):
        shield = RuntimeSafetyShield()
        ds = _make_drone_state()
        idle_cmd = ControlCommand(action_type=ActionType.IDLE)

        # Feed IDLE commands until watchdog triggers
        for _ in range(config.WATCHDOG_TIMEOUT_TICKS - 1):
            cmd, reason = shield.check(ds, _make_env(), idle_cmd)

        # Next one should trigger
        cmd, reason = shield.check(ds, _make_env(), idle_cmd)
        assert cmd.action_type == ActionType.HOVER
        assert "WATCHDOG" in reason


class TestAuditHealth:
    def test_audit_failure_triggers_rth(self):
        shield = RuntimeSafetyShield()
        ds = _make_drone_state()
        cmd, reason = shield.check(
            ds, _make_env(), _make_normal_command(), audit_healthy=False
        )
        assert cmd.action_type == ActionType.RETURN_TO_HOME


class TestOverridePriority:
    def test_emergency_overrides_rth(self):
        """Critical battery (emergency) should override geofence RTH."""
        shield = RuntimeSafetyShield()
        ds = _make_drone_state(
            battery=5.0,  # critical
            geofence=GeofenceStatus.OUTSIDE,  # also RTH
        )
        cmd, reason = shield.check(ds, _make_env(), _make_normal_command())
        assert cmd.action_type == ActionType.EMERGENCY_LAND


class TestMultiFailure:
    def test_three_failures_triggers_emergency(self):
        shield = RuntimeSafetyShield()
        ds = _make_drone_state(
            pos=Position3D(0, 0, 5),  # low altitude
            battery=18.0,  # low battery
            geofence=GeofenceStatus.OUTSIDE,  # outside geofence
        )
        env = _make_env(wind=20.0, gps=0.2)  # bad wind + bad gps
        cmd, reason = shield.check(ds, env, _make_normal_command())
        assert cmd.action_type == ActionType.EMERGENCY_LAND
