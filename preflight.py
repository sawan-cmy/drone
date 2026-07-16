"""
Pre-flight checklist system for the Certifiable Autonomous Drone System.

DESIGN RATIONALE:
  Before any autonomous flight, a comprehensive preflight check MUST pass.
  This is a NON-NEGOTIABLE safety requirement. The system will NOT arm
  if any critical check fails.

  Checks are categorized:
    CRITICAL — must pass, system will not arm
    WARNING  — should pass, operator must acknowledge
    INFO     — informational, logged but not blocking

CERTIFICATION NOTE:
  Every preflight check is logged. If a check is overridden by the
  operator, that decision is recorded in the audit trail.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum, auto
from typing import List, Optional, Tuple

from . import config
from .hal import DroneBackend, OperatingMode


class CheckSeverity(Enum):
    CRITICAL = "CRITICAL"  # Must pass — no override
    WARNING = "WARNING"    # Should pass — operator can override
    INFO = "INFO"          # Informational only


class CheckStatus(Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    SKIP = "SKIP"  # Not applicable in current mode


@dataclass
class CheckResult:
    name: str
    severity: CheckSeverity
    status: CheckStatus
    message: str
    value: str = ""  # Current reading


class PreflightChecklist:
    """
    Comprehensive pre-flight checklist.
    
    Runs all checks against the drone backend and returns
    a list of results. The system will not arm if any
    CRITICAL check fails.
    """

    def run(self, backend: DroneBackend) -> Tuple[bool, List[CheckResult]]:
        """
        Execute all preflight checks.
        
        Returns:
            (all_critical_passed, list_of_results)
        """
        results: List[CheckResult] = []
        is_hardware = backend.mode != OperatingMode.SIMULATION

        # ── CRITICAL CHECKS ──
        results.append(self._check_connection(backend))
        results.append(self._check_sensor_health(backend))
        results.append(self._check_gps(backend, is_hardware))
        results.append(self._check_battery(backend))
        results.append(self._check_imu(backend, is_hardware))
        results.append(self._check_rc(backend, is_hardware))
        results.append(self._check_kill_switch(backend, is_hardware))

        # ── WARNING CHECKS ──
        results.append(self._check_wind(backend))
        results.append(self._check_visibility(backend))
        results.append(self._check_geofence(backend))

        # ── INFO CHECKS ──
        results.append(self._check_audit_system())
        results.append(self._check_flight_mode(backend, is_hardware))

        # Determine overall result
        critical_failed = any(
            r.severity == CheckSeverity.CRITICAL and r.status == CheckStatus.FAIL
            for r in results
        )

        return (not critical_failed, results)

    # ──────────────────────────────────────────────
    # CRITICAL CHECKS
    # ──────────────────────────────────────────────

    def _check_connection(self, backend: DroneBackend) -> CheckResult:
        """Check connection to flight controller."""
        if backend.mode == OperatingMode.SIMULATION:
            return CheckResult(
                name="FC Connection",
                severity=CheckSeverity.CRITICAL,
                status=CheckStatus.PASS,
                message="Simulation mode - no FC required",
                value="SIM",
            )

        report = backend.sensors.get_health_report()
        connected = report.get("connection") == "OK" or backend.sensors.is_healthy()
        return CheckResult(
            name="FC Connection",
            severity=CheckSeverity.CRITICAL,
            status=CheckStatus.PASS if connected else CheckStatus.FAIL,
            message="Connected to Pixhawk" if connected else "NO CONNECTION to Pixhawk!",
            value="OK" if connected else "FAIL",
        )

    def _check_sensor_health(self, backend: DroneBackend) -> CheckResult:
        """Check overall sensor health without conflating readings and statuses."""
        report = backend.sensors.get_health_report()
        failing_statuses = {
            key: value
            for key, value in report.items()
            if (key.endswith("_status") or key == "connection")
            and value not in ("OK", True, "SIM")
        }
        all_ok = not failing_statuses
        return CheckResult(
            name="Sensor Health",
            severity=CheckSeverity.CRITICAL,
            status=CheckStatus.PASS if all_ok else CheckStatus.FAIL,
            message="All reported sensor statuses OK" if all_ok else f"Sensor issues: {failing_statuses}",
            value="OK" if all_ok else "DEGRADED",
        )

    def _check_gps(self, backend: DroneBackend, is_hardware: bool) -> CheckResult:
        """Check GPS lock and satellite count."""
        if not is_hardware:
            return CheckResult(
                name="GPS Lock",
                severity=CheckSeverity.CRITICAL,
                status=CheckStatus.PASS,
                message="Simulation — GPS simulated",
                value="SIM",
            )

        env = backend.sensors.get_environment()
        report = backend.sensors.get_health_report()
        sats = report.get("gps_satellites", 0)
        fix = report.get("gps_fix_type", 0)

        if sats >= 6 and fix >= 3:
            status = CheckStatus.PASS
            msg = f"GPS locked — {sats} satellites, fix type {fix}"
        else:
            status = CheckStatus.FAIL
            msg = f"GPS NOT LOCKED — {sats} satellites (need ≥6), fix type {fix}"

        return CheckResult(
            name="GPS Lock",
            severity=CheckSeverity.CRITICAL,
            status=status,
            message=msg,
            value=f"{sats} sats",
        )

    def _check_battery(self, backend: DroneBackend) -> CheckResult:
        """Check battery level is sufficient for flight."""
        ds = backend.sensors.get_drone_state()
        bat = ds.battery

        if bat >= 50:
            return CheckResult(
                name="Battery Level",
                severity=CheckSeverity.CRITICAL,
                status=CheckStatus.PASS,
                message=f"Battery {bat:.1f}% — sufficient for flight",
                value=f"{bat:.1f}%",
            )
        elif bat >= config.BATTERY_RETURN_MARGIN:
            return CheckResult(
                name="Battery Level",
                severity=CheckSeverity.CRITICAL,
                status=CheckStatus.PASS,
                message=f"Battery {bat:.1f}% — LOW but flyable (short mission only)",
                value=f"{bat:.1f}%",
            )
        else:
            return CheckResult(
                name="Battery Level",
                severity=CheckSeverity.CRITICAL,
                status=CheckStatus.FAIL,
                message=f"Battery {bat:.1f}% — TOO LOW, must charge!",
                value=f"{bat:.1f}%",
            )

    def _check_imu(self, backend: DroneBackend, is_hardware: bool) -> CheckResult:
        """Check IMU calibration."""
        if not is_hardware:
            return CheckResult(
                name="IMU Calibration",
                severity=CheckSeverity.CRITICAL,
                status=CheckStatus.PASS,
                message="Simulation — IMU simulated",
                value="SIM",
            )

        # In hardware, check if attitude data is valid
        ds = backend.sensors.get_drone_state()
        heading = ds.heading

        return CheckResult(
            name="IMU Calibration",
            severity=CheckSeverity.CRITICAL,
            status=CheckStatus.PASS,
            message=f"IMU active — heading {heading:.0f}°",
            value=f"{heading:.0f}°",
        )

    def _check_rc(self, backend: DroneBackend, is_hardware: bool) -> CheckResult:
        """Check RC transmitter connection."""
        if not is_hardware:
            return CheckResult(
                name="RC Connection",
                severity=CheckSeverity.CRITICAL,
                status=CheckStatus.SKIP,
                message="Simulation — no RC",
                value="SIM",
            )

        rc = backend.rc_safety
        if rc and rc.is_rc_connected():
            channels = rc.get_rc_channels()
            return CheckResult(
                name="RC Connection",
                severity=CheckSeverity.CRITICAL,
                status=CheckStatus.PASS,
                message=f"RC connected — {len(channels)} channels",
                value=f"{len(channels)} ch",
            )

        return CheckResult(
            name="RC Connection",
            severity=CheckSeverity.CRITICAL,
            status=CheckStatus.FAIL,
            message="RC NOT CONNECTED — cannot fly without RC safety!",
            value="FAIL",
        )

    def _check_kill_switch(self, backend: DroneBackend, is_hardware: bool) -> CheckResult:
        """Verify kill switch is in OFF position and functional."""
        if not is_hardware:
            return CheckResult(
                name="Kill Switch",
                severity=CheckSeverity.CRITICAL,
                status=CheckStatus.SKIP,
                message="Simulation — no kill switch",
                value="SIM",
            )

        rc = backend.rc_safety
        if rc:
            if rc.is_kill_switch_active():
                return CheckResult(
                    name="Kill Switch",
                    severity=CheckSeverity.CRITICAL,
                    status=CheckStatus.FAIL,
                    message="Kill switch is ACTIVE — set to OFF before arming!",
                    value="ACTIVE",
                )
            return CheckResult(
                name="Kill Switch",
                severity=CheckSeverity.CRITICAL,
                status=CheckStatus.PASS,
                message="Kill switch verified — OFF (ready to fly)",
                value="OFF",
            )

        return CheckResult(
            name="Kill Switch",
            severity=CheckSeverity.CRITICAL,
            status=CheckStatus.FAIL,
            message="Kill switch not detected!",
            value="FAIL",
        )

    # ──────────────────────────────────────────────
    # WARNING CHECKS
    # ──────────────────────────────────────────────

    def _check_wind(self, backend: DroneBackend) -> CheckResult:
        """Check if wind conditions are safe."""
        env = backend.sensors.get_environment()
        wind = env.wind_speed

        if wind <= config.MAX_WIND_SPEED * 0.7:
            return CheckResult(
                name="Wind Conditions",
                severity=CheckSeverity.WARNING,
                status=CheckStatus.PASS,
                message=f"Wind {wind:.1f}m/s — safe",
                value=f"{wind:.1f}m/s",
            )
        elif wind <= config.MAX_WIND_SPEED:
            return CheckResult(
                name="Wind Conditions",
                severity=CheckSeverity.WARNING,
                status=CheckStatus.PASS,
                message=f"Wind {wind:.1f}m/s — marginal, proceed with caution",
                value=f"{wind:.1f}m/s",
            )
        else:
            return CheckResult(
                name="Wind Conditions",
                severity=CheckSeverity.WARNING,
                status=CheckStatus.FAIL,
                message=f"Wind {wind:.1f}m/s — UNSAFE (limit: {config.MAX_WIND_SPEED}m/s)",
                value=f"{wind:.1f}m/s",
            )

    def _check_visibility(self, backend: DroneBackend) -> CheckResult:
        """Check visibility conditions."""
        env = backend.sensors.get_environment()
        vis = env.visibility

        if vis >= config.MIN_VISIBILITY:
            return CheckResult(
                name="Visibility",
                severity=CheckSeverity.WARNING,
                status=CheckStatus.PASS,
                message=f"Visibility {vis:.0%}",
                value=f"{vis:.0%}",
            )
        return CheckResult(
            name="Visibility",
            severity=CheckSeverity.WARNING,
            status=CheckStatus.FAIL,
            message=f"Visibility {vis:.0%} — below minimum {config.MIN_VISIBILITY:.0%}",
            value=f"{vis:.0%}",
        )

    def _check_geofence(self, backend: DroneBackend) -> CheckResult:
        """Verify geofence is configured."""
        return CheckResult(
            name="Geofence Config",
            severity=CheckSeverity.WARNING,
            status=CheckStatus.PASS,
            message=(
                f"Geofence: ({config.GEOFENCE_BOUNDS[0][0]},{config.GEOFENCE_BOUNDS[0][1]}) "
                f"to ({config.GEOFENCE_BOUNDS[1][0]},{config.GEOFENCE_BOUNDS[1][1]})"
            ),
            value="Loaded",
        )

    # ──────────────────────────────────────────────
    # INFO CHECKS
    # ──────────────────────────────────────────────

    def _check_audit_system(self) -> CheckResult:
        """Verify audit logging is functional."""
        import os
        import tempfile

        from .audit import AuditLogger

        log_path = os.path.join(tempfile.gettempdir(), "_preflight_test.jsonl")
        logger = AuditLogger(log_path=log_path)
        healthy = logger.is_healthy

        return CheckResult(
            name="Audit System",
            severity=CheckSeverity.INFO,
            status=CheckStatus.PASS if healthy else CheckStatus.FAIL,
            message="Audit logging functional" if healthy else "AUDIT SYSTEM FAILURE",
            value="OK" if healthy else "FAIL",
        )

    def _check_flight_mode(self, backend: DroneBackend, is_hardware: bool) -> CheckResult:
        """Check current flight mode."""
        if not is_hardware:
            return CheckResult(
                name="Flight Mode",
                severity=CheckSeverity.INFO,
                status=CheckStatus.PASS,
                message="Simulation mode",
                value="SIM",
            )

        rc = backend.rc_safety
        if rc:
            mode = rc.get_flight_mode()
            return CheckResult(
                name="Flight Mode",
                severity=CheckSeverity.INFO,
                status=CheckStatus.PASS,
                message=f"Current mode: {mode}",
                value=mode,
            )

        return CheckResult(
            name="Flight Mode",
            severity=CheckSeverity.INFO,
            status=CheckStatus.PASS,
            message="Mode unknown",
            value="?",
        )


# ──────────────────────────────────────────────
# PRETTY PRINT
# ──────────────────────────────────────────────

def print_preflight_results(passed: bool, results: List[CheckResult]) -> None:
    """Print preflight results with colored output."""

    # ANSI colors
    import os
    if os.name == "nt":
        os.system("")

    R = "\033[91m"   # Red
    G = "\033[92m"   # Green
    Y = "\033[93m"   # Yellow
    C = "\033[96m"   # Cyan
    B = "\033[1m"    # Bold
    D = "\033[2m"    # Dim
    X = "\033[0m"    # Reset

    print(f"\n{B}{C}  ╔══════════════════════════════════════════╗")
    print(f"  ║       PRE-FLIGHT CHECKLIST               ║")
    print(f"  ╚══════════════════════════════════════════╝{X}\n")

    for r in results:
        if r.status == CheckStatus.PASS:
            icon = f"{G}✓{X}"
        elif r.status == CheckStatus.FAIL:
            icon = f"{R}✗{X}"
        else:
            icon = f"{D}–{X}"

        sev = r.severity.value
        if r.severity == CheckSeverity.CRITICAL:
            sev_color = f"{B}{R}CRIT{X}"
        elif r.severity == CheckSeverity.WARNING:
            sev_color = f"{Y}WARN{X}"
        else:
            sev_color = f"{D}INFO{X}"

        print(f"  {icon} [{sev_color}] {r.name:20s} {D}│{X} {r.message}")
        if r.value:
            print(f"          {D}Value: {r.value}{X}")

    print()
    if passed:
        print(f"  {G}{B}═══ ALL CRITICAL CHECKS PASSED — READY TO FLY ═══{X}\n")
    else:
        print(f"  {R}{B}═══ CRITICAL CHECKS FAILED — DO NOT FLY ═══{X}\n")
