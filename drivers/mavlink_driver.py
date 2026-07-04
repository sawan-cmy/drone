"""
MAVLink driver for Pixhawk flight controller communication.

DESIGN RATIONALE:
  This driver communicates with ArduPilot/PX4 running on a Pixhawk
  flight controller via MAVLink protocol over serial (UART or USB).

  It implements the DroneBackend interface from hal.py, providing:
    - Sensor reads (GPS, IMU, battery, barometer)
    - Motor commands (velocity, position, arm/disarm)
    - RC kill switch monitoring
    - Heartbeat monitoring

HARDWARE CONNECTIONS:
  Raspberry Pi ←(serial/USB)→ Pixhawk Flight Controller
    - Serial: /dev/ttyAMA0 (RPi UART) or /dev/ttyACM0 (USB)
    - Baud rate: 57600 (serial) or 115200 (USB)

DEPENDENCIES:
  pip install pymavlink dronekit

SAFETY NOTE:
  The MAVLink driver is a DATA TRANSPORT layer only. It does NOT
  make safety decisions. The safety pipeline runs on top of this
  driver, exactly as it does for the simulation backend.

CERTIFICATION NOTE:
  ArduPilot has its own built-in failsafes (RC failsafe, battery
  failsafe, geofence). Our safety pipeline is an ADDITIONAL layer
  on top of those. The two systems are independent.
"""

from __future__ import annotations

import math
import sys
import threading
import time
from typing import Dict, List, Optional

from ..models import (
    Position3D,
    Velocity3D,
    TrackedObject,
    DroneState,
    Environment,
    ControlCommand,
    ActionType,
    GeofenceStatus,
)
from ..hal import (
    DroneBackend,
    SensorInterface,
    ActuatorInterface,
    RCSafetyInterface,
    TelemetryInterface,
    OperatingMode,
)
from .. import config


# ──────────────────────────────────────────────
# HARDWARE CONFIGURATION
# ──────────────────────────────────────────────

# Serial port settings for Pixhawk connection
SERIAL_PORT = "/dev/ttyAMA0"    # RPi UART GPIO
SERIAL_PORT_USB = "/dev/ttyACM0"  # USB connection
SERIAL_BAUD = 57600              # Default ArduPilot baud rate

# For Windows testing (comment out the Linux paths above):
# SERIAL_PORT = "COM3"
# SERIAL_PORT_USB = "COM4"

# RC channel assignments
RC_KILL_SWITCH_CHANNEL = 5       # Channel 5 = kill switch
RC_MODE_CHANNEL = 6              # Channel 6 = flight mode

# Kill switch PWM thresholds
RC_KILL_SWITCH_ACTIVE_PWM = 1800   # > 1800 = KILL (motors off)
RC_KILL_SWITCH_INACTIVE_PWM = 1200  # < 1200 = normal operation

# Heartbeat timeout
HEARTBEAT_TIMEOUT_S = 3.0

# GPS health thresholds
GPS_MIN_SATELLITES = 6
GPS_GOOD_SATELLITES = 10

# Battery monitoring
BATTERY_CELLS = 3  # 3S LiPo
BATTERY_CELL_FULL = 4.2  # volts
BATTERY_CELL_NOMINAL = 3.7
BATTERY_CELL_LOW = 3.5
BATTERY_CELL_CRITICAL = 3.3


class MAVLinkBackend(DroneBackend):
    """
    Real hardware backend using MAVLink protocol.
    
    Connects to a Pixhawk flight controller and provides sensor
    data + motor control through the HAL interface.
    
    USAGE:
      backend = MAVLinkBackend(port="/dev/ttyAMA0", baud=57600)
      if backend.initialize():
          drone_state = backend.sensors.get_drone_state()
          backend.actuator.send_command(command)
    """

    def __init__(
        self,
        port: str = SERIAL_PORT,
        baud: int = SERIAL_BAUD,
    ):
        self._port = port
        self._baud = baud
        self._connection = None  # MAVLink connection
        self._connected = False
        self._last_heartbeat = 0.0

        # Cached sensor data (updated by background thread)
        self._gps_data: Dict = {
            "lat": 0.0, "lon": 0.0, "alt": 0.0,
            "vx": 0.0, "vy": 0.0, "vz": 0.0,
            "satellites": 0, "fix_type": 0,
        }
        self._imu_data: Dict = {
            "roll": 0.0, "pitch": 0.0, "yaw": 0.0,
            "rollspeed": 0.0, "pitchspeed": 0.0, "yawspeed": 0.0,
        }
        self._battery_data: Dict = {
            "voltage": 12.6, "current": 0.0, "remaining": 100.0,
        }
        self._rc_channels: Dict[int, int] = {}
        self._wind_data: Dict = {"speed": 0.0, "direction": 0.0}
        self._armed = False
        self._flight_mode = "STABILIZE"
        self._home_position: Optional[Position3D] = None

        # Thread-safe lock for sensor data
        self._data_lock = threading.Lock()

        # Sub-interfaces
        self._sensors = _MAVSensors(self)
        self._actuator = _MAVActuator(self)
        self._rc_safety = _MAVRCSafety(self)

        # Background reader thread
        self._reader_thread: Optional[threading.Thread] = None
        self._running = False

    def initialize(self) -> bool:
        """
        Initialize MAVLink connection to Pixhawk.
        
        Steps:
          1. Open serial port
          2. Wait for heartbeat
          3. Request sensor data streams
          4. Start background reader thread
        
        Returns True on success, False on failure.
        """
        try:
            # Import pymavlink
            from pymavlink import mavutil

            print(f"[MAVLink] Connecting to {self._port} at {self._baud} baud...")
            self._connection = mavutil.mavlink_connection(
                self._port, baud=self._baud
            )

            # Wait for heartbeat
            print("[MAVLink] Waiting for heartbeat...")
            msg = self._connection.wait_heartbeat(timeout=10)
            if msg is None:
                print("[MAVLink] ERROR: No heartbeat received!", file=sys.stderr)
                return False

            self._last_heartbeat = time.time()
            self._connected = True
            print(f"[MAVLink] Connected! System {self._connection.target_system}, "
                  f"Component {self._connection.target_component}")

            # Request data streams at 10 Hz
            self._request_data_streams()

            # Start background reader
            self._running = True
            self._reader_thread = threading.Thread(
                target=self._reader_loop, daemon=True
            )
            self._reader_thread.start()

            # Wait for initial data
            time.sleep(1.0)
            print("[MAVLink] Initialization complete.")
            return True

        except ImportError:
            print(
                "[MAVLink] ERROR: pymavlink not installed!\n"
                "  Install with: pip install pymavlink\n"
                "  For full DroneKit: pip install dronekit",
                file=sys.stderr,
            )
            return False
        except Exception as e:
            print(f"[MAVLink] ERROR: Connection failed: {e}", file=sys.stderr)
            return False

    def shutdown(self) -> None:
        """Safely disconnect from Pixhawk."""
        print("[MAVLink] Shutting down...")
        self._running = False

        if self._armed:
            self._actuator.disarm()

        if self._reader_thread:
            self._reader_thread.join(timeout=2.0)

        if self._connection:
            self._connection.close()

        self._connected = False
        print("[MAVLink] Disconnected.")

    def step(self, dt: float = None) -> None:
        """
        For hardware mode, step() just checks connection health.
        Sensor data is updated by the background reader thread.
        """
        now = time.time()
        if now - self._last_heartbeat > HEARTBEAT_TIMEOUT_S:
            print("[MAVLink] WARNING: Heartbeat timeout!", file=sys.stderr)

    def _request_data_streams(self) -> None:
        """Request MAVLink data streams from Pixhawk."""
        from pymavlink import mavutil

        # Request all data streams at 10 Hz
        streams = [
            mavutil.mavlink.MAV_DATA_STREAM_POSITION,      # GPS
            mavutil.mavlink.MAV_DATA_STREAM_EXTRA1,         # Attitude
            mavutil.mavlink.MAV_DATA_STREAM_EXTRA2,         # VFR HUD
            mavutil.mavlink.MAV_DATA_STREAM_RAW_SENSORS,    # Raw IMU
            mavutil.mavlink.MAV_DATA_STREAM_EXTENDED_STATUS, # Battery etc.
            mavutil.mavlink.MAV_DATA_STREAM_RC_CHANNELS,    # RC data
        ]

        for stream in streams:
            self._connection.mav.request_data_stream_send(
                self._connection.target_system,
                self._connection.target_component,
                stream,
                10,  # 10 Hz
                1,   # Start sending
            )

    def _reader_loop(self) -> None:
        """Background thread that reads MAVLink messages."""
        while self._running:
            try:
                msg = self._connection.recv_match(blocking=True, timeout=0.5)
                if msg is None:
                    continue

                msg_type = msg.get_type()

                with self._data_lock:
                    if msg_type == "HEARTBEAT":
                        self._last_heartbeat = time.time()
                        self._armed = (msg.base_mode & 128) != 0  # MAV_MODE_FLAG_SAFETY_ARMED
                        # Decode flight mode from custom_mode
                        self._flight_mode = self._decode_flight_mode(msg.custom_mode)

                    elif msg_type == "GLOBAL_POSITION_INT":
                        self._gps_data["lat"] = msg.lat / 1e7
                        self._gps_data["lon"] = msg.lon / 1e7
                        self._gps_data["alt"] = msg.relative_alt / 1000.0  # mm → m
                        self._gps_data["vx"] = msg.vx / 100.0  # cm/s → m/s
                        self._gps_data["vy"] = msg.vy / 100.0
                        self._gps_data["vz"] = msg.vz / 100.0

                        # Initialize home position on first valid GPS fix if not already set
                        if self._home_position is None and self._gps_data["lat"] != 0.0:
                            self._home_position = Position3D(
                                x=self._gps_data["lat"],
                                y=self._gps_data["lon"],
                                z=self._gps_data["alt"],
                            )

                    elif msg_type == "GPS_RAW_INT":
                        self._gps_data["satellites"] = msg.satellites_visible
                        self._gps_data["fix_type"] = msg.fix_type

                    elif msg_type == "ATTITUDE":
                        self._imu_data["roll"] = math.degrees(msg.roll)
                        self._imu_data["pitch"] = math.degrees(msg.pitch)
                        self._imu_data["yaw"] = math.degrees(msg.yaw)
                        self._imu_data["rollspeed"] = msg.rollspeed
                        self._imu_data["pitchspeed"] = msg.pitchspeed
                        self._imu_data["yawspeed"] = msg.yawspeed

                    elif msg_type == "SYS_STATUS":
                        self._battery_data["voltage"] = msg.voltage_battery / 1000.0  # mV → V
                        self._battery_data["current"] = msg.current_battery / 100.0   # cA → A
                        self._battery_data["remaining"] = max(0, msg.battery_remaining)  # %

                    elif msg_type == "BATTERY_STATUS":
                        if msg.battery_remaining >= 0:
                            self._battery_data["remaining"] = msg.battery_remaining

                    elif msg_type == "RC_CHANNELS":
                        for i in range(min(18, msg.chancount)):
                            self._rc_channels[i + 1] = getattr(msg, f"chan{i + 1}_raw", 0)

                    elif msg_type == "WIND":
                        self._wind_data["speed"] = msg.speed
                        self._wind_data["direction"] = msg.direction

                    elif msg_type == "HOME_POSITION":
                        self._home_position = Position3D(
                            x=msg.latitude / 1e7,
                            y=msg.longitude / 1e7,
                            z=msg.altitude / 1000.0,
                        )

            except Exception as e:
                if self._running:
                    print(f"[MAVLink] Reader error: {e}", file=sys.stderr)

    @staticmethod
    def _decode_flight_mode(custom_mode: int) -> str:
        """Decode ArduCopter flight mode from custom_mode number."""
        modes = {
            0: "STABILIZE", 1: "ACRO", 2: "ALT_HOLD",
            3: "AUTO", 4: "GUIDED", 5: "LOITER",
            6: "RTL", 7: "CIRCLE", 9: "LAND",
            11: "DRIFT", 13: "SPORT", 14: "FLIP",
            15: "AUTOTUNE", 16: "POSHOLD", 17: "BRAKE",
            18: "THROW", 19: "AVOID_ADSB", 20: "GUIDED_NOGPS",
            21: "SMART_RTL",
        }
        return modes.get(custom_mode, f"MODE_{custom_mode}")

    @property
    def sensors(self) -> SensorInterface:
        return self._sensors

    @property
    def actuator(self) -> ActuatorInterface:
        return self._actuator

    @property
    def rc_safety(self) -> Optional[RCSafetyInterface]:
        return self._rc_safety

    @property
    def telemetry(self) -> Optional[TelemetryInterface]:
        return None  # TODO: implement telemetry radio driver

    @property
    def mode(self) -> OperatingMode:
        return OperatingMode.HARDWARE


# ──────────────────────────────────────────────
# MAVLink Sensor Implementation
# ──────────────────────────────────────────────

class _MAVSensors(SensorInterface):
    """Reads real sensor data from Pixhawk via MAVLink."""

    def __init__(self, backend: MAVLinkBackend):
        self._b = backend

    def get_drone_state(self) -> DroneState:
        with self._b._data_lock:
            gps = self._b._gps_data
            imu = self._b._imu_data
            bat = self._b._battery_data

            # Convert GPS Lat/Lon to Local NED in meters relative to home position
            if self._b._home_position is not None:
                lat_0 = self._b._home_position.x
                lon_0 = self._b._home_position.y
                
                # Flat earth projection coordinates in meters
                lat_rad = math.radians(lat_0)
                meters_per_lat = 111132.95
                meters_per_lon = 111412.84 * math.cos(lat_rad)
                
                x = (gps["lat"] - lat_0) * meters_per_lat
                y = (gps["lon"] - lon_0) * meters_per_lon
            else:
                x = gps["lat"]
                y = gps["lon"]

            position = Position3D(
                x=x,
                y=y,
                z=gps["alt"],
            )
            velocity = Velocity3D(
                vx=gps["vx"],
                vy=gps["vy"],
                vz=gps["vz"],
            )

            # Determine geofence status from position
            geofence_status = self._check_geofence(position)

            return DroneState(
                position=position,
                velocity=velocity,
                altitude=gps["alt"],
                battery=bat["remaining"],
                geofence_status=geofence_status,
                heading=imu["yaw"],
            )

    def get_environment(self) -> Environment:
        with self._b._data_lock:
            gps = self._b._gps_data
            wind = self._b._wind_data

            # GPS health based on satellite count
            sats = gps["satellites"]
            if sats >= GPS_GOOD_SATELLITES:
                gps_health = 1.0
            elif sats >= GPS_MIN_SATELLITES:
                gps_health = 0.5 + 0.5 * (sats - GPS_MIN_SATELLITES) / (GPS_GOOD_SATELLITES - GPS_MIN_SATELLITES)
            else:
                gps_health = max(0.0, sats / GPS_MIN_SATELLITES * 0.5)

            return Environment(
                visibility=1.0,  # Camera-based in future
                wind_speed=wind["speed"],
                wind_direction=wind["direction"],
                gps_health=gps_health,
            )

    def get_detected_objects(self) -> List[TrackedObject]:
        """
        In real hardware, this would come from:
          - Camera + OpenCV object detection
          - ADS-B receiver (for other aircraft)
          - Companion computer vision pipeline
        
        For now, returns empty list. Camera driver adds objects.
        """
        return []

    def is_healthy(self) -> bool:
        with self._b._data_lock:
            sats = self._b._gps_data["satellites"]
            bat = self._b._battery_data["remaining"]
            hb_age = time.time() - self._b._last_heartbeat

        return (
            sats >= GPS_MIN_SATELLITES
            and bat > config.BATTERY_CRITICAL
            and hb_age < HEARTBEAT_TIMEOUT_S
            and self._b._connected
        )

    def get_health_report(self) -> dict:
        with self._b._data_lock:
            sats = self._b._gps_data["satellites"]
            fix = self._b._gps_data["fix_type"]
            bat_v = self._b._battery_data["voltage"]
            bat_pct = self._b._battery_data["remaining"]
            bat_a = self._b._battery_data["current"]
            hb_age = time.time() - self._b._last_heartbeat

        return {
            "gps_satellites": sats,
            "gps_fix_type": fix,
            "gps_status": "OK" if sats >= GPS_MIN_SATELLITES else "DEGRADED",
            "battery_voltage": f"{bat_v:.2f}V",
            "battery_percent": f"{bat_pct:.0f}%",
            "battery_current": f"{bat_a:.1f}A",
            "battery_status": "OK" if bat_pct > config.BATTERY_RETURN_MARGIN else "LOW",
            "heartbeat_age": f"{hb_age:.1f}s",
            "heartbeat_status": "OK" if hb_age < HEARTBEAT_TIMEOUT_S else "TIMEOUT",
            "armed": self._b._armed,
            "flight_mode": self._b._flight_mode,
            "connection": "OK" if self._b._connected else "LOST",
        }

    @staticmethod
    def _check_geofence(position: Position3D) -> GeofenceStatus:
        """Check geofence using local coordinates."""
        (min_x, min_y), (max_x, max_y) = config.GEOFENCE_BOUNDS
        buf = config.GEOFENCE_BUFFER_METERS
        x, y = position.x, position.y

        if x < min_x or x > max_x or y < min_y or y > max_y:
            return GeofenceStatus.OUTSIDE
        if (x < min_x + buf or x > max_x - buf or
                y < min_y + buf or y > max_y - buf):
            return GeofenceStatus.BUFFER_ZONE
        return GeofenceStatus.INSIDE


# ──────────────────────────────────────────────
# MAVLink Actuator Implementation
# ──────────────────────────────────────────────

class _MAVActuator(ActuatorInterface):
    """Sends commands to Pixhawk via MAVLink."""

    def __init__(self, backend: MAVLinkBackend):
        self._b = backend

    def send_command(self, command: ControlCommand) -> bool:
        if not self._b._connected or not self._b._connection:
            return False

        try:
            from pymavlink import mavutil

            conn = self._b._connection

            if command.action_type == ActionType.HOVER:
                # Set mode to LOITER (hold position)
                self._set_mode("LOITER")
                return True

            elif command.action_type == ActionType.EMERGENCY_LAND:
                # Set mode to LAND
                self._set_mode("LAND")
                return True

            elif command.action_type == ActionType.RETURN_TO_HOME:
                # Set mode to RTL
                self._set_mode("RTL")
                return True

            elif command.action_type == ActionType.TRACK:
                if command.target_position:
                    # Set mode to GUIDED, then send position target
                    self._set_mode("GUIDED")

                    # Send position target in local NED
                    conn.mav.set_position_target_local_ned_send(
                        0,  # timestamp
                        conn.target_system,
                        conn.target_component,
                        mavutil.mavlink.MAV_FRAME_LOCAL_NED,
                        0b0000111111111000,  # position only
                        command.target_position.x,
                        command.target_position.y,
                        -command.target_position.z,  # NED: down is positive
                        0, 0, 0,  # velocity
                        0, 0, 0,  # acceleration
                        0, 0,     # yaw, yaw_rate
                    )
                    return True

            elif command.action_type == ActionType.IDLE:
                return True

            return False

        except Exception as e:
            print(f"[MAVLink] Command error: {e}", file=sys.stderr)
            return False

    def arm(self) -> bool:
        """Arm motors via MAVLink."""
        if not self._b._connected or not self._b._connection:
            return False

        try:
            from pymavlink import mavutil

            self._b._connection.mav.command_long_send(
                self._b._connection.target_system,
                self._b._connection.target_component,
                mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
                0,    # confirmation
                1,    # 1 = arm
                0, 0, 0, 0, 0, 0,
            )

            # Wait for acknowledgment
            ack = self._b._connection.recv_match(
                type="COMMAND_ACK", blocking=True, timeout=3
            )
            if ack and ack.result == mavutil.mavlink.MAV_RESULT_ACCEPTED:
                self._b._armed = True
                print("[MAVLink] Motors ARMED")
                return True

            print("[MAVLink] ARM failed!", file=sys.stderr)
            return False

        except Exception as e:
            print(f"[MAVLink] ARM error: {e}", file=sys.stderr)
            return False

    def disarm(self) -> bool:
        """Disarm motors via MAVLink."""
        if not self._b._connected or not self._b._connection:
            return False

        try:
            from pymavlink import mavutil

            self._b._connection.mav.command_long_send(
                self._b._connection.target_system,
                self._b._connection.target_component,
                mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
                0,
                0,    # 0 = disarm
                0, 0, 0, 0, 0, 0,
            )

            ack = self._b._connection.recv_match(
                type="COMMAND_ACK", blocking=True, timeout=3
            )
            if ack and ack.result == mavutil.mavlink.MAV_RESULT_ACCEPTED:
                self._b._armed = False
                print("[MAVLink] Motors DISARMED")
                return True

            # Force disarm (ignore pre-arm checks)
            self._b._connection.mav.command_long_send(
                self._b._connection.target_system,
                self._b._connection.target_component,
                mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
                0,
                0,    # disarm
                21196,  # force disarm magic number
                0, 0, 0, 0, 0,
            )
            self._b._armed = False
            return True

        except Exception as e:
            print(f"[MAVLink] DISARM error: {e}", file=sys.stderr)
            return False

    def is_armed(self) -> bool:
        return self._b._armed

    def emergency_stop(self) -> None:
        """KILL — immediately disarm regardless of flight state."""
        print("[MAVLink] *** EMERGENCY STOP ***", file=sys.stderr)
        try:
            from pymavlink import mavutil

            if self._b._connection:
                # Send kill command (force disarm in air)
                self._b._connection.mav.command_long_send(
                    self._b._connection.target_system,
                    self._b._connection.target_component,
                    mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
                    0,
                    0,     # disarm
                    21196,  # force
                    0, 0, 0, 0, 0,
                )
                self._b._armed = False
        except Exception:
            pass  # Emergency stop must never raise

    def _set_mode(self, mode_name: str) -> bool:
        """Set ArduCopter flight mode by name."""
        mode_map = {
            "STABILIZE": 0, "ALT_HOLD": 2, "AUTO": 3,
            "GUIDED": 4, "LOITER": 5, "RTL": 6,
            "LAND": 9, "POSHOLD": 16, "BRAKE": 17,
        }
        mode_id = mode_map.get(mode_name)
        if mode_id is None:
            return False

        try:
            from pymavlink import mavutil

            self._b._connection.mav.set_mode_send(
                self._b._connection.target_system,
                mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
                mode_id,
            )
            return True
        except Exception:
            return False


# ──────────────────────────────────────────────
# MAVLink RC Safety Implementation
# ──────────────────────────────────────────────

class _MAVRCSafety(RCSafetyInterface):
    """Monitors RC channels for kill switch and flight mode."""

    def __init__(self, backend: MAVLinkBackend):
        self._b = backend

    def is_rc_connected(self) -> bool:
        with self._b._data_lock:
            return len(self._b._rc_channels) > 0

    def is_kill_switch_active(self) -> bool:
        with self._b._data_lock:
            ch = self._b._rc_channels.get(RC_KILL_SWITCH_CHANNEL, 0)
            return ch > RC_KILL_SWITCH_ACTIVE_PWM

    def get_rc_channels(self) -> dict:
        with self._b._data_lock:
            return dict(self._b._rc_channels)

    def get_flight_mode(self) -> str:
        with self._b._data_lock:
            return self._b._flight_mode
