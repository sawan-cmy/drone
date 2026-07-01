"""
LiDAR driver for TF-Luna / TFmini rangefinders.

HARDWARE:
  TF-Luna or TFmini Plus connected via serial (UART):
    - RPi: /dev/ttyS0 (mini UART) or /dev/ttyAMA1 (UART4)
    - Baud rate: 115200
    - Output: distance in cm at up to 250 Hz

USAGE:
  Downward-facing: accurate altitude hold (better than barometer)
  Forward-facing: obstacle detection

DEPENDENCIES:
  pip install pyserial
"""

from __future__ import annotations

import struct
import time
from typing import Optional, Tuple


# TF-Luna serial protocol constants
TFLUNA_HEADER = 0x59
TFLUNA_FRAME_SIZE = 9


class LiDARDriver:
    """
    Serial driver for TF-Luna / TFmini LiDAR rangefinder.
    
    Reads distance measurements over UART. Returns distance
    in meters with strength (confidence) indicator.
    
    SAFETY NOTE:
      LiDAR provides accurate altitude data but has failure modes:
        - Reflective surfaces can give false readings
        - Rain/fog degrades signal strength
        - Max range is ~12m (TF-Luna) or ~12m (TFmini Plus)
      Always cross-check with barometer and GPS altitude.
    """

    def __init__(
        self,
        port: str = "/dev/ttyS0",
        baud: int = 115200,
        orientation: str = "down",  # "down" for altitude, "forward" for obstacle
    ):
        self._port = port
        self._baud = baud
        self._orientation = orientation
        self._serial = None
        self._initialized = False

        # Latest reading
        self._distance_m = 0.0
        self._strength = 0
        self._temperature = 0.0
        self._last_read_time = 0.0

    def initialize(self) -> bool:
        """Open serial connection to LiDAR sensor."""
        try:
            import serial

            self._serial = serial.Serial(
                port=self._port,
                baudrate=self._baud,
                timeout=0.1,
            )

            # Flush any stale data
            self._serial.reset_input_buffer()

            # Try to read a frame to verify connection
            time.sleep(0.1)
            dist, strength = self._read_frame()
            if dist is not None:
                self._initialized = True
                print(
                    f"[LiDAR] Initialized on {self._port} "
                    f"({self._orientation}) — first reading: {dist:.2f}m"
                )
                return True

            print("[LiDAR] ERROR: No valid data received")
            return False

        except ImportError:
            print("[LiDAR] ERROR: pyserial not installed! pip install pyserial")
            return False
        except Exception as e:
            print(f"[LiDAR] ERROR: {e}")
            return False

    def read(self) -> Tuple[float, float]:
        """
        Read distance and confidence from LiDAR.
        
        Returns:
            (distance_meters, confidence)
            confidence is [0.0, 1.0] based on signal strength.
            Returns (0.0, 0.0) on read failure.
        """
        if not self._initialized or not self._serial:
            return (0.0, 0.0)

        dist, strength = self._read_frame()
        if dist is not None:
            self._distance_m = dist
            self._strength = strength
            self._last_read_time = time.time()

            # Convert strength to confidence [0, 1]
            # TF-Luna: strength 0-65535, good readings > 100
            if strength > 1000:
                confidence = 1.0
            elif strength > 100:
                confidence = 0.5 + 0.5 * (strength - 100) / 900
            else:
                confidence = max(0.0, strength / 200)

            return (dist, confidence)

        return (self._distance_m, 0.0)  # Return last known distance with 0 confidence

    def _read_frame(self) -> Tuple[Optional[float], int]:
        """
        Read one complete TF-Luna frame.
        
        Frame format (9 bytes):
          Byte 0: 0x59 (header)
          Byte 1: 0x59 (header)
          Byte 2: Dist_L (distance low byte)
          Byte 3: Dist_H (distance high byte)
          Byte 4: Strength_L
          Byte 5: Strength_H
          Byte 6: Temp_L
          Byte 7: Temp_H
          Byte 8: Checksum (low byte of sum of bytes 0-7)
        
        Returns (distance_meters, strength) or (None, 0).
        """
        if not self._serial:
            return (None, 0)

        try:
            # Find header bytes (0x59 0x59)
            while True:
                byte1 = self._serial.read(1)
                if len(byte1) == 0:
                    return (None, 0)
                if byte1[0] == TFLUNA_HEADER:
                    byte2 = self._serial.read(1)
                    if len(byte2) == 0:
                        return (None, 0)
                    if byte2[0] == TFLUNA_HEADER:
                        break

            # Read remaining 7 bytes
            data = self._serial.read(7)
            if len(data) != 7:
                return (None, 0)

            # Parse
            dist_cm = data[0] | (data[1] << 8)
            strength = data[2] | (data[3] << 8)
            temp_raw = data[4] | (data[5] << 8)
            checksum = data[6]

            # Verify checksum
            frame_bytes = [TFLUNA_HEADER, TFLUNA_HEADER] + list(data[:6])
            calc_checksum = sum(frame_bytes) & 0xFF
            if calc_checksum != checksum:
                return (None, 0)

            # Convert
            distance_m = dist_cm / 100.0
            self._temperature = temp_raw / 8.0 - 256.0  # Celsius

            return (distance_m, strength)

        except Exception:
            return (None, 0)

    def get_altitude(self) -> Tuple[float, float]:
        """
        Get altitude reading (for downward-facing sensor).
        
        Returns: (altitude_meters, confidence)
        """
        if self._orientation != "down":
            return (0.0, 0.0)
        return self.read()

    def get_obstacle_distance(self) -> Tuple[float, float]:
        """
        Get obstacle distance (for forward-facing sensor).
        
        Returns: (distance_meters, confidence)
        """
        if self._orientation != "forward":
            return (0.0, 0.0)
        return self.read()

    def release(self) -> None:
        """Close serial connection."""
        if self._serial:
            self._serial.close()
            self._initialized = False
            print("[LiDAR] Released.")

    @property
    def is_healthy(self) -> bool:
        if not self._initialized:
            return False
        # Healthy if we got a reading in the last second
        return (time.time() - self._last_read_time) < 1.0

    @property
    def last_distance(self) -> float:
        return self._distance_m

    @property
    def temperature(self) -> float:
        return self._temperature
