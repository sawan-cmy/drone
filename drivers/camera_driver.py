"""
Camera driver for object detection.

DESIGN RATIONALE:
  Uses OpenCV to capture frames from the RPi Camera (or USB camera)
  and detect objects. Detected objects are returned as TrackedObjects
  with confidence scores.

  For a production system, replace the simple color-based detector
  with a proper ML model (YOLO, SSD, etc.) running on Jetson Nano.

HARDWARE:
  - RPi Camera Module V2 (CSI) → /dev/video0
  - USB Camera → /dev/video1

DEPENDENCIES:
  pip install opencv-python numpy
"""

from __future__ import annotations

import math
import time
from typing import List, Optional, Tuple

from ..models import Position3D, Velocity3D, TrackedObject


class CameraDriver:
    """
    Camera-based object detection driver.
    
    Captures frames from camera and detects objects using
    OpenCV. Returns TrackedObjects with estimated positions
    and confidence scores.
    
    SAFETY NOTE:
      Camera-derived positions have HIGH uncertainty. The
      perception pipeline assigns lower confidence to camera-only
      detections compared to GPS-based ADS-B contacts.
    """

    def __init__(
        self,
        camera_index: int = 0,
        resolution: Tuple[int, int] = (640, 480),
        fps: int = 15,
    ):
        self._camera_index = camera_index
        self._resolution = resolution
        self._fps = fps
        self._cap = None
        self._initialized = False
        self._frame_count = 0
        self._last_detections: List[TrackedObject] = []

    def initialize(self) -> bool:
        """
        Open camera and configure capture settings.
        Returns True on success.
        """
        try:
            import cv2

            self._cap = cv2.VideoCapture(self._camera_index)
            if not self._cap.isOpened():
                print(f"[Camera] ERROR: Cannot open camera {self._camera_index}")
                return False

            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._resolution[0])
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._resolution[1])
            self._cap.set(cv2.CAP_PROP_FPS, self._fps)

            self._initialized = True
            print(f"[Camera] Initialized: {self._resolution[0]}x{self._resolution[1]} @ {self._fps}fps")
            return True

        except ImportError:
            print("[Camera] ERROR: OpenCV not installed! pip install opencv-python")
            return False
        except Exception as e:
            print(f"[Camera] ERROR: {e}")
            return False

    def detect_objects(
        self,
        drone_altitude: float = 50.0,
        drone_heading: float = 0.0,
    ) -> List[TrackedObject]:
        """
        Capture a frame and detect objects.
        
        Args:
            drone_altitude: Current drone altitude (for position estimation).
            drone_heading: Current drone heading in degrees.
        
        Returns list of TrackedObjects with estimated positions.
        
        IMPORTANT: Positions are relative to the drone, estimated from
        pixel coordinates and altitude. Accuracy depends heavily on
        camera calibration and altitude accuracy.
        """
        if not self._initialized or not self._cap:
            return []

        try:
            import cv2
            import numpy as np

            ret, frame = self._cap.read()
            if not ret:
                return []

            self._frame_count += 1
            detections = []

            # ── Simple Color-Based Detection ──
            # In production: replace with YOLO/SSD on Jetson Nano
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

            # Detect vehicles (roughly: large blobs of certain colors)
            # This is a PLACEHOLDER — real detection needs ML
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            blurred = cv2.GaussianBlur(gray, (11, 11), 0)

            # Use edge detection + contours for general object detection
            edges = cv2.Canny(blurred, 50, 150)
            contours, _ = cv2.findContours(
                edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )

            for i, contour in enumerate(contours):
                area = cv2.contourArea(contour)

                # Filter by size (ignore tiny noise and huge background)
                if area < 500 or area > 50000:
                    continue

                # Get bounding rectangle
                x, y, w, h = cv2.boundingRect(contour)
                cx = x + w // 2
                cy = y + h // 2

                # Estimate position relative to drone
                # (very rough — needs proper camera calibration)
                fov_h = 62.2  # RPi Camera V2 horizontal FOV in degrees
                fov_v = 48.8

                angle_h = (cx - self._resolution[0] / 2) / self._resolution[0] * fov_h
                angle_v = (cy - self._resolution[1] / 2) / self._resolution[1] * fov_v

                # Project onto ground plane
                est_x = drone_altitude * math.tan(math.radians(angle_h))
                est_y = drone_altitude * math.tan(math.radians(angle_v))

                # Confidence based on contour area and aspect ratio
                aspect = w / max(h, 1)
                size_conf = min(1.0, area / 10000.0)
                aspect_conf = 1.0 if 0.3 < aspect < 3.0 else 0.3
                confidence = size_conf * aspect_conf * 0.7  # Camera-only = max 70% conf

                detections.append(TrackedObject(
                    id=f"cam_obj_{self._frame_count}_{i}",
                    type="unknown",  # Camera can't classify reliably
                    position=Position3D(est_x, est_y, 0.0),
                    velocity=Velocity3D(0.0, 0.0, 0.0),
                    confidence=round(confidence, 3),
                ))

                if len(detections) >= 10:  # Cap detections
                    break

            self._last_detections = detections
            return detections

        except Exception as e:
            print(f"[Camera] Detection error: {e}")
            return []

    def release(self) -> None:
        """Release camera resources."""
        if self._cap:
            self._cap.release()
            self._initialized = False
            print("[Camera] Released.")

    @property
    def is_healthy(self) -> bool:
        return self._initialized and self._cap is not None and self._cap.isOpened()
