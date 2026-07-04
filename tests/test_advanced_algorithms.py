import pytest
import math
from drone import config
from drone.models import (
    Position3D,
    Velocity3D,
    TrackedObject,
    DroneState,
    Environment,
    WorldState,
    Intent,
    IntentType,
    IntentConstraints,
    GeofenceStatus,
    ControlCommand,
    ActionType,
)
from drone.symbolic_verifier import SymbolicVerifier
from drone.control import DroneController


def _make_world_state(
    objects=(),
    drone_pos=Position3D(0, 0, 50),
    drone_vel=Velocity3D(),
    battery=80.0,
    geofence_status=GeofenceStatus.INSIDE,
    wind_speed=0.0,
    visibility=1.0,
    gps_health=1.0,
):
    return WorldState(
        objects=tuple(objects),
        drone_state=DroneState(
            position=drone_pos,
            velocity=drone_vel,
            altitude=drone_pos.z,
            battery=battery,
            geofence_status=geofence_status,
        ),
        environment=Environment(
            visibility=visibility,
            wind_speed=wind_speed,
            gps_health=gps_health,
        ),
        timestamp=0.0,
        tick=0,
    )


def _make_intent(
    intent_type=IntentType.TRACK,
    target_id="vehicle_1",
    max_altitude=120.0,
    min_battery_return=20.0,
    confidence=0.9,
    time_horizon=10.0,
):
    return Intent(
        intent_type=intent_type,
        target_id=target_id,
        constraints=IntentConstraints(
            avoid_types=("human",),
            max_altitude=max_altitude,
            min_battery_return=min_battery_return,
        ),
        time_horizon=time_horizon,
        confidence=confidence,
    )


class TestPredictiveTrajectoryReachability:
    """Tests for CONSTRAINT 7: Predictive trajectory verification."""

    def test_trajectory_detects_geofence_breach(self):
        verifier = SymbolicVerifier()
        # Drone starts at (400, 0, 50). Moving towards target at (510, 0, 50)
        # Cruise speed ~ 12 m/s. Over 10 seconds, drone will cross the 500m geofence bound.
        target = TrackedObject("vehicle_1", "vehicle", Position3D(510, 0, 50), Velocity3D(), 0.9)
        world = _make_world_state(objects=[target], drone_pos=Position3D(400, 0, 50))
        intent = _make_intent(target_id="vehicle_1", time_horizon=10.0)

        verdict = verifier.verify(intent, world)
        assert not verdict.allowed
        assert any("TRAJECTORY_GEOFENCE" in v for v in verdict.violations)

    def test_trajectory_detects_human_proximity(self):
        verifier = SymbolicVerifier()
        # Target at (100, 0, 50). Human stationary at (50, 0, 0).
        # Drone starts at (0, 0, 50). Its path to target (0 to 100) will cross (50, 0, 50).
        # Distance to human at t=4s will be ~ 0m horizontally (altitude is 50m, but we check 2D proximity!).
        target = TrackedObject("vehicle_1", "vehicle", Position3D(100, 0, 50), Velocity3D(), 0.9)
        human = TrackedObject("human_1", "human", Position3D(50, 0, 0), Velocity3D(), 0.9)
        world = _make_world_state(objects=[target, human], drone_pos=Position3D(0, 0, 50))
        intent = _make_intent(target_id="vehicle_1", time_horizon=10.0)

        verdict = verifier.verify(intent, world)
        assert not verdict.allowed
        assert any("TRAJECTORY_HUMAN_PROXIMITY" in v for v in verdict.violations)

    def test_trajectory_detects_other_drone_collision(self):
        verifier = SymbolicVerifier()
        # Target at (100, 0, 50). Other drone stationary at (60, 0, 50).
        # Drone flies straight towards (100, 0, 50), passing through (60, 0, 50).
        target = TrackedObject("vehicle_1", "vehicle", Position3D(100, 0, 50), Velocity3D(), 0.9)
        other_drone = TrackedObject("drone_2", "drone", Position3D(60, 0, 50), Velocity3D(), 0.9)
        world = _make_world_state(objects=[target, other_drone], drone_pos=Position3D(0, 0, 50))
        intent = _make_intent(target_id="vehicle_1", time_horizon=10.0)

        verdict = verifier.verify(intent, world)
        assert not verdict.allowed
        assert any("TRAJECTORY_COLLISION_RISK" in v for v in verdict.violations)

    def test_trajectory_allows_safe_path(self):
        verifier = SymbolicVerifier()
        target = TrackedObject("vehicle_1", "vehicle", Position3D(30, 0, 50), Velocity3D(), 0.9)
        # Target is close, all clear
        world = _make_world_state(objects=[target], drone_pos=Position3D(0, 0, 50))
        intent = _make_intent(target_id="vehicle_1", time_horizon=5.0)

        verdict = verifier.verify(intent, world)
        assert verdict.allowed


class TestAPFObstacleAvoidance:
    """Tests for Artificial Potential Field collision avoidance."""

    def test_apf_steers_around_human(self):
        controller = DroneController()
        # Drone at (0, 0, 50). Target at (100, 0, 50).
        # Human is at (10, 0, 50), directly in front of the drone.
        # Direct tracking would set velocity purely along X: (vx > 0, vy = 0).
        # With APF, the human should push the drone away along Y, resulting in a non-zero vy.
        target_obj = TrackedObject("v1", "vehicle", Position3D(100, 0, 50), Velocity3D(), 0.9)
        human = TrackedObject("h1", "human", Position3D(10, 0, 50), Velocity3D(), 0.9)
        
        world = _make_world_state(objects=[target_obj, human], drone_pos=Position3D(0, 0, 50))
        command = ControlCommand(ActionType.TRACK, target_position=Position3D(100, 0, 50), max_speed=5.0, rationale="target=v1")
        
        cmd = controller.execute(command, world.drone_state, world)
        
        # Calculate commanded velocity from the virtual target
        dt = config.DT
        vx = (cmd.target_position.x - world.drone_state.position.x) / dt
        vy = (cmd.target_position.y - world.drone_state.position.y) / dt
        
        # Without obstacle, vy would be 0. With APF, vy should be non-zero due to repulsion.
        assert abs(vy) > 0.001
        # The drone should still move forward overall (vx > 0)
        assert vx > 0.0


class TestWindObserver:
    """Tests for Wind Observer estimation and compensation."""

    def test_estimates_constant_wind(self):
        controller = DroneController()
        
        # Command drone to move at (5, 0, 0).
        # Wind is blowing at (+3, 0, 0) m/s in simulation.
        # Position updates:
        # Tick 1: Drone command (5, 0, 0). Actual position moves by (8, 0, 0).
        # Tick 2: Drone command (5, 0, 0). Actual position moves by (8, 0, 0).
        # Command drone to move towards target at (2.0, 0, 50).
        # Initial velocity set to (3.0, 0, 0) to avoid acceleration limiting.
        pos_0 = Position3D(0, 0, 50)
        state_0 = DroneState(
            position=pos_0,
            velocity=Velocity3D(3.0, 0, 0),
            altitude=50.0,
            battery=80.0,
            geofence_status=GeofenceStatus.INSIDE,
        )
        world_0 = _make_world_state(drone_pos=pos_0, drone_vel=Velocity3D(3.0, 0, 0))
        command = ControlCommand(
            ActionType.TRACK,
            target_position=Position3D(2.0, 0, 50),
            max_speed=5.0,
            rationale="target=v1",
        )
        
        # Tick 1
        cmd_1 = controller.execute(command, state_0, world_0)
        
        # Simulate tick 1 execution with +3m/s wind drift
        dt = config.DT
        vx_cmd = (cmd_1.target_position.x - pos_0.x) / dt
        
        # Actual next position contains wind drift: (vx_cmd + 3.0) * dt
        pos_1 = Position3D(pos_0.x + (vx_cmd + 3.0) * dt, pos_0.y, pos_0.z)
        state_1 = DroneState(
            position=pos_1,
            velocity=Velocity3D(vx_cmd + 3.0, 0, 0),
            altitude=50.0,
            battery=80.0,
            geofence_status=GeofenceStatus.INSIDE,
        )
        world_1 = _make_world_state(drone_pos=pos_1, drone_vel=Velocity3D(vx_cmd + 3.0, 0, 0))
        
        # Tick 2
        cmd_2 = controller.execute(command, state_1, world_1)
        
        # Observer should start estimating positive wind in X
        assert controller._wind_est_x > 0.1
        
        vx_cmd_2 = (cmd_2.target_position.x - pos_1.x) / dt
        
        # Command should have been reduced in X due to wind estimation compensation
        assert vx_cmd_2 < vx_cmd
