"""
World model aggregator for the Certifiable Autonomous Drone System.

DESIGN RATIONALE:
  The world model combines data from the perception pipeline, drone
  state, and environment into a single WorldState snapshot. It also
  maintains a history ring buffer so downstream modules can detect
  trends (e.g., battery declining, object approaching).

INVARIANT:
  The WorldState produced here is IMMUTABLE. Once created, it cannot
  be modified — ensuring that the same snapshot is used by the LLM
  proposer, verifier, and safety shield within a single tick.
"""

from __future__ import annotations

from collections import deque
from typing import List, Optional

from . import config
from .models import (
    TrackedObject,
    DroneState,
    Environment,
    WorldState,
)


class WorldModelAggregator:
    """
    Aggregates perception + drone state + environment into WorldState.
    
    Maintains a history ring buffer for trend analysis.
    """

    def __init__(self, history_size: int = config.WORLD_STATE_HISTORY_SIZE):
        self._history: deque[WorldState] = deque(maxlen=history_size)
        self._current: Optional[WorldState] = None

    def update(
        self,
        perceived_objects: List[TrackedObject],
        drone_state: DroneState,
        environment: Environment,
        timestamp: float,
        tick: int,
    ) -> WorldState:
        """
        Create a new immutable WorldState snapshot.
        
        Args:
            perceived_objects: Objects from the perception pipeline.
            drone_state: Current drone state.
            environment: Current environmental conditions.
            timestamp: Simulation time in seconds.
            tick: Current tick number.
        
        Returns:
            Frozen WorldState snapshot.
        """
        state = WorldState(
            objects=tuple(perceived_objects),
            drone_state=drone_state,
            environment=environment,
            timestamp=timestamp,
            tick=tick,
        )

        self._current = state
        self._history.append(state)

        return state

    def get_current_state(self) -> Optional[WorldState]:
        """Get the most recent WorldState, or None if no updates yet."""
        return self._current

    def get_state_history(self, n: Optional[int] = None) -> List[WorldState]:
        """
        Get the last N WorldState snapshots.
        
        Args:
            n: Number of states to return. None = all available.
        
        Returns:
            List of WorldStates, oldest first.
        """
        if n is None:
            return list(self._history)
        return list(self._history)[-n:]

    def get_battery_trend(self, n: int = 10) -> Optional[float]:
        """
        Compute battery drain rate over the last N ticks.
        
        Returns:
            Average battery drain per tick, or None if insufficient data.
            Positive value means battery is draining.
        """
        history = self.get_state_history(n)
        if len(history) < 2:
            return None

        first = history[0].drone_state.battery
        last = history[-1].drone_state.battery
        ticks = len(history) - 1

        return (first - last) / ticks if ticks > 0 else 0.0

    def get_object_by_id(self, obj_id: str) -> Optional[TrackedObject]:
        """Look up an object by ID in the current state."""
        if self._current is None:
            return None
        for obj in self._current.objects:
            if obj.id == obj_id:
                return obj
        return None

    @property
    def history_length(self) -> int:
        """Number of states in the history buffer."""
        return len(self._history)
