"""Fail-closed session state machine with atomic emergency-stop latch."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import threading
import time

from harness.types import SessionState


@dataclass(frozen=True)
class StateTransition:
    """Immutable audit entry recorded for every FSM state change or latch event."""

    from_state: SessionState
    to_state: SessionState
    reason: str
    timestamp: float
    estop_latched: bool


_ACTIVE_STATES: frozenset[SessionState] = frozenset(
    {
        SessionState.Armed,
        SessionState.Firing,
    }
)

_ALLOWED_TRANSITIONS: dict[SessionState, frozenset[SessionState]] = {
    SessionState.Idle: frozenset(
        {
            SessionState.Finding,
            SessionState.Disarmed,
            SessionState.Refused,
        }
    ),
    SessionState.Finding: frozenset(
        {
            SessionState.ProofShot,
            SessionState.Idle,
            SessionState.Disarmed,
            SessionState.Refused,
        }
    ),
    SessionState.ProofShot: frozenset(
        {
            SessionState.Verifying,
            SessionState.Finding,
            SessionState.Idle,
            SessionState.Disarmed,
            SessionState.Refused,
        }
    ),
    SessionState.Verifying: frozenset(
        {
            SessionState.Armed,
            SessionState.Finding,
            SessionState.Idle,
            SessionState.Disarmed,
            SessionState.Refused,
        }
    ),
    SessionState.Armed: frozenset(
        {
            SessionState.Firing,
            SessionState.Verifying,
            SessionState.Idle,
            SessionState.Disarmed,
            SessionState.Refused,
        }
    ),
    SessionState.Firing: frozenset(
        {
            SessionState.Armed,
            SessionState.Verifying,
            SessionState.Idle,
            SessionState.Disarmed,
            SessionState.Refused,
        }
    ),
    SessionState.Disarmed: frozenset(
        {
            SessionState.Idle,
            SessionState.Finding,
            SessionState.Refused,
        }
    ),
    SessionState.Refused: frozenset(
        {
            SessionState.Idle,
            SessionState.Disarmed,
        }
    ),
}


class JoeFishSessionFsm:
    """Thread-safe, fail-closed session FSM with bounded history and Esc E-stop latch.

    When the atomic ``threading.Event`` emergency-stop latch is set, transitions into
    ``SessionState.Armed`` or ``SessionState.Firing`` are strictly blocked until the
    latch is explicitly cleared.
    """

    def __init__(self, initial_state: SessionState = SessionState.Idle) -> None:
        if initial_state in _ACTIVE_STATES:
            raise ValueError(
                f"Session FSM cannot initialize directly in active state: {initial_state.value}"
            )
        self._lock = threading.RLock()
        self._state: SessionState = initial_state
        self._estop_event = threading.Event()
        self.history: deque[StateTransition] = deque(maxlen=1000)

    @property
    def state(self) -> SessionState:
        """Current session state (returns Disarmed immediately if E-stop is latched in active state)."""
        with self._lock:
            if self._estop_event.is_set() and self._state in _ACTIVE_STATES:
                self._state = SessionState.Disarmed
            return self._state

    @property
    def estop_event(self) -> threading.Event:
        """Atomic emergency-stop latch event."""
        return self._estop_event

    @property
    def is_estop_latched(self) -> bool:
        """Return True if the emergency-stop latch is currently engaged."""
        return self._estop_event.is_set()

    @property
    def is_armed(self) -> bool:
        """Return True only if state is Armed/Firing and E-stop is NOT latched."""
        if self._estop_event.is_set():
            return False
        with self._lock:
            return not self._estop_event.is_set() and self._state in _ACTIVE_STATES

    @property
    def is_firing_allowed(self) -> bool:
        """Return True only if state is Firing and E-stop is NOT latched."""
        if self._estop_event.is_set():
            return False
        with self._lock:
            return not self._estop_event.is_set() and self._state == SessionState.Firing

    def can_transition(self, target: SessionState) -> bool:
        """Check whether transitioning to target is currently permitted."""
        with self._lock:
            if target in _ACTIVE_STATES and self._estop_event.is_set():
                return False
            return target in _ALLOWED_TRANSITIONS.get(self._state, frozenset())

    def transition(self, target: SessionState, reason: str = "") -> bool:
        """Attempt to transition to target state.

        Returns True on success, False if blocked by the E-stop latch or disallowed by the FSM graph.
        """
        with self._lock:
            if target in _ACTIVE_STATES and self._estop_event.is_set():
                return False

            if target not in _ALLOWED_TRANSITIONS.get(self._state, frozenset()):
                return False

            prev = self._state
            self._state = target
            self.history.append(
                StateTransition(
                    from_state=prev,
                    to_state=target,
                    reason=reason,
                    timestamp=time.monotonic(),
                    estop_latched=self._estop_event.is_set(),
                )
            )
            return True

    def trigger_emergency_stop(self, reason: str = "Esc emergency stop") -> None:
        """Atomically latch the E-stop event and force the session into Disarmed."""
        # Set the atomic event immediately so concurrent worker threads see it without waiting on lock.
        self._estop_event.set()
        with self._lock:
            prev = self._state
            self._state = SessionState.Disarmed
            self.history.append(
                StateTransition(
                    from_state=prev,
                    to_state=SessionState.Disarmed,
                    reason=reason,
                    timestamp=time.monotonic(),
                    estop_latched=True,
                )
            )

    # Convenience alias for callers expecting emergency_stop()
    emergency_stop = trigger_emergency_stop

    def clear_emergency_stop(self, reason: str = "Emergency stop cleared") -> None:
        """Clear the E-stop latch while keeping the session safely Disarmed/non-active."""
        with self._lock:
            self._estop_event.clear()
            prev = self._state
            if prev in _ACTIVE_STATES:
                self._state = SessionState.Disarmed
            self.history.append(
                StateTransition(
                    from_state=prev,
                    to_state=self._state,
                    reason=reason,
                    timestamp=time.monotonic(),
                    estop_latched=False,
                )
            )

    def disarm(self, reason: str = "Disarmed") -> bool:
        """Transition into Disarmed without latching E-stop."""
        with self._lock:
            prev = self._state
            self._state = SessionState.Disarmed
            self.history.append(
                StateTransition(
                    from_state=prev,
                    to_state=SessionState.Disarmed,
                    reason=reason,
                    timestamp=time.monotonic(),
                    estop_latched=self._estop_event.is_set(),
                )
            )
            return True

    def refuse(self, reason: str = "Safety refusal") -> bool:
        """Fail-closed transition into Refused from any state."""
        with self._lock:
            prev = self._state
            self._state = SessionState.Refused
            self.history.append(
                StateTransition(
                    from_state=prev,
                    to_state=SessionState.Refused,
                    reason=reason,
                    timestamp=time.monotonic(),
                    estop_latched=self._estop_event.is_set(),
                )
            )
            return True

    def reset(self, reason: str = "Reset to Idle") -> bool:
        """Transition back to Idle (does not clear an active E-stop latch)."""
        with self._lock:
            prev = self._state
            self._state = SessionState.Idle
            self.history.append(
                StateTransition(
                    from_state=prev,
                    to_state=SessionState.Idle,
                    reason=reason,
                    timestamp=time.monotonic(),
                    estop_latched=self._estop_event.is_set(),
                )
            )
            return True

    def get_history(self) -> list[StateTransition]:
        """Return a thread-safe snapshot of recorded transitions."""
        with self._lock:
            return list(self.history)
