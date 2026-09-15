"""Cognitive Overload Interceptor for CogniTrack.
Uses a robust Leaky Bucket Accumulator to monitor sustained cognitive overload
and brow tension (AU4) over a continuous period (e.g. 120 seconds).
Prevents abrupt counter resets caused by transient state fluctuations / false negatives.
"""

import time
from typing import Callable, List, Optional

from cognitrack.data_models import (
    CognitiveState,
    CognitiveStateResult,
    NormalizedFrameFeatures,
    WindowFeatures,
)


class OverloadInterceptor:
    """Leaky Bucket accumulator for detecting sustained cognitive overload and triggering auto-pauses."""

    def __init__(
        self,
        threshold_seconds: float = 120.0,
        fill_rate: float = 1.0,
        leak_rate: float = 0.25,
        on_overload_triggered: Optional[Callable[[float, List[str]], None]] = None,
    ) -> None:
        """
        Args:
            threshold_seconds: Accumulated overload capacity required to trigger auto-pause (default: 120s / 2 min).
            fill_rate: Rate (sec/sec) at which tension accumulates during overload frames (default: 1.0).
            leak_rate: Rate (sec/sec) at which accumulated tension decays during relaxed frames (default: 0.25).
                       A 0.25 leak rate means 4 seconds of calm are required to drain 1 second of strain.
            on_overload_triggered: Callback hook invoked when accumulated overload threshold is reached.
        """
        self.threshold_seconds = threshold_seconds
        self.fill_rate = fill_rate
        self.leak_rate = leak_rate
        self.on_overload_triggered = on_overload_triggered

        self.is_active: bool = True
        self.is_triggered: bool = False
        self.accumulated_overload_sec: float = 0.0
        self.last_update_time: Optional[float] = None
        self.snooze_until: float = 0.0
        self.recent_triggers: List[str] = []

    @property
    def continuous_duration_sec(self) -> float:
        """Backward-compatible property returning current accumulated overload seconds."""
        return self.accumulated_overload_sec

    def update(
        self,
        state_result: CognitiveStateResult,
        norm: NormalizedFrameFeatures,
        window: WindowFeatures,
        timestamp: Optional[float] = None,
    ) -> bool:
        """Processes current frame evidence and updates Leaky Bucket integrator.

        Returns:
            True if the accumulated overload threshold was just breached (triggering auto-pause).
        """
        if not self.is_active:
            return False

        now = timestamp if timestamp is not None else time.time()

        # Check if currently in snooze period after a previous break
        if now < self.snooze_until:
            self.accumulated_overload_sec = 0.0
            self.last_update_time = now
            return False

        # Calculate time delta since last update
        if self.last_update_time is None:
            dt = 0.05
        else:
            dt = max(0.001, min(2.0, now - self.last_update_time))
        self.last_update_time = now

        # Evaluate if current frame exhibits cognitive overload evidence:
        # 1. State is COGNITIVE_OVERLOAD, OR
        # 2. Strong brow tension (AU4) combined with altered blink rate / high strain
        is_overload = (
            state_result.state == CognitiveState.COGNITIVE_OVERLOAD
            or (norm.is_brow_furrowed and (window.blink_rate_bpm > 32.0 or window.blink_rate_bpm < 7.0))
            or (window.au4_tension_ratio >= 0.35 and window.samples_count >= 25)
        )

        if is_overload:
            # Accumulate tension into bucket
            self.accumulated_overload_sec = min(
                self.threshold_seconds + 5.0,
                self.accumulated_overload_sec + (self.fill_rate * dt),
            )

            if state_result.triggers:
                self.recent_triggers = list(state_result.triggers)
            elif not self.recent_triggers:
                self.recent_triggers = ["Tensión continua en entrecejo (AU4) y esfuerzo cognitivo sostenido."]

            # Check if threshold reached
            if self.accumulated_overload_sec >= self.threshold_seconds and not self.is_triggered:
                self.is_triggered = True
                if self.on_overload_triggered is not None:
                    self.on_overload_triggered(self.accumulated_overload_sec, self.recent_triggers)
                return True
        else:
            # Drain bucket gradually (Leaky Bucket decay: does NOT reset to 0 abruptly)
            self.accumulated_overload_sec = max(
                0.0,
                self.accumulated_overload_sec - (self.leak_rate * dt),
            )
            # Re-arm trigger if bucket drains significantly below threshold
            if self.accumulated_overload_sec <= (self.threshold_seconds * 0.70):
                self.is_triggered = False

        return False

    def get_progress_ratio(self) -> float:
        """Returns progress towards the overload trigger threshold (0.0 to 1.0)."""
        if self.threshold_seconds <= 0:
            return 0.0
        return min(1.0, self.accumulated_overload_sec / self.threshold_seconds)

    def snooze(self, duration_seconds: float = 300.0) -> None:
        """Snoozes overload alerts for a period after user accepts or dismisses guidance."""
        self.snooze_until = time.time() + duration_seconds
        self.reset()

    def reset(self) -> None:
        """Resets accumulation bucket."""
        self.accumulated_overload_sec = 0.0
        self.last_update_time = None
        self.is_triggered = False
        self.recent_triggers.clear()
