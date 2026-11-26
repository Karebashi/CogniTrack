"""Leaky bucket accumulator for sustained cognitive overload detection."""

import time
from typing import Callable, List, Optional

from cognitrack.data_models import (
    CognitiveState,
    CognitiveStateResult,
    NormalizedFrameFeatures,
    WindowFeatures,
)


class OverloadInterceptor:
    def __init__(
        self,
        threshold_seconds: float = 120.0,
        fill_rate: float = 1.0,
        leak_rate: float = 0.25,
        on_overload_triggered: Optional[Callable[[float, List[str]], None]] = None,
    ) -> None:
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
        return self.accumulated_overload_sec

    def update(
        self,
        state_result: CognitiveStateResult,
        norm: NormalizedFrameFeatures,
        window: WindowFeatures,
        timestamp: Optional[float] = None,
    ) -> bool:
        if not self.is_active:
            return False

        now = timestamp if timestamp is not None else time.time()

        if now < self.snooze_until:
            self.accumulated_overload_sec = 0.0
            self.last_update_time = now
            return False

        if self.last_update_time is None:
            dt = 0.05
        else:
            dt = max(0.001, min(2.0, now - self.last_update_time))
        self.last_update_time = now

        is_overload = (
            state_result.state == CognitiveState.COGNITIVE_OVERLOAD
            or (norm.is_brow_furrowed and (window.blink_rate_bpm > 32.0 or window.blink_rate_bpm < 7.0))
            or (window.au4_tension_ratio >= 0.35 and window.samples_count >= 25)
        )

        if is_overload:
            self.accumulated_overload_sec = min(
                self.threshold_seconds + 5.0,
                self.accumulated_overload_sec + (self.fill_rate * dt),
            )

            if state_result.triggers:
                self.recent_triggers = list(state_result.triggers)
            elif not self.recent_triggers:
                self.recent_triggers = ["Tensión continua en entrecejo (AU4) y esfuerzo cognitivo sostenido."]

            if self.accumulated_overload_sec >= self.threshold_seconds and not self.is_triggered:
                self.is_triggered = True
                if self.on_overload_triggered is not None:
                    self.on_overload_triggered(self.accumulated_overload_sec, self.recent_triggers)
                return True
        else:
            self.accumulated_overload_sec = max(
                0.0,
                self.accumulated_overload_sec - (self.leak_rate * dt),
            )
            if self.accumulated_overload_sec <= (self.threshold_seconds * 0.70):
                self.is_triggered = False

        return False

    def get_progress_ratio(self) -> float:
        if self.threshold_seconds <= 0:
            return 0.0
        return min(1.0, self.accumulated_overload_sec / self.threshold_seconds)

    def snooze(self, duration_seconds: float = 300.0) -> None:
        self.snooze_until = time.time() + duration_seconds
        self.reset()

    def reset(self) -> None:
        self.accumulated_overload_sec = 0.0
        self.last_update_time = None
        self.is_triggered = False
        self.recent_triggers.clear()
