"""Leaky bucket accumulator for prolonged disengagement and fatigue detection."""

import time
from typing import Callable, List, Optional

from cognitrack.data_models import (
    CognitiveState,
    CognitiveStateResult,
    NormalizedFrameFeatures,
    WindowFeatures,
)


class DisengagementInterceptor:
    def __init__(
        self,
        threshold_seconds: float = 90.0,
        fill_rate: float = 1.0,
        leak_rate: float = 0.25,
        on_disengagement_triggered: Optional[Callable[[float, List[str]], None]] = None,
    ) -> None:
        self.threshold_seconds = threshold_seconds
        self.fill_rate = fill_rate
        self.leak_rate = leak_rate
        self.on_disengagement_triggered = on_disengagement_triggered

        self.is_active: bool = True
        self.is_triggered: bool = False
        self.accumulated_boredom_sec: float = 0.0
        self.last_update_time: Optional[float] = None
        self.snooze_until: float = 0.0
        self.recent_triggers: List[str] = []

    @property
    def continuous_duration_sec(self) -> float:
        return self.accumulated_boredom_sec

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
            self.accumulated_boredom_sec = 0.0
            self.last_update_time = now
            return False

        if self.last_update_time is None:
            dt = 0.05
        else:
            dt = max(0.001, min(2.0, now - self.last_update_time))
        self.last_update_time = now

        is_note_taking = norm.is_note_taking or (window.note_taking_ratio >= 0.35 and window.yawn_count == 0 and window.perclos < 0.12)

        is_disengaged = not is_note_taking and (
            state_result.state == CognitiveState.BOREDOM_DISTRACTION
            or window.perclos >= 0.14
            or (norm.is_looking_away and window.off_screen_gaze_ratio >= 0.40)
            or window.yawn_count >= 2
        )

        if is_disengaged:
            self.accumulated_boredom_sec = min(
                self.threshold_seconds + 5.0,
                self.accumulated_boredom_sec + (self.fill_rate * dt),
            )

            if state_result.triggers:
                self.recent_triggers = list(state_result.triggers)
            elif not self.recent_triggers:
                self.recent_triggers = ["Mirada desviada, bostezos o signos de fatiga/somnolencia."]

            if self.accumulated_boredom_sec >= self.threshold_seconds and not self.is_triggered:
                self.is_triggered = True
                if self.on_disengagement_triggered is not None:
                    self.on_disengagement_triggered(self.accumulated_boredom_sec, self.recent_triggers)
                return True
        else:
            self.accumulated_boredom_sec = max(
                0.0,
                self.accumulated_boredom_sec - (self.leak_rate * dt),
            )
            if self.accumulated_boredom_sec <= (self.threshold_seconds * 0.65):
                self.is_triggered = False

        return False

    def get_progress_ratio(self) -> float:
        if self.threshold_seconds <= 0:
            return 0.0
        return min(1.0, self.accumulated_boredom_sec / self.threshold_seconds)

    def snooze(self, duration_seconds: float = 300.0) -> None:
        self.snooze_until = time.time() + duration_seconds
        self.reset()

    def reset(self) -> None:
        self.accumulated_boredom_sec = 0.0
        self.last_update_time = None
        self.is_triggered = False
        self.recent_triggers.clear()
