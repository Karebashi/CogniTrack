"""Temporal aggregation engine using sliding windows and event state machines.
Calculates blink rate (BPM), PERCLOS, yawn counts, AU4 tension, and head pose dynamics.
"""

from collections import deque
from typing import Deque, List, Optional, Tuple
import numpy as np

from cognitrack.config import DEFAULT_WINDOW_DURATION_SEC
from cognitrack.data_models import (
    NormalizedFrameFeatures,
    RawFrameFeatures,
    WindowFeatures,
)


class TemporalAggregator:
    """Aggregates frame-by-frame telemetry over a sliding temporal window (e.g. 15-30s)."""

    def __init__(self, window_duration_sec: float = DEFAULT_WINDOW_DURATION_SEC) -> None:
        self.window_duration_sec = window_duration_sec

        # Circular buffer storing (timestamp, RawFrameFeatures, NormalizedFrameFeatures)
        self._history: Deque[Tuple[float, RawFrameFeatures, NormalizedFrameFeatures]] = deque()

        # Blink state machine
        self._eye_closed_start_time: Optional[float] = None
        self._recent_blinks: Deque[Tuple[float, float]] = deque()  # (end_timestamp, duration_ms)

        # Yawn state machine
        self._mouth_open_start_time: Optional[float] = None
        self._recent_yawns: Deque[Tuple[float, float]] = deque()   # (end_timestamp, duration_sec)

    def add_frame(
        self, raw: RawFrameFeatures, norm: NormalizedFrameFeatures
    ) -> None:
        """Appends new frame measurements and updates event state machines."""
        now = raw.timestamp
        self._history.append((now, raw, norm))

        # ----------------------------------------------------------------------
        # 1. Blink State Machine
        # ----------------------------------------------------------------------
        if raw.face_detected:
            if norm.is_eye_closed:
                if self._eye_closed_start_time is None:
                    self._eye_closed_start_time = now
            else:
                if self._eye_closed_start_time is not None:
                    duration_ms = (now - self._eye_closed_start_time) * 1000.0
                    # Standard physiological blinks last between 50ms and 600ms
                    if 50.0 <= duration_ms <= 800.0:
                        self._recent_blinks.append((now, duration_ms))
                    self._eye_closed_start_time = None
        else:
            self._eye_closed_start_time = None

        # ----------------------------------------------------------------------
        # 2. Yawn State Machine
        # ----------------------------------------------------------------------
        if raw.face_detected:
            if norm.is_mouth_open:
                if self._mouth_open_start_time is None:
                    self._mouth_open_start_time = now
            else:
                if self._mouth_open_start_time is not None:
                    duration_sec = now - self._mouth_open_start_time
                    # A legitimate yawn lasts at least 1.0s up to 6.0s
                    if 1.0 <= duration_sec <= 7.0:
                        self._recent_yawns.append((now, duration_sec))
                    self._mouth_open_start_time = None
        else:
            self._mouth_open_start_time = None

        # ----------------------------------------------------------------------
        # 3. Purge data older than current window
        # ----------------------------------------------------------------------
        cutoff_time = now - self.window_duration_sec
        while self._history and self._history[0][0] < cutoff_time:
            self._history.popleft()

        while self._recent_blinks and self._recent_blinks[0][0] < cutoff_time:
            self._recent_blinks.popleft()

        while self._recent_yawns and self._recent_yawns[0][0] < cutoff_time:
            self._recent_yawns.popleft()

    def get_window_features(self) -> WindowFeatures:
        """Computes statistical aggregations and event frequencies over the sliding window."""
        if not self._history:
            return WindowFeatures(window_duration_sec=self.window_duration_sec)

        samples_count = len(self._history)
        earliest_time = self._history[0][0]
        latest_time = self._history[-1][0]
        actual_duration = max(latest_time - earliest_time, 1.0)
        window_minutes = actual_duration / 60.0

        # --- Blink metrics ---
        blink_count = len(self._recent_blinks)
        blink_rate_bpm = float(blink_count / max(window_minutes, 1e-4))
        blink_durations = [b[1] for b in self._recent_blinks]
        mean_blink_dur_ms = float(np.mean(blink_durations)) if blink_durations else 150.0

        # --- PERCLOS (% frames with eyes closed) ---
        closed_frames = sum(1 for _, _, norm in self._history if norm.is_eye_closed)
        perclos = float(closed_frames / samples_count)

        # --- Yawn metrics ---
        yawn_count = len(self._recent_yawns)
        yawn_freq_ypm = float(yawn_count / max(window_minutes, 1e-4))

        # --- AU4 Brow Tension ratio ---
        furrowed_frames = sum(1 for _, _, norm in self._history if norm.is_brow_furrowed)
        au4_tension_ratio = float(furrowed_frames / samples_count)

        # --- Head Pose Dynamics & Off-screen Gaze ---
        yaws = [raw.head_pose.yaw for _, raw, _ in self._history if raw.face_detected]
        pitches = [raw.head_pose.pitch for _, raw, _ in self._history if raw.face_detected]
        rolls = [raw.head_pose.roll for _, raw, _ in self._history if raw.face_detected]
        pitch_deltas = [norm.pitch_delta for _, _, norm in self._history]
        looking_away_count = sum(1 for _, _, norm in self._history if norm.is_looking_away)

        head_yaw_std = float(np.std(yaws)) if len(yaws) > 1 else 0.0
        head_pitch_std = float(np.std(pitches)) if len(pitches) > 1 else 0.0
        head_roll_std = float(np.std(rolls)) if len(rolls) > 1 else 0.0
        mean_pitch_delta = float(np.mean(pitch_deltas)) if pitch_deltas else 0.0
        off_screen_gaze_ratio = float(looking_away_count / samples_count)

        return WindowFeatures(
            window_duration_sec=self.window_duration_sec,
            samples_count=samples_count,
            blink_rate_bpm=blink_rate_bpm,
            mean_blink_duration_ms=mean_blink_dur_ms,
            perclos=perclos,
            yawn_count=yawn_count,
            yawn_frequency_ypm=yawn_freq_ypm,
            au4_tension_ratio=au4_tension_ratio,
            head_yaw_std=head_yaw_std,
            head_pitch_std=head_pitch_std,
            head_roll_std=head_roll_std,
            off_screen_gaze_ratio=off_screen_gaze_ratio,
            mean_pitch_delta=mean_pitch_delta,
        )

    def reset(self) -> None:
        """Clear all buffers and history."""
        self._history.clear()
        self._recent_blinks.clear()
        self._recent_yawns.clear()
        self._eye_closed_start_time = None
        self._mouth_open_start_time = None
