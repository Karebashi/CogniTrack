"""Individual baseline calibration using median/MAD estimators and slow drift adaptation."""

from typing import List, Optional, Tuple
import numpy as np

from cognitrack.config import (
    AU4_FURROW_Z_THRESHOLD,
    DEFAULT_CALIBRATION_DURATION_SEC,
    EAR_BLINK_THRESHOLD,
    HEAD_PITCH_DOWN_THRESHOLD,
    HEAD_PITCH_UP_THRESHOLD,
    HEAD_YAW_OFFSCREEN_THRESHOLD,
    MAR_YAWN_THRESHOLD,
)
from cognitrack.data_models import (
    BaselineProfile,
    NormalizedFrameFeatures,
    RawFrameFeatures,
)


class BaselineCalibrator:
    # Variance floors avoid zero-division and hypersensitive z-scores on static frames
    EAR_MIN_STD: float = 0.015
    MAR_MIN_STD: float = 0.020
    AU4_MIN_STD: float = 0.015
    POSE_MIN_STD: float = 1.50

    def __init__(self, target_duration_sec: float = DEFAULT_CALIBRATION_DURATION_SEC) -> None:
        self.target_duration_sec = target_duration_sec
        self.baseline = BaselineProfile()
        self.is_calibrating: bool = False
        self.is_calibrated: bool = False

        self._samples: List[RawFrameFeatures] = []
        self._total_raw_frames: int = 0
        self._start_time: Optional[float] = None
        self._last_time: Optional[float] = None

    def start(self) -> None:
        self._samples.clear()
        self._total_raw_frames = 0
        self._start_time = None
        self._last_time = None
        self.is_calibrating = True
        self.is_calibrated = False
        self.baseline = BaselineProfile()

    @property
    def progress(self) -> float:
        if not self.is_calibrating or self._start_time is None:
            return 1.0 if self.is_calibrated else 0.0
        elapsed = self.elapsed_sec
        return float(min(1.0, elapsed / max(self.target_duration_sec, 0.1)))

    @property
    def elapsed_sec(self) -> float:
        if self._start_time is None or self._last_time is None:
            return 0.0
        return max(0.0, self._last_time - self._start_time)

    def update(self, raw_features: RawFrameFeatures) -> bool:
        if not self.is_calibrating or not raw_features.face_detected:
            return self.is_calibrated

        now = raw_features.timestamp
        if self._start_time is None:
            self._start_time = now
        self._last_time = now
        self._total_raw_frames += 1

        # Reject blinks, yawns, and large head turns from resting baseline
        is_clean_frame = (
            raw_features.ear_avg >= 0.16
            and raw_features.mar <= 0.40
            and abs(raw_features.head_pose.yaw) <= 25.0
            and abs(raw_features.head_pose.pitch) <= 22.0
            and raw_features.au4_ratio > 0.05
        )

        if is_clean_frame:
            self._samples.append(raw_features)

        if self.elapsed_sec >= self.target_duration_sec and len(self._samples) >= 15:
            self._compute_baseline()
            return True

        return False

    @staticmethod
    def _robust_location_scale(data: np.ndarray, min_scale: float) -> Tuple[float, float]:
        if len(data) == 0:
            return 0.0, min_scale
        med = float(np.median(data))
        mad = float(np.median(np.abs(data - med)))
        # 1.4826 scales MAD to match normal standard deviation
        scale = max(float(1.4826 * mad), min_scale)
        return med, scale

    def _compute_baseline(self) -> None:
        if not self._samples:
            return

        ears = np.array([s.ear_avg for s in self._samples], dtype=np.float64)
        mars = np.array([s.mar for s in self._samples], dtype=np.float64)
        au4s = np.array([s.au4_ratio for s in self._samples], dtype=np.float64)
        pitches = np.array([s.head_pose.pitch for s in self._samples], dtype=np.float64)
        yaws = np.array([s.head_pose.yaw for s in self._samples], dtype=np.float64)
        rolls = np.array([s.head_pose.roll for s in self._samples], dtype=np.float64)

        ear_med, ear_scale = self._robust_location_scale(ears, self.EAR_MIN_STD)
        mar_med, mar_scale = self._robust_location_scale(mars, self.MAR_MIN_STD)
        au4_med, au4_scale = self._robust_location_scale(au4s, self.AU4_MIN_STD)
        pitch_med, pitch_scale = self._robust_location_scale(pitches, self.POSE_MIN_STD)
        yaw_med, yaw_scale = self._robust_location_scale(yaws, self.POSE_MIN_STD)
        roll_med, roll_scale = self._robust_location_scale(rolls, self.POSE_MIN_STD)

        clean_ratio = len(self._samples) / max(self._total_raw_frames, 1)
        pose_stability = max(0.0, 1.0 - (float(np.std(yaws)) + float(np.std(pitches))) / 20.0)
        quality = float(np.clip((0.60 * clean_ratio + 0.40 * pose_stability) * 100.0, 75.0, 100.0))

        self.baseline = BaselineProfile(
            is_valid=True,
            ear_mean=ear_med,
            ear_std=ear_scale,
            mar_mean=mar_med,
            mar_std=mar_scale,
            au4_mean=au4_med,
            au4_std=au4_scale,
            pitch_mean=pitch_med,
            pitch_std=pitch_scale,
            yaw_mean=yaw_med,
            yaw_std=yaw_scale,
            roll_mean=roll_med,
            roll_std=roll_scale,
            samples_count=len(self._samples),
            duration_sec=self.elapsed_sec,
            quality_score=round(quality, 1),
        )

        self.is_calibrating = False
        self.is_calibrated = True

    def adapt_drift(self, raw_features: RawFrameFeatures, drift_alpha: float = 0.0005) -> None:
        if not self.is_calibrated or not raw_features.face_detected:
            return

        base = self.baseline
        if (
            raw_features.ear_avg >= base.ear_mean * 0.85
            and raw_features.mar <= base.mar_mean * 1.5
            and abs(raw_features.head_pose.yaw - base.yaw_mean) <= 15.0
            and abs(raw_features.head_pose.pitch - base.pitch_mean) <= 15.0
        ):
            base.ear_mean = float((1.0 - drift_alpha) * base.ear_mean + drift_alpha * raw_features.ear_avg)
            base.au4_mean = float((1.0 - drift_alpha) * base.au4_mean + drift_alpha * raw_features.au4_ratio)
            base.pitch_mean = float((1.0 - drift_alpha) * base.pitch_mean + drift_alpha * raw_features.head_pose.pitch)
            base.yaw_mean = float((1.0 - drift_alpha) * base.yaw_mean + drift_alpha * raw_features.head_pose.yaw)
            base.roll_mean = float((1.0 - drift_alpha) * base.roll_mean + drift_alpha * raw_features.head_pose.roll)

    def normalize(self, raw_features: RawFrameFeatures) -> NormalizedFrameFeatures:
        if not raw_features.face_detected:
            return NormalizedFrameFeatures(timestamp=raw_features.timestamp)

        base = self.baseline
        ear_std = base.ear_std if base.is_valid else self.EAR_MIN_STD
        ear_mean = base.ear_mean if base.is_valid else 0.28
        mar_std = base.mar_std if base.is_valid else self.MAR_MIN_STD
        mar_mean = base.mar_mean if base.is_valid else 0.15
        au4_std = base.au4_std if base.is_valid else self.AU4_MIN_STD
        au4_mean = base.au4_mean if base.is_valid else 0.25

        ear_z = float((raw_features.ear_avg - ear_mean) / ear_std)
        mar_z = float((raw_features.mar - mar_mean) / mar_std)
        au4_z = float((raw_features.au4_ratio - au4_mean) / au4_std)

        if base.is_valid:
            pitch_mean = base.pitch_mean
            yaw_mean = base.yaw_mean
            roll_mean = base.roll_mean
        elif len(self._samples) > 2:
            pitch_mean = float(np.median([s.head_pose.pitch for s in self._samples]))
            yaw_mean = float(np.median([s.head_pose.yaw for s in self._samples]))
            roll_mean = float(np.median([s.head_pose.roll for s in self._samples]))
        else:
            pitch_mean = raw_features.head_pose.pitch
            yaw_mean = raw_features.head_pose.yaw
            roll_mean = raw_features.head_pose.roll

        pitch_delta = float(raw_features.head_pose.pitch - pitch_mean)
        yaw_delta = float(raw_features.head_pose.yaw - yaw_mean)
        roll_delta = float(raw_features.head_pose.roll - roll_mean)

        ear_thresh = min(ear_mean * 0.60, 0.13) if base.is_valid else EAR_BLINK_THRESHOLD
        is_eye_closed = bool(raw_features.ear_avg < ear_thresh)

        mar_thresh = max(mar_mean * 2.8, 0.58) if base.is_valid else MAR_YAWN_THRESHOLD
        is_mouth_open = bool(raw_features.mar > mar_thresh)

        is_brow_furrowed = bool(au4_z < AU4_FURROW_Z_THRESHOLD)

        # Desk note-taking has downward pitch with centered yaw and open eyes
        is_note_taking = bool(
            pitch_delta <= -6.0
            and abs(yaw_delta) <= 22.0
            and not is_eye_closed
            and not is_mouth_open
        )

        if is_note_taking:
            is_looking_away = False
        else:
            is_looking_away = bool(
                abs(yaw_delta) > HEAD_YAW_OFFSCREEN_THRESHOLD
                or pitch_delta > HEAD_PITCH_UP_THRESHOLD
                or (pitch_delta < HEAD_PITCH_DOWN_THRESHOLD and (is_eye_closed or is_mouth_open))
            )

        return NormalizedFrameFeatures(
            timestamp=raw_features.timestamp,
            ear_z=ear_z,
            mar_z=mar_z,
            au4_z=au4_z,
            pitch_delta=pitch_delta,
            yaw_delta=yaw_delta,
            roll_delta=roll_delta,
            is_eye_closed=is_eye_closed,
            is_mouth_open=is_mouth_open,
            is_brow_furrowed=is_brow_furrowed,
            is_looking_away=is_looking_away,
            is_note_taking=is_note_taking,
        )
