"""Baseline calibrator for individual morphological normalization.
Calibrates resting biometric baselines to eliminate individual anatomical biases.
"""

from typing import List, Optional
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
    """Manages the calibration lifecycle and computes personalized biometric normalizations."""

    def __init__(self, target_duration_sec: float = DEFAULT_CALIBRATION_DURATION_SEC) -> None:
        self.target_duration_sec = target_duration_sec
        self.is_calibrating: bool = False
        self.is_calibrated: bool = False
        self.start_timestamp: Optional[float] = None
        self.elapsed_sec: float = 0.0

        # Calibration raw sample accumulation
        self._samples: List[RawFrameFeatures] = []
        self.baseline: BaselineProfile = BaselineProfile()

    @property
    def progress(self) -> float:
        """Returns calibration progress between 0.0 and 1.0."""
        if not self.is_calibrating and not self.is_calibrated:
            return 0.0
        if self.is_calibrated:
            return 1.0
        return float(np.clip(self.elapsed_sec / max(self.target_duration_sec, 0.1), 0.0, 1.0))

    def start(self) -> None:
        """Initiates a fresh calibration session."""
        self.is_calibrating = True
        self.is_calibrated = False
        self.start_timestamp = None
        self.elapsed_sec = 0.0
        self._samples.clear()
        self.baseline = BaselineProfile()

    def update(self, raw_features: RawFrameFeatures) -> bool:
        """Feeds a new frame feature vector to the calibrator.

        Args:
            raw_features: Instantaneous frame measurements.

        Returns:
            True if calibration just finished on this frame, False otherwise.
        """
        if not self.is_calibrating or not raw_features.face_detected:
            return False

        if self.start_timestamp is None:
            self.start_timestamp = raw_features.timestamp

        self.elapsed_sec = raw_features.timestamp - self.start_timestamp
        self._samples.append(raw_features)

        if self.elapsed_sec >= self.target_duration_sec and len(self._samples) >= 30:
            self._finalize_calibration()
            return True

        return False

    def _finalize_calibration(self) -> None:
        """Calculates statistical distributions (mean, std dev) for all metrics, trimming blinks."""
        ears = np.array([s.ear_avg for s in self._samples])
        mars = np.array([s.mar for s in self._samples])
        au4s = np.array([s.au4_ratio for s in self._samples])
        pitches = np.array([s.head_pose.pitch for s in self._samples])
        yaws = np.array([s.head_pose.yaw for s in self._samples])
        rolls = np.array([s.head_pose.roll for s in self._samples])

        # Filter out outliers (e.g., blinks during calibration) by taking the top 75% of EAR values
        ear_clean = ears[ears > np.percentile(ears, 20)]
        if len(ear_clean) < 10:
            ear_clean = ears

        # Filter out yawning spikes from mouth resting baseline
        mar_clean = mars[mars < np.percentile(mars, 90)]
        if len(mar_clean) < 10:
            mar_clean = mars

        self.baseline = BaselineProfile(
            is_valid=True,
            ear_mean=float(np.mean(ear_clean)),
            ear_std=float(max(np.std(ear_clean), 0.01)),
            mar_mean=float(np.mean(mar_clean)),
            mar_std=float(max(np.std(mar_clean), 0.01)),
            au4_mean=float(np.mean(au4s)),
            au4_std=float(max(np.std(au4s), 0.005)),
            pitch_mean=float(np.mean(pitches)),
            pitch_std=float(max(np.std(pitches), 1.0)),
            yaw_mean=float(np.mean(yaws)),
            yaw_std=float(max(np.std(yaws), 1.0)),
            roll_mean=float(np.mean(rolls)),
            roll_std=float(max(np.std(rolls), 1.0)),
            samples_count=len(self._samples),
            duration_sec=self.elapsed_sec,
        )

        self.is_calibrating = False
        self.is_calibrated = True

    def normalize(self, raw_features: RawFrameFeatures) -> NormalizedFrameFeatures:
        """Converts raw features into personalized normalized scores relative to calibrated baseline."""
        if not raw_features.face_detected:
            return NormalizedFrameFeatures(timestamp=raw_features.timestamp)

        base = self.baseline
        ear_std = base.ear_std if base.is_valid else 0.03
        ear_mean = base.ear_mean if base.is_valid else 0.28
        mar_std = base.mar_std if base.is_valid else 0.05
        mar_mean = base.mar_mean if base.is_valid else 0.15
        au4_std = base.au4_std if base.is_valid else 0.02
        au4_mean = base.au4_mean if base.is_valid else 0.25

        ear_z = float((raw_features.ear_avg - ear_mean) / ear_std)
        mar_z = float((raw_features.mar - mar_mean) / mar_std)
        au4_z = float((raw_features.au4_ratio - au4_mean) / au4_std)

        if base.is_valid:
            pitch_mean = base.pitch_mean
            yaw_mean = base.yaw_mean
            roll_mean = base.roll_mean
        elif len(self._samples) > 2:
            pitch_mean = float(np.mean([s.head_pose.pitch for s in self._samples]))
            yaw_mean = float(np.mean([s.head_pose.yaw for s in self._samples]))
            roll_mean = float(np.mean([s.head_pose.roll for s in self._samples]))
        else:
            pitch_mean = raw_features.head_pose.pitch
            yaw_mean = raw_features.head_pose.yaw
            roll_mean = raw_features.head_pose.roll

        pitch_delta = float(raw_features.head_pose.pitch - pitch_mean)
        yaw_delta = float(raw_features.head_pose.yaw - yaw_mean)
        roll_delta = float(raw_features.head_pose.roll - roll_mean)

        # Dynamic binary thresholds tailored to individual morphology & eyeglasses
        # Real blinks drop EAR by >40% below open-eye resting baseline (e.g. from 0.19 to <0.11)
        ear_thresh = min(ear_mean * 0.60, 0.13) if base.is_valid else EAR_BLINK_THRESHOLD
        is_eye_closed = bool(raw_features.ear_avg < ear_thresh)

        mar_thresh = max(mar_mean * 2.8, 0.58) if base.is_valid else MAR_YAWN_THRESHOLD
        is_mouth_open = bool(raw_features.mar > mar_thresh)

        is_brow_furrowed = bool(au4_z < AU4_FURROW_Z_THRESHOLD)
        is_looking_away = bool(
            abs(yaw_delta) > HEAD_YAW_OFFSCREEN_THRESHOLD
            or pitch_delta < HEAD_PITCH_DOWN_THRESHOLD
            or pitch_delta > HEAD_PITCH_UP_THRESHOLD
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
        )
