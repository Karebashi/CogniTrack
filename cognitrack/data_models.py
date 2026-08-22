"""Data models and typed structures for the CogniTrack pipeline.
Provides immutable dataclasses for frame metrics, baseline profiles, and cognitive states.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional
import time


class CognitiveState(str, Enum):
    """Core cognitive and engagement states recognized by the system."""
    FOCUSED = "focused"
    COGNITIVE_OVERLOAD = "cognitive_overload"
    BOREDOM_DISTRACTION = "boredom_distraction"
    CALIBRATING = "calibrating"
    NO_FACE = "no_face"

    @property
    def label_es(self) -> str:
        """Human-readable Spanish label for UI and research reports."""
        labels = {
            CognitiveState.FOCUSED: "Concentrado / Enfocado",
            CognitiveState.COGNITIVE_OVERLOAD: "Sobrecarga Cognitiva / Confusión",
            CognitiveState.BOREDOM_DISTRACTION: "Aburrimiento / Distracción / Fatiga",
            CognitiveState.CALIBRATING: "Calibrando Línea Base...",
            CognitiveState.NO_FACE: "Rostro no detectado",
        }
        return labels.get(self, self.value)


@dataclass(frozen=True)
class HeadPose:
    """Euler angles in degrees estimated via solvePnP."""
    pitch: float = 0.0  # Up (+) / Down (-)
    yaw: float = 0.0    # Right (+) / Left (-)
    roll: float = 0.0   # Tilt Right (+) / Tilt Left (-)

    @property
    def is_aligned(self) -> bool:
        """Returns True if the head is roughly oriented towards the screen."""
        return abs(self.yaw) <= 22.0 and -18.0 <= self.pitch <= 20.0


@dataclass(frozen=True)
class RawFrameFeatures:
    """Instantaneous biometric features extracted from a single video frame."""
    timestamp: float
    ear_left: float = 0.0
    ear_right: float = 0.0
    ear_avg: float = 0.0
    mar: float = 0.0
    au4_ratio: float = 0.0
    head_pose: HeadPose = field(default_factory=HeadPose)
    gaze_ratio: float = 0.5  # 0.0 (left) to 1.0 (right), 0.5 center
    face_detected: bool = True


@dataclass
class BaselineProfile:
    """Individual baseline profile computed during initial calibration period."""
    is_valid: bool = False
    ear_mean: float = 0.28
    ear_std: float = 0.03
    mar_mean: float = 0.15
    mar_std: float = 0.05
    au4_mean: float = 0.25
    au4_std: float = 0.02
    pitch_mean: float = 0.0
    pitch_std: float = 3.0
    yaw_mean: float = 0.0
    yaw_std: float = 3.0
    roll_mean: float = 0.0
    roll_std: float = 3.0
    samples_count: int = 0
    duration_sec: float = 0.0


@dataclass(frozen=True)
class NormalizedFrameFeatures:
    """Normalized metrics scaled relative to the individual's baseline profile."""
    timestamp: float
    ear_z: float = 0.0
    mar_z: float = 0.0
    au4_z: float = 0.0
    pitch_delta: float = 0.0
    yaw_delta: float = 0.0
    roll_delta: float = 0.0
    is_eye_closed: bool = False
    is_mouth_open: bool = False
    is_brow_furrowed: bool = False
    is_looking_away: bool = False


@dataclass
class WindowFeatures:
    """Aggregated temporal statistics calculated over a sliding window (15-30s)."""
    window_duration_sec: float = 15.0
    samples_count: int = 0
    blink_rate_bpm: float = 0.0
    mean_blink_duration_ms: float = 0.0
    perclos: float = 0.0
    yawn_count: int = 0
    yawn_frequency_ypm: float = 0.0
    au4_tension_ratio: float = 0.0
    head_yaw_std: float = 0.0
    head_pitch_std: float = 0.0
    head_roll_std: float = 0.0
    off_screen_gaze_ratio: float = 0.0
    mean_pitch_delta: float = 0.0

    def to_dict(self) -> Dict[str, float]:
        """Convert metrics to dictionary for logging / ML inference."""
        return {
            "window_duration_sec": self.window_duration_sec,
            "blink_rate_bpm": self.blink_rate_bpm,
            "mean_blink_duration_ms": self.mean_blink_duration_ms,
            "perclos": self.perclos,
            "yawn_count": float(self.yawn_count),
            "yawn_frequency_ypm": self.yawn_frequency_ypm,
            "au4_tension_ratio": self.au4_tension_ratio,
            "head_yaw_std": self.head_yaw_std,
            "head_pitch_std": self.head_pitch_std,
            "head_roll_std": self.head_roll_std,
            "off_screen_gaze_ratio": self.off_screen_gaze_ratio,
            "mean_pitch_delta": self.mean_pitch_delta,
        }


@dataclass
class CognitiveStateResult:
    """Final output of the inference engine for a given frame/time step."""
    state: CognitiveState
    confidence: float
    state_probabilities: Dict[str, float] = field(default_factory=dict)
    triggers: List[str] = field(default_factory=list)
    diagnosis: str = ""
    timestamp: float = field(default_factory=time.time)
    window_features: Optional[WindowFeatures] = None
