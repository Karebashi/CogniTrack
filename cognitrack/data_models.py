"""Data models and domain enumerations for CogniTrack."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional


class CognitiveState(str, Enum):
    FOCUSED = "focused"
    COGNITIVE_OVERLOAD = "cognitive_overload"
    BOREDOM_DISTRACTION = "boredom_distraction"
    CALIBRATING = "calibrating"
    NO_FACE = "no_face"

    @property
    def label_es(self) -> str:
        labels = {
            CognitiveState.FOCUSED: "Concentrado",
            CognitiveState.COGNITIVE_OVERLOAD: "Sobrecarga Cognitiva",
            CognitiveState.BOREDOM_DISTRACTION: "Desinterés / Fatiga",
            CognitiveState.CALIBRATING: "Calibrando Línea Base",
            CognitiveState.NO_FACE: "Rostro No Detectado",
        }
        return labels[self]


@dataclass(frozen=True)
class HeadPose:
    pitch: float = 0.0
    yaw: float = 0.0
    roll: float = 0.0

    def is_aligned(self) -> bool:
        return abs(self.yaw) <= 22.0 and -18.0 <= self.pitch <= 20.0


@dataclass(frozen=True)
class RawFrameFeatures:
    timestamp: float
    ear_left: float = 0.0
    ear_right: float = 0.0
    ear_avg: float = 0.0
    mar: float = 0.0
    au4_ratio: float = 0.0
    head_pose: HeadPose = field(default_factory=HeadPose)
    gaze_ratio: float = 0.5
    face_detected: bool = True


@dataclass
class BaselineProfile:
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
    quality_score: float = 100.0


@dataclass(frozen=True)
class NormalizedFrameFeatures:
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
    is_note_taking: bool = False


@dataclass
class WindowFeatures:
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
    note_taking_ratio: float = 0.0
    mean_pitch_delta: float = 0.0


@dataclass
class CognitiveStateResult:
    state: CognitiveState
    confidence: float
    state_probabilities: Dict[str, float] = field(default_factory=dict)
    triggers: List[str] = field(default_factory=list)
    diagnosis: str = ""
    timestamp: float = 0.0
    window_features: Optional[WindowFeatures] = None
