"""Biometric thresholds, MediaPipe landmark indices, and runtime defaults."""

from typing import Dict, List, Tuple
import numpy as np

# Eye Aspect Ratio (EAR): [P1, P2, P3, P4, P5, P6]
LEFT_EYE_LANDMARKS: List[int] = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_LANDMARKS: List[int] = [33, 160, 158, 133, 153, 144]

LEFT_IRIS_CENTER: int = 468
LEFT_IRIS_CONTOUR: List[int] = [469, 470, 471, 472]
RIGHT_IRIS_CENTER: int = 473
RIGHT_IRIS_CONTOUR: List[int] = [474, 475, 476, 477]

MOUTH_LANDMARKS: Dict[str, List[int]] = {
    "corners": [78, 308],
    "upper": [81, 13, 311],
    "lower": [178, 14, 402],
    "outer_corners": [61, 291],
    "outer_upper": [39, 0, 269],
    "outer_lower": [181, 17, 405],
}

# AU4 (brow lowerer) reference landmarks
AU4_LANDMARKS: Dict[str, int] = {
    "left_inner_brow": 107,
    "right_inner_brow": 336,
    "left_mid_brow": 66,
    "right_mid_brow": 296,
    "left_eye_outer": 33,
    "right_eye_outer": 263,
}

LEFT_EYEBROW_INDICES: List[int] = [70, 63, 105, 66, 107]
RIGHT_EYEBROW_INDICES: List[int] = [336, 296, 334, 293, 300]
LEFT_EYE_CONTOUR_INDICES: List[int] = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE_CONTOUR_INDICES: List[int] = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
LIPS_OUTER_INDICES: List[int] = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]
NOSE_BRIDGE_INDICES: List[int] = [168, 6, 197, 195, 5, 4, 1]
FACE_OVAL_INDICES: List[int] = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]

# 2D/3D points for cv2.solvePnP (units in mm)
HEAD_POSE_LANDMARKS_2D: List[int] = [1, 152, 33, 263, 61, 291]

CANONICAL_FACE_MODEL_3D: np.ndarray = np.array([
    (0.0, 0.0, 0.0),
    (0.0, 110.0, -35.0),
    (-60.0, -50.0, -30.0),
    (60.0, -50.0, -30.0),
    (-40.0, 50.0, -30.0),
    (40.0, 50.0, -30.0),
], dtype=np.float64)

DEFAULT_CALIBRATION_DURATION_SEC: float = 15.0
DEFAULT_WINDOW_DURATION_SEC: float = 15.0
MIN_SAMPLES_FOR_INFERENCE: int = 20

EAR_BLINK_THRESHOLD: float = 0.14
EAR_CONSEC_FRAMES_BLINK: int = 2
EAR_DROOP_PERCENTILE: float = 0.75

MAR_YAWN_THRESHOLD: float = 0.58
MAR_CONSEC_SEC_YAWN: float = 1.2

AU4_FURROW_Z_THRESHOLD: float = -1.35
AU4_SUSTAINED_RATIO_OVERLOAD: float = 0.35

HEAD_YAW_OFFSCREEN_THRESHOLD: float = 32.0
HEAD_PITCH_DOWN_THRESHOLD: float = -28.0
HEAD_PITCH_UP_THRESHOLD: float = 28.0
HEAD_ROLL_TILT_THRESHOLD: float = 25.0

PERCLOS_FATIGUE_THRESHOLD: float = 0.15
BLINK_RATE_LOW_THRESHOLD_BPM: float = 6.0
BLINK_RATE_HIGH_THRESHOLD_BPM: float = 34.0
OFFSCREEN_GAZE_RATIO_THRESHOLD: float = 0.40

# BGR colors for OpenCV overlay
COLOR_FOCUSED: Tuple[int, int, int] = (46, 204, 113)
COLOR_COGNITIVE_OVERLOAD: Tuple[int, int, int] = (0, 165, 255)
COLOR_BOREDOM: Tuple[int, int, int] = (235, 77, 75)
COLOR_CALIBRATING: Tuple[int, int, int] = (241, 196, 15)
COLOR_BACKGROUND: Tuple[int, int, int] = (24, 24, 27)
COLOR_TEXT_WHITE: Tuple[int, int, int] = (245, 245, 245)
COLOR_ACCENT: Tuple[int, int, int] = (255, 110, 50)
