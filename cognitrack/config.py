"""Configuration and hyperparameter definitions for CogniTrack.
Contains MediaPipe landmark indices, biometric thresholds, and runtime defaults.
"""

from typing import Dict, List, Tuple
import numpy as np

# ==============================================================================
# MEDIAPIPE FACE MESH LANDMARK INDICES (468/478 Keypoints)
# ==============================================================================

# Eye Aspect Ratio (EAR) Landmarks: 6 points per eye [P1, P2, P3, P4, P5, P6]
# P1: Outer corner, P2: Upper1, P3: Upper2, P4: Inner corner, P5: Lower1, P6: Lower2
LEFT_EYE_LANDMARKS: List[int] = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_LANDMARKS: List[int] = [33, 160, 158, 133, 153, 144]

# Iris Keypoints (Refined Mesh 468-477)
LEFT_IRIS_CENTER: int = 468
LEFT_IRIS_CONTOUR: List[int] = [469, 470, 471, 472]
RIGHT_IRIS_CENTER: int = 473
RIGHT_IRIS_CONTOUR: List[int] = [474, 475, 476, 477]

# Mouth Aspect Ratio (MAR) Landmarks (Inner Lip Contour)
# Corners: [78, 308], Upper: [81, 13, 311], Lower: [178, 14, 402]
MOUTH_LANDMARKS: Dict[str, List[int]] = {
    "corners": [78, 308],
    "upper": [81, 13, 311],
    "lower": [178, 14, 402],
    "outer_corners": [61, 291],
    "outer_upper": [39, 0, 269],
    "outer_lower": [181, 17, 405],
}

# Eyebrow / AU4 (Brow Lowerer & Corrugator supercilii activity)
# Distances between medial eyebrow points normalized by outer ocular distance
AU4_LANDMARKS: Dict[str, int] = {
    "left_inner_brow": 107,
    "right_inner_brow": 336,
    "left_mid_brow": 66,
    "right_mid_brow": 296,
    "left_eye_outer": 33,
    "right_eye_outer": 263,
}

# Topological Wireframe Contours for Real-time Biomarker HUD Overlay
LEFT_EYEBROW_INDICES: List[int] = [70, 63, 105, 66, 107]
RIGHT_EYEBROW_INDICES: List[int] = [336, 296, 334, 293, 300]
LEFT_EYE_CONTOUR_INDICES: List[int] = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE_CONTOUR_INDICES: List[int] = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
LIPS_OUTER_INDICES: List[int] = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]
NOSE_BRIDGE_INDICES: List[int] = [168, 6, 197, 195, 5, 4, 1]
FACE_OVAL_INDICES: List[int] = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]

# Canonical 3D Head Model Points for Head Pose Estimation (cv2.solvePnP)
# Anthropometric reference points in millimeters (Generic 3D Face Model)
HEAD_POSE_LANDMARKS_2D: List[int] = [
    1,    # Nose tip
    152,  # Chin
    33,   # Left eye outer corner
    263,  # Right eye outer corner
    61,   # Left mouth corner
    291,  # Right mouth corner
]

CANONICAL_FACE_MODEL_3D: np.ndarray = np.array([
    (0.0, 0.0, 0.0),             # Nose tip (landmark 1)
    (0.0, 110.0, -35.0),          # Chin (landmark 152)
    (-60.0, -50.0, -30.0),        # Right eye outer (landmark 33 in image)
    (60.0, -50.0, -30.0),         # Left eye outer (landmark 263 in image)
    (-40.0, 50.0, -30.0),         # Right mouth corner (landmark 61 in image)
    (40.0, 50.0, -30.0),          # Left mouth corner (landmark 291 in image)
], dtype=np.float64)

# ==============================================================================
# DEFAULT BIOMETRIC THRESHOLDS & ENGINE SETTINGS
# ==============================================================================

# Time Windows & Durations
DEFAULT_CALIBRATION_DURATION_SEC: float = 15.0  # Initial baseline calibration
DEFAULT_WINDOW_DURATION_SEC: float = 15.0       # Temporal sliding window
MIN_SAMPLES_FOR_INFERENCE: int = 20             # Minimum frames before inference starts

# Eye Aspect Ratio (EAR) - Adjusted for glasses / anatomical variance
EAR_BLINK_THRESHOLD: float = 0.14               # Fallback blink threshold (robust for eyeglasses)
EAR_CONSEC_FRAMES_BLINK: int = 2                # Min consecutive frames for blink
EAR_DROOP_PERCENTILE: float = 0.75              # Ratio of baseline EAR indicating sleepy eyes

# Mouth Aspect Ratio (MAR)
MAR_YAWN_THRESHOLD: float = 0.58                # MAR above this indicates wide mouth opening
MAR_CONSEC_SEC_YAWN: float = 1.2                # Sustained seconds to confirm yawn

# AU4 Brow Tension
AU4_FURROW_Z_THRESHOLD: float = -1.35           # Z-score < -1.35 indicates furrowed eyebrows
AU4_SUSTAINED_RATIO_OVERLOAD: float = 0.35      # >35% of time window with furrowed brows

# Head Pose & Gaze (Degrees) - Calibrated for natural e-learning monitor interaction
HEAD_YAW_OFFSCREEN_THRESHOLD: float = 32.0      # |Yaw| > 32 deg = looking away left/right
HEAD_PITCH_DOWN_THRESHOLD: float = -28.0        # Pitch < -28 deg = looking down at phone / lap
HEAD_PITCH_UP_THRESHOLD: float = 28.0           # Pitch > 28 deg = looking up / ceiling
HEAD_ROLL_TILT_THRESHOLD: float = 25.0          # |Roll| > 25 deg = extreme head tilt

# Temporal Aggregation Thresholds
PERCLOS_FATIGUE_THRESHOLD: float = 0.15         # Eyes closed > 15% of window
BLINK_RATE_LOW_THRESHOLD_BPM: float = 6.0       # Staring / cognitive tunneling
BLINK_RATE_HIGH_THRESHOLD_BPM: float = 34.0     # Anxiety / visual search overload
OFFSCREEN_GAZE_RATIO_THRESHOLD: float = 0.40    # Looking away > 40% of window

# UI Aesthetics & Colors (BGR format for OpenCV)
COLOR_FOCUSED: Tuple[int, int, int] = (46, 204, 113)         # Emerald Green
COLOR_COGNITIVE_OVERLOAD: Tuple[int, int, int] = (0, 165, 255)  # Bright Orange
COLOR_BOREDOM: Tuple[int, int, int] = (235, 77, 75)          # Soft Red / Crimson
COLOR_CALIBRATING: Tuple[int, int, int] = (241, 196, 15)     # Warm Yellow
COLOR_BACKGROUND: Tuple[int, int, int] = (24, 24, 27)        # Dark Slate
COLOR_TEXT_WHITE: Tuple[int, int, int] = (245, 245, 245)     # Off-white
COLOR_ACCENT: Tuple[int, int, int] = (255, 110, 50)          # Cyber Blue/Orange
