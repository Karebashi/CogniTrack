"""MediaPipe Face Mesh wrapper with exponential smoothing and dropout buffering."""

from typing import Optional, Tuple
import cv2
import mediapipe as mp
import numpy as np


class FaceMeshEngine:
    def __init__(
        self,
        max_num_faces: int = 1,
        refine_landmarks: bool = True,
        min_detection_confidence: float = 0.45,
        min_tracking_confidence: float = 0.45,
        enable_smoothing: bool = True,
        smoothing_alpha: float = 0.65,
        max_dropout_frames: int = 4,
    ) -> None:
        self.mp_face_mesh = mp.solutions.face_mesh
        self._mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=max_num_faces,
            refine_landmarks=refine_landmarks,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self.enable_smoothing = enable_smoothing
        self.smoothing_alpha = smoothing_alpha
        self.max_dropout_frames = max_dropout_frames

        self._prev_landmarks_2d: Optional[np.ndarray] = None
        self._prev_landmarks_3d: Optional[np.ndarray] = None
        self._consecutive_misses: int = 0

    def process_frame(
        self, frame_bgr: np.ndarray
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Extracts 2D pixel landmarks and 3D normalized landmarks from a BGR frame."""
        if frame_bgr is None or frame_bgr.size == 0:
            self.reset_smoothing()
            return None, None

        h, w, _ = frame_bgr.shape

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frame_rgb.flags.writeable = False
        results = self._mesh.process(frame_rgb)

        if not results.multi_face_landmarks:
            self._consecutive_misses += 1
            if self._prev_landmarks_2d is not None and self._consecutive_misses <= self.max_dropout_frames:
                return self._prev_landmarks_2d.copy(), (self._prev_landmarks_3d.copy() if self._prev_landmarks_3d is not None else None)

            self.reset_smoothing()
            return None, None

        self._consecutive_misses = 0
        face_landmarks = results.multi_face_landmarks[0]
        num_points = len(face_landmarks.landmark)

        landmarks_2d = np.empty((num_points, 2), dtype=np.float64)
        landmarks_3d = np.empty((num_points, 3), dtype=np.float64)

        for i, lm in enumerate(face_landmarks.landmark):
            landmarks_2d[i, 0] = lm.x * w
            landmarks_2d[i, 1] = lm.y * h
            landmarks_3d[i, 0] = lm.x
            landmarks_3d[i, 1] = lm.y
            landmarks_3d[i, 2] = lm.z

        if self.enable_smoothing and self._prev_landmarks_2d is not None:
            diff = np.mean(np.abs(landmarks_2d - self._prev_landmarks_2d))
            # Scale alpha up during rapid movement to avoid lag while damping jitter at rest
            dynamic_alpha = min(1.0, max(self.smoothing_alpha, diff / 15.0))

            landmarks_2d = dynamic_alpha * landmarks_2d + (1.0 - dynamic_alpha) * self._prev_landmarks_2d
            if self._prev_landmarks_3d is not None:
                landmarks_3d = dynamic_alpha * landmarks_3d + (1.0 - dynamic_alpha) * self._prev_landmarks_3d

        self._prev_landmarks_2d = landmarks_2d.copy()
        self._prev_landmarks_3d = landmarks_3d.copy()

        return landmarks_2d, landmarks_3d

    def reset_smoothing(self) -> None:
        self._prev_landmarks_2d = None
        self._prev_landmarks_3d = None
        self._consecutive_misses = 0

    def close(self) -> None:
        if hasattr(self, "_mesh") and self._mesh is not None:
            self._mesh.close()

    def __enter__(self) -> "FaceMeshEngine":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
