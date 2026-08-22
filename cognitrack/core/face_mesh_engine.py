"""MediaPipe Face Mesh integration engine for real-time 3D facial landmark extraction.
Provides robust face detection, iris tracking (478 keypoints), and pixel mapping.
"""

from typing import Optional, Tuple
import cv2
import mediapipe as mp
import numpy as np


class FaceMeshEngine:
    """Encapsulates MediaPipe Face Mesh pipeline with optimal real-time parameters."""

    def __init__(
        self,
        max_num_faces: int = 1,
        refine_landmarks: bool = False,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        self.mp_face_mesh = mp.solutions.face_mesh
        self._mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=max_num_faces,
            refine_landmarks=refine_landmarks,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def process_frame(
        self, frame_bgr: np.ndarray
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Processes a single BGR video frame and extracts 2D pixel & 3D normalized landmarks.

        Args:
            frame_bgr: Input image in OpenCV BGR format (H, W, 3).

        Returns:
            Tuple of:
            - landmarks_2d_px: np.ndarray of shape (N, 2) with (x, y) coordinates in pixels, or None.
            - landmarks_3d_norm: np.ndarray of shape (N, 3) with (x, y, z) normalized coordinates, or None.
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return None, None

        h, w, _ = frame_bgr.shape

        # MediaPipe expects RGB format
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        # Mark as not writeable to pass by reference for performance boost
        frame_rgb.flags.writeable = False
        results = self._mesh.process(frame_rgb)

        if not results.multi_face_landmarks:
            return None, None

        face_landmarks = results.multi_face_landmarks[0]
        num_points = len(face_landmarks.landmark)

        # Convert normalized coordinates to pixel space (2D) and normalized (3D)
        landmarks_2d = np.empty((num_points, 2), dtype=np.float64)
        landmarks_3d = np.empty((num_points, 3), dtype=np.float64)

        for i, lm in enumerate(face_landmarks.landmark):
            landmarks_2d[i, 0] = lm.x * w
            landmarks_2d[i, 1] = lm.y * h
            landmarks_3d[i, 0] = lm.x
            landmarks_3d[i, 1] = lm.y
            landmarks_3d[i, 2] = lm.z

        return landmarks_2d, landmarks_3d

    def close(self) -> None:
        """Release MediaPipe resources."""
        if hasattr(self, "_mesh") and self._mesh is not None:
            self._mesh.close()

    def __enter__(self) -> "FaceMeshEngine":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
