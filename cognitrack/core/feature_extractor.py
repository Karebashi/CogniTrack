"""Geometric feature extraction (EAR, MAR, AU4, gaze, and 3D head pose)."""

from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

from cognitrack.config import (
    AU4_LANDMARKS,
    CANONICAL_FACE_MODEL_3D,
    HEAD_POSE_LANDMARKS_2D,
    LEFT_EYE_LANDMARKS,
    LEFT_IRIS_CENTER,
    MOUTH_LANDMARKS,
    RIGHT_EYE_LANDMARKS,
    RIGHT_IRIS_CENTER,
)
from cognitrack.data_models import HeadPose, RawFrameFeatures


class FeatureExtractor:
    EPSILON: float = 1e-6

    @staticmethod
    def compute_ear(landmarks_px: np.ndarray, eye_indices: List[int]) -> float:
        """Eye Aspect Ratio (EAR) using Soukupová & Čech formulation."""
        pts = landmarks_px[eye_indices]
        v1 = np.linalg.norm(pts[1] - pts[5])
        v2 = np.linalg.norm(pts[2] - pts[4])
        h = np.linalg.norm(pts[0] - pts[3])

        return float((v1 + v2) / (2.0 * h + FeatureExtractor.EPSILON))

    @staticmethod
    def compute_mar(landmarks_px: np.ndarray, mouth_dict: Optional[Dict] = None) -> float:
        """Mouth Aspect Ratio (MAR) across inner lip contour."""
        if mouth_dict is None:
            mouth_dict = MOUTH_LANDMARKS

        corners = landmarks_px[mouth_dict["corners"]]
        upper = landmarks_px[mouth_dict["upper"]]
        lower = landmarks_px[mouth_dict["lower"]]

        h = np.linalg.norm(corners[0] - corners[1])
        v1 = np.linalg.norm(upper[0] - lower[0])
        v2 = np.linalg.norm(upper[1] - lower[1])
        v3 = np.linalg.norm(upper[2] - lower[2])

        return float((v1 + v2 + v3) / (3.0 * h + FeatureExtractor.EPSILON))

    @staticmethod
    def compute_au4_ratio(
        landmarks_px: np.ndarray, au4_dict: Optional[Dict] = None
    ) -> float:
        """Scale-invariant AU4 proxy combining inter-brow distance and brow-to-eye lowering."""
        if au4_dict is None:
            au4_dict = AU4_LANDMARKS

        left_inner = landmarks_px[au4_dict["left_inner_brow"]]
        right_inner = landmarks_px[au4_dict["right_inner_brow"]]
        left_outer_eye = landmarks_px[au4_dict["left_eye_outer"]]
        right_outer_eye = landmarks_px[au4_dict["right_eye_outer"]]

        inter_brow_dist = np.linalg.norm(left_inner - right_inner)
        inter_ocular_dist = np.linalg.norm(left_outer_eye - right_outer_eye)

        num_lms = len(landmarks_px)
        if (
            num_lms > 386
            and np.linalg.norm(landmarks_px[159]) > 1.0
            and np.linalg.norm(landmarks_px[386]) > 1.0
        ):
            left_eye_top = landmarks_px[159]
            right_eye_top = landmarks_px[386]
            brow_eye_vert = 0.5 * (
                np.linalg.norm(left_inner - left_eye_top) + np.linalg.norm(right_inner - right_eye_top)
            )
            composite = inter_brow_dist * 0.70 + brow_eye_vert * 0.30
        else:
            composite = inter_brow_dist

        return float(composite / (inter_ocular_dist + FeatureExtractor.EPSILON))

    @staticmethod
    def estimate_head_pose(
        landmarks_px: np.ndarray, image_shape: Tuple[int, int]
    ) -> HeadPose:
        """Estimates 3D head pose (pitch, yaw, roll in degrees) via cv2.solvePnP."""
        h, w = image_shape
        image_points = landmarks_px[HEAD_POSE_LANDMARKS_2D].astype(np.float64)

        focal_length = float(w)
        center = (w / 2.0, h / 2.0)
        camera_matrix = np.array(
            [[focal_length, 0.0, center[0]],
             [0.0, focal_length, center[1]],
             [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        success, rvec, tvec = cv2.solvePnP(
            CANONICAL_FACE_MODEL_3D,
            image_points,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )

        if not success:
            return HeadPose()

        rotation_matrix, _ = cv2.Rodrigues(rvec)
        angles, _, _, _, _, _ = cv2.RQDecomp3x3(rotation_matrix)

        pitch_deg = float(angles[0])
        yaw_deg = float(angles[1])
        roll_deg = float((angles[2] + 360.0) % 360.0)
        if roll_deg > 180.0:
            roll_deg -= 360.0

        return HeadPose(pitch=pitch_deg, yaw=yaw_deg, roll=roll_deg)

    @staticmethod
    def estimate_gaze_ratio(
        landmarks_px: np.ndarray,
        left_eye_indices: Optional[List[int]] = None,
        right_eye_indices: Optional[List[int]] = None,
        left_iris_idx: int = LEFT_IRIS_CENTER,
        right_iris_idx: int = RIGHT_IRIS_CENTER,
    ) -> float:
        """Horizontal iris position ratio in [0.0, 1.0] (0.5 is centered)."""
        if left_eye_indices is None:
            left_eye_indices = LEFT_EYE_LANDMARKS
        if right_eye_indices is None:
            right_eye_indices = RIGHT_EYE_LANDMARKS

        num_points = landmarks_px.shape[0]
        if num_points <= max(left_iris_idx, right_iris_idx):
            return 0.5

        l_p1 = landmarks_px[left_eye_indices[0]]
        l_p4 = landmarks_px[left_eye_indices[3]]
        l_iris = landmarks_px[left_iris_idx]
        l_width = np.linalg.norm(l_p1 - l_p4) + FeatureExtractor.EPSILON
        l_ratio = np.linalg.norm(l_p1 - l_iris) / l_width

        r_p1 = landmarks_px[right_eye_indices[0]]
        r_p4 = landmarks_px[right_eye_indices[3]]
        r_iris = landmarks_px[right_iris_idx]
        r_width = np.linalg.norm(r_p1 - r_p4) + FeatureExtractor.EPSILON
        r_ratio = np.linalg.norm(r_p1 - r_iris) / r_width

        avg_ratio = float((l_ratio + r_ratio) / 2.0)
        return float(np.clip(avg_ratio, 0.0, 1.0))

    def extract_features(
        self,
        landmarks_px: Optional[np.ndarray] = None,
        image_shape: Tuple[int, int] = (480, 640),
        timestamp: float = 0.0,
        landmarks_2d_px: Optional[np.ndarray] = None,
    ) -> RawFrameFeatures:
        lm = landmarks_px if landmarks_px is not None else landmarks_2d_px

        if lm is None or len(lm) < 468:
            return RawFrameFeatures(
                timestamp=timestamp,
                face_detected=False,
            )

        ear_l = self.compute_ear(lm, LEFT_EYE_LANDMARKS)
        ear_r = self.compute_ear(lm, RIGHT_EYE_LANDMARKS)
        ear_avg = (ear_l + ear_r) / 2.0

        mar = self.compute_mar(lm)
        au4 = self.compute_au4_ratio(lm)
        pose = self.estimate_head_pose(lm, image_shape)
        gaze = self.estimate_gaze_ratio(lm)

        return RawFrameFeatures(
            timestamp=timestamp,
            ear_left=ear_l,
            ear_right=ear_r,
            ear_avg=ear_avg,
            mar=mar,
            au4_ratio=au4,
            head_pose=pose,
            gaze_ratio=gaze,
            face_detected=True,
        )
