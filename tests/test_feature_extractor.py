"""Unit tests for geometric and biometric feature extraction functions."""

import unittest
import numpy as np

from cognitrack.config import (
    AU4_LANDMARKS,
    LEFT_EYE_LANDMARKS,
    MOUTH_LANDMARKS,
    RIGHT_EYE_LANDMARKS,
)
from cognitrack.core.calibrator import BaselineCalibrator
from cognitrack.core.feature_extractor import FeatureExtractor
from cognitrack.data_models import HeadPose, RawFrameFeatures


class TestFeatureExtractor(unittest.TestCase):
    """Test suite for feature extraction mathematical formulations."""

    def test_compute_ear_open_vs_closed(self):
        """Validates that EAR is significantly larger for an open eye than a closed eye."""
        landmarks = np.zeros((478, 2), dtype=np.float64)

        # Left eye: width = 100, height = 30
        p1 = np.array([100.0, 100.0])  # Outer corner
        p4 = np.array([200.0, 100.0])  # Inner corner
        p2 = np.array([130.0, 85.0])   # Top 1
        p3 = np.array([170.0, 85.0])   # Top 2
        p6 = np.array([130.0, 115.0])  # Bottom 2
        p5 = np.array([170.0, 115.0])  # Bottom 1

        indices = LEFT_EYE_LANDMARKS
        landmarks[indices[0]] = p1
        landmarks[indices[1]] = p2
        landmarks[indices[2]] = p3
        landmarks[indices[3]] = p4
        landmarks[indices[4]] = p5
        landmarks[indices[5]] = p6

        ear_open = FeatureExtractor.compute_ear(landmarks, indices)
        self.assertGreater(ear_open, 0.25)

        # Closed eye: height = 2
        landmarks[indices[1]] = np.array([130.0, 99.0])
        landmarks[indices[2]] = np.array([170.0, 99.0])
        landmarks[indices[4]] = np.array([170.0, 101.0])
        landmarks[indices[5]] = np.array([130.0, 101.0])

        ear_closed = FeatureExtractor.compute_ear(landmarks, indices)
        self.assertLess(ear_closed, 0.05)
        self.assertGreater(ear_open, ear_closed * 4.0)

    def test_compute_mar_resting_vs_yawning(self):
        """Validates MAR for closed vs yawning mouth."""
        landmarks = np.zeros((478, 2), dtype=np.float64)

        c1, c2 = np.array([100.0, 200.0]), np.array([200.0, 200.0])
        u1, u2, u3 = np.array([125.0, 195.0]), np.array([150.0, 195.0]), np.array([175.0, 195.0])
        l1, l2, l3 = np.array([125.0, 205.0]), np.array([150.0, 205.0]), np.array([175.0, 205.0])

        landmarks[MOUTH_LANDMARKS["corners"][0]] = c1
        landmarks[MOUTH_LANDMARKS["corners"][1]] = c2
        landmarks[MOUTH_LANDMARKS["upper"][0]] = u1
        landmarks[MOUTH_LANDMARKS["upper"][1]] = u2
        landmarks[MOUTH_LANDMARKS["upper"][2]] = u3
        landmarks[MOUTH_LANDMARKS["lower"][0]] = l1
        landmarks[MOUTH_LANDMARKS["lower"][1]] = l2
        landmarks[MOUTH_LANDMARKS["lower"][2]] = l3

        mar_closed = FeatureExtractor.compute_mar(landmarks)
        self.assertLess(mar_closed, 0.20)

        # Yawn: height = 70
        landmarks[MOUTH_LANDMARKS["upper"][0]] = np.array([125.0, 165.0])
        landmarks[MOUTH_LANDMARKS["upper"][1]] = np.array([150.0, 165.0])
        landmarks[MOUTH_LANDMARKS["upper"][2]] = np.array([175.0, 165.0])
        landmarks[MOUTH_LANDMARKS["lower"][0]] = np.array([125.0, 235.0])
        landmarks[MOUTH_LANDMARKS["lower"][1]] = np.array([150.0, 235.0])
        landmarks[MOUTH_LANDMARKS["lower"][2]] = np.array([175.0, 235.0])

        mar_yawn = FeatureExtractor.compute_mar(landmarks)
        self.assertGreater(mar_yawn, 0.60)

    def test_au4_furrow_detection(self):
        """Validates that AU4 ratio decreases when eyebrows are furrowed."""
        landmarks = np.zeros((478, 2), dtype=np.float64)

        landmarks[AU4_LANDMARKS["left_eye_outer"]] = np.array([50.0, 150.0])
        landmarks[AU4_LANDMARKS["right_eye_outer"]] = np.array([250.0, 150.0])

        # Relaxed eyebrows
        landmarks[AU4_LANDMARKS["left_inner_brow"]] = np.array([120.0, 120.0])
        landmarks[AU4_LANDMARKS["right_inner_brow"]] = np.array([180.0, 120.0])
        au4_relaxed = FeatureExtractor.compute_au4_ratio(landmarks)

        # Furrowed eyebrows
        landmarks[AU4_LANDMARKS["left_inner_brow"]] = np.array([135.0, 120.0])
        landmarks[AU4_LANDMARKS["right_inner_brow"]] = np.array([165.0, 120.0])
        au4_furrowed = FeatureExtractor.compute_au4_ratio(landmarks)

        self.assertLess(au4_furrowed, au4_relaxed)
        self.assertLess(au4_furrowed / au4_relaxed, 0.6)

    def test_baseline_calibrator_lifecycle(self):
        """Tests full calibration lifecycle and normalization."""
        calibrator = BaselineCalibrator(target_duration_sec=1.0)
        calibrator.start()
        self.assertTrue(calibrator.is_calibrating)
        self.assertFalse(calibrator.is_calibrated)

        for i in range(35):
            t = 1000.0 + i * 0.04
            raw = RawFrameFeatures(
                timestamp=t,
                ear_left=0.28,
                ear_right=0.28,
                ear_avg=0.28,
                mar=0.15,
                au4_ratio=0.30,
                head_pose=HeadPose(pitch=0.0, yaw=0.0, roll=0.0),
                face_detected=True,
            )
            calibrator.update(raw)

        self.assertTrue(calibrator.is_calibrated)
        self.assertFalse(calibrator.is_calibrating)
        self.assertTrue(calibrator.baseline.is_valid)
        self.assertAlmostEqual(calibrator.baseline.ear_mean, 0.28, delta=1e-3)

        # Test normalization on furrowed sample
        furrowed_raw = RawFrameFeatures(
            timestamp=2000.0,
            ear_avg=0.28,
            mar=0.15,
            au4_ratio=0.22,
            head_pose=HeadPose(pitch=0.0, yaw=0.0, roll=0.0),
            face_detected=True,
        )
        norm = calibrator.normalize(furrowed_raw)
        self.assertLess(norm.au4_z, -1.35)
        self.assertTrue(norm.is_brow_furrowed)


if __name__ == "__main__":
    unittest.main()
