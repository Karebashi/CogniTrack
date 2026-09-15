"""Unit tests for BaselineCalibrator robustness: outlier rejection, Median/MAD, and drift tracking."""

import unittest
from cognitrack.core.calibrator import BaselineCalibrator
from cognitrack.data_models import HeadPose, RawFrameFeatures


class TestCalibratorRobustness(unittest.TestCase):
    """Test suite verifying robust statistical estimators and variance regularizers."""

    def test_blink_and_outlier_rejection_during_calibration(self) -> None:
        """Verifies that blinks (EAR=0.04) and yawns during calibration are rejected from baseline."""
        calibrator = BaselineCalibrator(target_duration_sec=1.0)
        calibrator.start()

        # Feed 30 resting frames (EAR ~ 0.28) interspersed with 10 heavy blinks (EAR ~ 0.04)
        for i in range(40):
            t = float(i) * 0.04
            is_blink = (i % 4 == 0)
            ear = 0.04 if is_blink else 0.28
            mar = 0.65 if (i == 5) else 0.14  # one stray yawn

            raw = RawFrameFeatures(
                timestamp=t,
                ear_avg=ear,
                mar=mar,
                au4_ratio=0.25,
                head_pose=HeadPose(pitch=0.0, yaw=0.0, roll=0.0),
                face_detected=True,
            )
            calibrator.update(raw)

        self.assertTrue(calibrator.is_calibrated)
        base = calibrator.baseline

        # EAR mean should accurately reflect open resting eyes (0.28), NOT contaminated by 0.04 blinks!
        self.assertAlmostEqual(base.ear_mean, 0.28, delta=0.015)
        # Quality score should be computed
        self.assertGreaterEqual(base.quality_score, 75.0)

    def test_variance_floor_regularization(self) -> None:
        """Verifies that completely stationary samples do not collapse variance to 0."""
        calibrator = BaselineCalibrator(target_duration_sec=1.0)
        calibrator.start()

        # Feed perfectly identical motionless frames
        for i in range(30):
            t = float(i) * 0.04
            raw = RawFrameFeatures(
                timestamp=t,
                ear_avg=0.28,
                mar=0.15,
                au4_ratio=0.25,
                head_pose=HeadPose(pitch=0.0, yaw=0.0, roll=0.0),
                face_detected=True,
            )
            calibrator.update(raw)

        base = calibrator.baseline
        # Variance floors must ensure std >= minimum floors
        self.assertGreaterEqual(base.ear_std, BaselineCalibrator.EAR_MIN_STD)
        self.assertGreaterEqual(base.mar_std, BaselineCalibrator.MAR_MIN_STD)
        self.assertGreaterEqual(base.au4_std, BaselineCalibrator.AU4_MIN_STD)
        self.assertGreaterEqual(base.pitch_std, BaselineCalibrator.POSE_MIN_STD)

    def test_online_drift_adaptation(self) -> None:
        """Verifies that subtle ambient shifts adjust baseline slowly over time."""
        calibrator = BaselineCalibrator(target_duration_sec=1.0)
        calibrator.start()
        for i in range(35):
            calibrator.update(RawFrameFeatures(timestamp=float(i)*0.04, ear_avg=0.28, mar=0.15, au4_ratio=0.25))

        self.assertTrue(calibrator.is_calibrated)
        initial_ear = calibrator.baseline.ear_mean

        # Slowly shifted lighting causes resting EAR to read 0.30
        shifted_raw = RawFrameFeatures(timestamp=100.0, ear_avg=0.30, mar=0.15, au4_ratio=0.25)
        for _ in range(500):
            calibrator.adapt_drift(shifted_raw, drift_alpha=0.001)

        # Baseline should smoothly shift towards 0.30
        self.assertGreater(calibrator.baseline.ear_mean, initial_ear)


if __name__ == "__main__":
    unittest.main()
