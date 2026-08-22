"""Integration test using synthetic temporal telemetry to validate the entire CogniTrack pipeline."""

import unittest
import numpy as np

from cognitrack.core.calibrator import BaselineCalibrator
from cognitrack.core.classifier import CognitiveClassifier
from cognitrack.core.temporal_aggregator import TemporalAggregator
from cognitrack.data_models import CognitiveState, HeadPose, RawFrameFeatures
from cognitrack.ui.visualizer import CogniTrackVisualizer


class TestPipelineSynthetic(unittest.TestCase):
    """Integration test suite executing multi-state synthetic sessions."""

    def test_full_pipeline_synthetic_simulation(self):
        """Runs a simulated multi-state temporal stream through the entire processing pipeline."""
        calibrator = BaselineCalibrator(target_duration_sec=1.0)
        aggregator = TemporalAggregator(window_duration_sec=5.0)
        classifier = CognitiveClassifier()
        visualizer = CogniTrackVisualizer(show_mesh=False, privacy_mode=False)

        calibrator.start()
        t = 1000.0

        # Phase 1: Calibration (35 frames of baseline normal behavior)
        for _ in range(35):
            t += 0.04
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
            norm = calibrator.normalize(raw)
            aggregator.add_frame(raw, norm)
            win = aggregator.get_window_features()

            res = classifier.classify(
                raw=raw,
                norm=norm,
                window=win,
                is_calibrated=calibrator.is_calibrated,
                is_calibrating=calibrator.is_calibrating,
            )

        self.assertTrue(calibrator.is_calibrated)

        # Phase 2: Focused State (60 frames of steady focus)
        for i in range(60):
            t += 0.04
            is_blinking = (i % 30) < 3
            ear = 0.04 if is_blinking else 0.28

            raw = RawFrameFeatures(
                timestamp=t,
                ear_left=ear,
                ear_right=ear,
                ear_avg=ear,
                mar=0.15,
                au4_ratio=0.30,
                head_pose=HeadPose(pitch=0.0, yaw=0.0, roll=0.0),
                face_detected=True,
            )
            calibrator.update(raw)
            norm = calibrator.normalize(raw)
            aggregator.add_frame(raw, norm)
            win = aggregator.get_window_features()

            res = classifier.classify(
                raw=raw,
                norm=norm,
                window=win,
                is_calibrated=calibrator.is_calibrated,
                is_calibrating=calibrator.is_calibrating,
            )

        self.assertEqual(res.state, CognitiveState.FOCUSED)
        self.assertGreater(res.confidence, 0.50)

        # Phase 3: Cognitive Overload Simulation (Furrowed brow + high agitation)
        for i in range(80):
            t += 0.04
            is_blinking = (i % 10) < 2
            ear = 0.04 if is_blinking else 0.28

            raw = RawFrameFeatures(
                timestamp=t,
                ear_left=ear,
                ear_right=ear,
                ear_avg=ear,
                mar=0.16,
                au4_ratio=0.20,
                head_pose=HeadPose(pitch=float(np.sin(i)*5), yaw=float(np.cos(i)*6), roll=8.0),
                face_detected=True,
            )
            calibrator.update(raw)
            norm = calibrator.normalize(raw)
            aggregator.add_frame(raw, norm)
            win = aggregator.get_window_features()

            res = classifier.classify(
                raw=raw,
                norm=norm,
                window=win,
                is_calibrated=calibrator.is_calibrated,
                is_calibrating=calibrator.is_calibrating,
            )

        self.assertEqual(res.state, CognitiveState.COGNITIVE_OVERLOAD)
        self.assertGreater(len(res.triggers), 0)

        # Phase 4: Boredom / Fatigue Simulation
        for _ in range(35):
            t += 0.04
            raw = RawFrameFeatures(
                timestamp=t,
                ear_left=0.18,
                ear_right=0.18,
                ear_avg=0.18,
                mar=0.75,
                au4_ratio=0.30,
                head_pose=HeadPose(pitch=-15.0, yaw=0.0, roll=0.0),
                face_detected=True,
            )
            calibrator.update(raw)
            norm = calibrator.normalize(raw)
            aggregator.add_frame(raw, norm)

        for _ in range(40):
            t += 0.04
            raw = RawFrameFeatures(
                timestamp=t,
                ear_left=0.04,
                ear_right=0.04,
                ear_avg=0.04,
                mar=0.14,
                au4_ratio=0.30,
                head_pose=HeadPose(pitch=-20.0, yaw=26.0, roll=0.0),
                face_detected=True,
            )
            calibrator.update(raw)
            norm = calibrator.normalize(raw)
            aggregator.add_frame(raw, norm)
            win = aggregator.get_window_features()

            res = classifier.classify(
                raw=raw,
                norm=norm,
                window=win,
                is_calibrated=calibrator.is_calibrated,
                is_calibrating=calibrator.is_calibrating,
            )

        self.assertEqual(res.state, CognitiveState.BOREDOM_DISTRACTION)
        self.assertGreater(res.confidence, 0.50)

        # Phase 5: Test UI HUD Rendering on synthetic frame
        synthetic_frame = np.full((720, 1280, 3), 40, dtype=np.uint8)
        rendered_hud = visualizer.render(
            frame_bgr=synthetic_frame,
            raw=raw,
            norm=norm,
            window=win,
            state_result=res,
            calibration_progress=1.0,
            fps=30.0,
            landmarks_px=None,
        )
        self.assertEqual(rendered_hud.shape, (720, 1280, 3))
        self.assertEqual(rendered_hud.dtype, np.uint8)


if __name__ == "__main__":
    unittest.main()
