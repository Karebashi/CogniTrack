import unittest
from cognitrack.core.calibrator import BaselineCalibrator
from cognitrack.core.disengagement_interceptor import DisengagementInterceptor
from cognitrack.data_models import (
    CognitiveState,
    CognitiveStateResult,
    HeadPose,
    NormalizedFrameFeatures,
    RawFrameFeatures,
    WindowFeatures,
)


class TestDisengagementInterceptor(unittest.TestCase):
    def test_disengagement_threshold_trigger(self) -> None:
        triggered_events = []

        def on_triggered(duration: float, triggers: list):
            triggered_events.append((duration, triggers))

        interceptor = DisengagementInterceptor(
            threshold_seconds=90.0,
            fill_rate=1.0,
            leak_rate=0.25,
            on_disengagement_triggered=on_triggered,
        )

        res_boredom = CognitiveStateResult(
            state=CognitiveState.BOREDOM_DISTRACTION,
            confidence=0.92,
            triggers=["PERCLOS elevado y mirada desviada"],
        )
        norm_disengaged = NormalizedFrameFeatures(timestamp=0.0, is_looking_away=True, is_note_taking=False)
        win_disengaged = WindowFeatures(perclos=0.18, off_screen_gaze_ratio=0.55)

        for t in range(0, 80, 1):
            triggered = interceptor.update(res_boredom, norm_disengaged, win_disengaged, timestamp=float(t))
            self.assertFalse(triggered)
            self.assertFalse(interceptor.is_triggered)

        for t in range(80, 93, 1):
            triggered = interceptor.update(res_boredom, norm_disengaged, win_disengaged, timestamp=float(t))
            if triggered:
                break

        self.assertTrue(interceptor.is_triggered)
        self.assertEqual(len(triggered_events), 1)
        self.assertGreaterEqual(triggered_events[0][0], 90.0)

    def test_note_taking_in_notebook_does_not_accumulate_disengagement(self) -> None:
        calibrator = BaselineCalibrator(target_duration_sec=1.0)
        calibrator.start()
        for i in range(20):
            calibrator.update(RawFrameFeatures(timestamp=float(i), ear_avg=0.28, mar=0.15, au4_ratio=0.25))

        raw_writing = RawFrameFeatures(
            timestamp=100.0,
            ear_avg=0.28,
            mar=0.15,
            au4_ratio=0.25,
            head_pose=HeadPose(pitch=-18.0, yaw=0.0, roll=0.0),
        )
        norm_writing = calibrator.normalize(raw_writing)
        self.assertTrue(norm_writing.is_note_taking)
        self.assertFalse(norm_writing.is_looking_away)

        interceptor = DisengagementInterceptor(threshold_seconds=90.0)
        res_focused = CognitiveStateResult(state=CognitiveState.FOCUSED, confidence=0.95)
        win_writing = WindowFeatures(note_taking_ratio=1.0, perclos=0.02, yawn_count=0)

        for t in range(100):
            interceptor.update(res_focused, norm_writing, win_writing, timestamp=float(t))

        self.assertEqual(interceptor.accumulated_boredom_sec, 0.0)
        self.assertFalse(interceptor.is_triggered)

    def test_leaky_bucket_drain_during_focused_study(self) -> None:
        interceptor = DisengagementInterceptor(
            threshold_seconds=90.0,
            fill_rate=1.0,
            leak_rate=0.25,
        )

        res_boredom = CognitiveStateResult(state=CognitiveState.BOREDOM_DISTRACTION, confidence=0.88)
        res_focused = CognitiveStateResult(state=CognitiveState.FOCUSED, confidence=0.90)
        norm_dis = NormalizedFrameFeatures(timestamp=0.0, is_looking_away=True)
        norm_foc = NormalizedFrameFeatures(timestamp=0.0, is_looking_away=False)
        win_dis = WindowFeatures(perclos=0.16)
        win_foc = WindowFeatures(perclos=0.03, off_screen_gaze_ratio=0.05)

        for t in range(0, 41, 1):
            interceptor.update(res_boredom, norm_dis, win_dis, timestamp=float(t))
        self.assertAlmostEqual(interceptor.accumulated_boredom_sec, 40.0, delta=1.5)

        for t in range(41, 49, 1):
            interceptor.update(res_focused, norm_foc, win_foc, timestamp=float(t))

        self.assertGreater(interceptor.accumulated_boredom_sec, 35.0)
        self.assertLess(interceptor.accumulated_boredom_sec, 40.0)


if __name__ == "__main__":
    unittest.main()
