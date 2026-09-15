"""Unit tests for DisengagementInterceptor prolonged boredom/fatigue tracking and note-taking distinction."""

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
    """Test suite for DisengagementInterceptor Leaky Bucket accumulator and note-taking exclusion."""

    def test_disengagement_threshold_trigger(self) -> None:
        """Verifies that reaching continuous disengagement duration triggers reactivation alert."""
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

        # Feed 80 seconds -> should not trigger yet
        for t in range(0, 80, 1):
            triggered = interceptor.update(res_boredom, norm_disengaged, win_disengaged, timestamp=float(t))
            self.assertFalse(triggered)
            self.assertFalse(interceptor.is_triggered)

        # Reach 90+ seconds -> should trigger
        for t in range(80, 93, 1):
            triggered = interceptor.update(res_boredom, norm_disengaged, win_disengaged, timestamp=float(t))
            if triggered:
                break

        self.assertTrue(interceptor.is_triggered)
        self.assertEqual(len(triggered_events), 1)
        self.assertGreaterEqual(triggered_events[0][0], 90.0)

    def test_note_taking_in_notebook_does_not_accumulate_disengagement(self) -> None:
        """Verifies that writing in a notebook (head down, eyes open, facing desk) is not treated as disengagement."""
        calibrator = BaselineCalibrator(target_duration_sec=1.0)
        # Establish simple baseline
        calibrator.start()
        for i in range(20):
            calibrator.update(RawFrameFeatures(timestamp=float(i), ear_avg=0.28, mar=0.15, au4_ratio=0.25))

        # Student looks down to write on notebook: Pitch = -18 deg, Yaw = 0 deg, Eyes open, MAR normal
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

        # Feed 100 seconds of active note-taking
        for t in range(100):
            interceptor.update(res_focused, norm_writing, win_writing, timestamp=float(t))

        # Accumulated boredom must remain 0
        self.assertEqual(interceptor.accumulated_boredom_sec, 0.0)
        self.assertFalse(interceptor.is_triggered)

    def test_leaky_bucket_drain_during_focused_study(self) -> None:
        """Verifies that attentive focused study gently drains accumulated fatigue."""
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

        # Accumulate 40s of fatigue
        for t in range(0, 41, 1):
            interceptor.update(res_boredom, norm_dis, win_dis, timestamp=float(t))
        self.assertAlmostEqual(interceptor.accumulated_boredom_sec, 40.0, delta=1.5)

        # 8 seconds of focused study -> should drain ~2.0s
        for t in range(41, 49, 1):
            interceptor.update(res_focused, norm_foc, win_foc, timestamp=float(t))

        self.assertGreater(interceptor.accumulated_boredom_sec, 35.0)
        self.assertLess(interceptor.accumulated_boredom_sec, 40.0)


if __name__ == "__main__":
    unittest.main()
