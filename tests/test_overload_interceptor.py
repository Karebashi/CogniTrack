"""Unit tests for OverloadInterceptor continuous overload tracking and Leaky Bucket accumulator."""

import unittest
from cognitrack.core.overload_interceptor import OverloadInterceptor
from cognitrack.data_models import (
    CognitiveState,
    CognitiveStateResult,
    NormalizedFrameFeatures,
    WindowFeatures,
)


class TestOverloadInterceptor(unittest.TestCase):
    """Test suite for OverloadInterceptor with Leaky Bucket anti-jitter mechanics."""

    def test_overload_threshold_trigger(self) -> None:
        """Verifies that reaching continuous overload duration triggers auto-pause callback."""
        triggered_events = []

        def on_triggered(duration: float, triggers: list):
            triggered_events.append((duration, triggers))

        interceptor = OverloadInterceptor(
            threshold_seconds=120.0,
            fill_rate=1.0,
            leak_rate=0.25,
            on_overload_triggered=on_triggered,
        )

        res_overload = CognitiveStateResult(
            state=CognitiveState.COGNITIVE_OVERLOAD,
            confidence=0.9,
            triggers=["Tensión sostenida en ceño (AU4)"],
        )
        norm_overload = NormalizedFrameFeatures(timestamp=0.0, is_brow_furrowed=True)
        win_overload = WindowFeatures(blink_rate_bpm=36.0, au4_tension_ratio=0.5)

        # Feed 110 seconds of overload
        for t in range(0, 110, 1):
            triggered = interceptor.update(res_overload, norm_overload, win_overload, timestamp=float(t))
            self.assertFalse(triggered)
            self.assertFalse(interceptor.is_triggered)

        # Reach 120 seconds -> should trigger
        for t in range(110, 122, 1):
            triggered = interceptor.update(res_overload, norm_overload, win_overload, timestamp=float(t))
            if triggered:
                break

        self.assertTrue(interceptor.is_triggered)
        self.assertEqual(len(triggered_events), 1)
        self.assertGreaterEqual(triggered_events[0][0], 120.0)

    def test_leaky_bucket_preserves_accumulation_during_brief_relaxation(self) -> None:
        """Verifies that brief focused/relaxed frames do NOT abruptly reset the 120s counter to 0."""
        interceptor = OverloadInterceptor(
            threshold_seconds=120.0,
            fill_rate=1.0,
            leak_rate=0.25,  # 1 second of calm drains only 0.25s
        )

        res_overload = CognitiveStateResult(state=CognitiveState.COGNITIVE_OVERLOAD, confidence=0.85)
        res_focused = CognitiveStateResult(state=CognitiveState.FOCUSED, confidence=0.90)
        norm_overload = NormalizedFrameFeatures(timestamp=0.0, is_brow_furrowed=True)
        norm_neutral = NormalizedFrameFeatures(timestamp=0.0, is_brow_furrowed=False)
        win_overload = WindowFeatures(blink_rate_bpm=35.0)
        win_neutral = WindowFeatures(blink_rate_bpm=18.0)

        # Accumulate 60 seconds of overload
        for t in range(0, 61, 1):
            interceptor.update(res_overload, norm_overload, win_overload, timestamp=float(t))
        self.assertAlmostEqual(interceptor.accumulated_overload_sec, 60.0, delta=1.5)

        # 4 seconds of focused relaxation
        for t in range(61, 65, 1):
            interceptor.update(res_focused, norm_neutral, win_neutral, timestamp=float(t))

        # Counter should only have leaked ~1.0 second (0.25 * 4), remaining around ~59 seconds (NOT 0!)
        self.assertGreater(interceptor.accumulated_overload_sec, 55.0)
        self.assertLess(interceptor.accumulated_overload_sec, 60.0)

    def test_snooze_functionality(self) -> None:
        """Verifies that snoozing pauses overload detection for the specified duration."""
        interceptor = OverloadInterceptor(threshold_seconds=10.0)
        interceptor.snooze(duration_seconds=300.0)

        res_overload = CognitiveStateResult(state=CognitiveState.COGNITIVE_OVERLOAD, confidence=0.95)
        norm = NormalizedFrameFeatures(timestamp=0.0, is_brow_furrowed=True)
        win = WindowFeatures(blink_rate_bpm=35.0)

        # Feed overload during snooze -> no trigger
        triggered = interceptor.update(res_overload, norm, win, timestamp=10.0)
        self.assertFalse(triggered)


if __name__ == "__main__":
    unittest.main()
