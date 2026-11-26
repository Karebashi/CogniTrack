import unittest
from cognitrack.core.overload_interceptor import OverloadInterceptor
from cognitrack.data_models import (
    CognitiveState,
    CognitiveStateResult,
    NormalizedFrameFeatures,
    WindowFeatures,
)


class TestOverloadInterceptor(unittest.TestCase):
    def test_overload_threshold_trigger(self) -> None:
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

        for t in range(0, 110, 1):
            triggered = interceptor.update(res_overload, norm_overload, win_overload, timestamp=float(t))
            self.assertFalse(triggered)
            self.assertFalse(interceptor.is_triggered)

        for t in range(110, 122, 1):
            triggered = interceptor.update(res_overload, norm_overload, win_overload, timestamp=float(t))
            if triggered:
                break

        self.assertTrue(interceptor.is_triggered)
        self.assertEqual(len(triggered_events), 1)
        self.assertGreaterEqual(triggered_events[0][0], 120.0)

    def test_leaky_bucket_preserves_accumulation_during_brief_relaxation(self) -> None:
        interceptor = OverloadInterceptor(
            threshold_seconds=120.0,
            fill_rate=1.0,
            leak_rate=0.25,
        )

        res_overload = CognitiveStateResult(state=CognitiveState.COGNITIVE_OVERLOAD, confidence=0.85)
        res_focused = CognitiveStateResult(state=CognitiveState.FOCUSED, confidence=0.90)
        norm_overload = NormalizedFrameFeatures(timestamp=0.0, is_brow_furrowed=True)
        norm_neutral = NormalizedFrameFeatures(timestamp=0.0, is_brow_furrowed=False)
        win_overload = WindowFeatures(blink_rate_bpm=35.0)
        win_neutral = WindowFeatures(blink_rate_bpm=18.0)

        for t in range(0, 61, 1):
            interceptor.update(res_overload, norm_overload, win_overload, timestamp=float(t))
        self.assertAlmostEqual(interceptor.accumulated_overload_sec, 60.0, delta=1.5)

        for t in range(61, 65, 1):
            interceptor.update(res_focused, norm_neutral, win_neutral, timestamp=float(t))

        self.assertGreater(interceptor.accumulated_overload_sec, 55.0)
        self.assertLess(interceptor.accumulated_overload_sec, 60.0)

    def test_snooze_functionality(self) -> None:
        interceptor = OverloadInterceptor(threshold_seconds=10.0)
        interceptor.snooze(duration_seconds=300.0)

        res_overload = CognitiveStateResult(state=CognitiveState.COGNITIVE_OVERLOAD, confidence=0.95)
        norm = NormalizedFrameFeatures(timestamp=0.0, is_brow_furrowed=True)
        win = WindowFeatures(blink_rate_bpm=35.0)

        triggered = interceptor.update(res_overload, norm, win, timestamp=10.0)
        self.assertFalse(triggered)


if __name__ == "__main__":
    unittest.main()
