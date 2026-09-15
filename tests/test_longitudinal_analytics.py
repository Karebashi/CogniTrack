"""Unit tests for LongitudinalAnalyticsEngine and Study Assistant analytical reports."""

import unittest
from cognitrack.core.longitudinal_analytics import LongitudinalAnalyticsEngine
from cognitrack.core.session_manager import SessionRecord
from cognitrack.data_models import CognitiveState


class TestLongitudinalAnalytics(unittest.TestCase):
    """Test suite for longitudinal analysis and phase-by-phase narrative generation."""

    def test_chronological_peak_and_fatigue_detection(self) -> None:
        """Verifies identification of concentration peak in first 25 minutes and fatigue onset at minute 40."""
        engine = LongitudinalAnalyticsEngine()
        records = []

        # 60 minutes session (sampled every 10 seconds = 360 records)
        for sec in range(0, 3600, 10):
            mins = sec / 60.0
            if mins <= 25.0:
                # High focus period
                state = CognitiveState.FOCUSED.value
                att = 88.0
                bpm = 18.0
                yawn = 0
            elif 25.0 < mins <= 40.0:
                # Moderate focus with occasional overload
                state = CognitiveState.COGNITIVE_OVERLOAD.value if (sec % 30 == 0) else CognitiveState.FOCUSED.value
                att = 74.0
                bpm = 22.0
                yawn = 0
            else:
                # Fatigue / disengagement from min 40 onwards
                state = CognitiveState.BOREDOM_DISTRACTION.value
                att = 45.0
                bpm = 12.0
                yawn = 2

            records.append(
                SessionRecord(
                    timestamp=1000.0 + sec,
                    elapsed_sec=float(sec),
                    time_str=f"{int(mins):02d}:{int(sec%60):02d}",
                    state_code=state,
                    state_label_es=state,
                    attention_pct=att,
                    attention_rating="Test",
                    blink_rate_bpm=bpm,
                    blink_rating="Test",
                    yawn_count=yawn,
                    facial_tension_label="Test",
                    gaze_direction_label="Test",
                    diagnosis="Test diagnosis",
                )
            )

        report = engine.analyze_session(records=records, total_duration_sec=3600.0)

        # Assertions
        self.assertIn("pico de concentración", report.narrative_summary.lower())
        self.assertIn("25", report.narrative_summary)
        self.assertIn("fatiga", report.narrative_summary.lower())
        self.assertIn("40", report.narrative_summary)
        self.assertIn("Recomendación:", report.narrative_summary)
        self.assertIn("30 min", report.narrative_summary)
        self.assertGreaterEqual(report.recommended_block_minutes, 20)
        self.assertLessEqual(report.recommended_block_minutes, 45)
        self.assertGreater(len(report.timeline_segments), 0)


if __name__ == "__main__":
    unittest.main()
