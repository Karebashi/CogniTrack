"""Unit and integration tests for SessionManager and human-friendly CSV report generation."""

import os
import shutil
import tempfile
import unittest
from pathlib import Path

from cognitrack.core.session_manager import SessionManager, SessionRecord, SessionSummary
from cognitrack.data_models import (
    CognitiveState,
    CognitiveStateResult,
    HeadPose,
    NormalizedFrameFeatures,
    RawFrameFeatures,
    WindowFeatures,
)


class TestSessionManager(unittest.TestCase):
    """Test suite for session tracking, metrics aggregation, and CSV export."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp(prefix="cognitrack_test_reports_")
        self.session_manager = SessionManager(
            output_dir=self.temp_dir,
            sample_interval_sec=0.01,  # Fast sampling for tests
        )

    def tearDown(self) -> None:
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_calibrating_frames_are_excluded_from_session(self) -> None:
        """Verifies that frames in CALIBRATING state are strictly ignored from session logs."""
        self.session_manager.start_session()

        raw = RawFrameFeatures(timestamp=100.0, ear_avg=0.28, mar=0.15, au4_ratio=0.25)
        norm = NormalizedFrameFeatures(timestamp=100.0)
        win = WindowFeatures()
        res_calib = CognitiveStateResult(state=CognitiveState.CALIBRATING, confidence=1.0)

        # Feed 20 calibrating frames
        for _ in range(20):
            self.session_manager.record_frame(raw, norm, win, res_calib)

        # Records must be 0
        self.assertEqual(self.session_manager.get_record_count(), 0)

        # Feed 1 post-calibration focused frame
        res_foc = CognitiveStateResult(state=CognitiveState.FOCUSED, confidence=0.95)
        self.session_manager.record_frame(raw, norm, win, res_foc)

        # Only the focused frame is recorded
        self.assertEqual(self.session_manager.get_record_count(), 1)

    def test_session_lifecycle_and_recording(self) -> None:
        """Verifies session lifecycle from start to frame recording to stopping."""
        self.session_manager.start_session()
        self.assertTrue(self.session_manager.is_active)
        self.assertEqual(self.session_manager.get_record_count(), 0)

        t = 1000.0
        # Phase 1: Record 10 focused frames
        for _ in range(10):
            t += 0.05
            raw = RawFrameFeatures(
                timestamp=t,
                ear_left=0.28,
                ear_right=0.28,
                ear_avg=0.28,
                mar=0.15,
                au4_ratio=0.28,
                head_pose=HeadPose(pitch=0.0, yaw=0.0, roll=0.0),
                face_detected=True,
            )
            norm = NormalizedFrameFeatures(
                timestamp=t,
                ear_z=0.1,
                mar_z=0.0,
                au4_z=0.2,
                is_eye_closed=False,
                is_mouth_open=False,
                is_brow_furrowed=False,
                is_looking_away=False,
            )
            win = WindowFeatures(
                window_duration_sec=15.0,
                blink_rate_bpm=18.0,
                perclos=0.04,
                yawn_count=0,
                au4_tension_ratio=0.0,
                off_screen_gaze_ratio=0.0,
            )
            res = CognitiveStateResult(
                state=CognitiveState.FOCUSED,
                confidence=0.92,
                diagnosis="Atención óptima y alineada a pantalla.",
            )
            self.session_manager.record_frame(raw, norm, win, res)

        self.assertGreater(self.session_manager.get_record_count(), 0)
        self.assertGreaterEqual(self.session_manager.get_elapsed_seconds(), 0.0)

        # Stop session and verify summary
        summary = self.session_manager.stop_session(auto_export=True)
        self.assertFalse(self.session_manager.is_active)
        self.assertIsInstance(summary, SessionSummary)
        self.assertEqual(summary.dominant_state, "Concentrado / Enfocado")
        self.assertGreaterEqual(summary.focused_pct, 90.0)
        self.assertGreaterEqual(summary.avg_attention_score, 80.0)
        self.assertTrue(os.path.exists(summary.csv_export_path))

    def test_multi_state_session_summary_breakdown(self) -> None:
        """Tests distribution calculation with a mix of Focused, Overload, and Boredom states."""
        self.session_manager.start_session()
        t = 2000.0

        def make_sample(state: CognitiveState, furrowed: bool, yawn: int, off_screen: float):
            nonlocal t
            t += 0.05
            raw = RawFrameFeatures(timestamp=t, ear_avg=0.25, mar=0.20, au4_ratio=0.25)
            norm = NormalizedFrameFeatures(
                timestamp=t,
                is_eye_closed=False,
                is_mouth_open=False,
                is_brow_furrowed=furrowed,
                is_looking_away=(off_screen > 0.3),
            )
            win = WindowFeatures(
                blink_rate_bpm=20.0,
                perclos=0.05,
                yawn_count=yawn,
                off_screen_gaze_ratio=off_screen,
            )
            res = CognitiveStateResult(state=state, confidence=0.85, diagnosis="Test state")
            self.session_manager.record_frame(raw, norm, win, res)

        # 6 Focused samples
        for _ in range(6):
            make_sample(CognitiveState.FOCUSED, furrowed=False, yawn=0, off_screen=0.0)

        # 3 Overload samples
        for _ in range(3):
            make_sample(CognitiveState.COGNITIVE_OVERLOAD, furrowed=True, yawn=0, off_screen=0.0)

        # 1 Boredom sample with yawn
        for _ in range(1):
            make_sample(CognitiveState.BOREDOM_DISTRACTION, furrowed=False, yawn=2, off_screen=0.5)

        summary = self.session_manager.stop_session(auto_export=True)
        self.assertEqual(summary.total_records, 10)
        self.assertEqual(summary.focused_pct, 60.0)
        self.assertEqual(summary.overload_pct, 30.0)
        self.assertEqual(summary.boredom_pct, 10.0)
        self.assertEqual(summary.total_yawns, 2)
        self.assertGreater(len(summary.recommendations), 0)

    def test_csv_file_structure_and_human_readability(self) -> None:
        """Verifies that the generated CSV report is clean, correctly formatted in Spanish,
        and contains the executive summary header and descriptive data rows.
        """
        self.session_manager.start_session()
        t = 3000.0

        raw = RawFrameFeatures(timestamp=t, ear_avg=0.27, mar=0.14, au4_ratio=0.26)
        norm = NormalizedFrameFeatures(timestamp=t, is_brow_furrowed=False, is_looking_away=False)
        win = WindowFeatures(blink_rate_bpm=16.5, yawn_count=1, off_screen_gaze_ratio=0.0)
        res = CognitiveStateResult(
            state=CognitiveState.FOCUSED,
            confidence=0.95,
            diagnosis="Enfoque alto y estable.",
        )
        self.session_manager.record_frame(raw, norm, win, res)

        csv_file = self.session_manager.export_to_csv()
        self.assertTrue(csv_file.exists())

        # Read CSV content
        with open(csv_file, mode="r", encoding="utf-8-sig") as f:
            content = f.read()

        # Check Executive Summary markers
        self.assertIn("REPORTE ANALÍTICO COGNITRACK", content)
        self.assertIn("RESUMEN EJECUTIVO DE LA SESIÓN", content)
        self.assertIn("DISTRIBUCIÓN DEL TIEMPO POR ESTADO COGNITIVO", content)
        self.assertIn("Concentrado / Enfocado", content)
        self.assertIn("REGISTRO DETALLADO MINUTO A MINUTO", content)


if __name__ == "__main__":
    unittest.main()
