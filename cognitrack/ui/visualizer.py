"""Professional OpenCV HUD visualizer for CogniTrack.
Renders real-time telemetry, calibration status, biometric meters, and explainable AI insights.
"""

from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

from cognitrack.config import (
    COLOR_ACCENT,
    COLOR_BACKGROUND,
    COLOR_BOREDOM,
    COLOR_CALIBRATING,
    COLOR_COGNITIVE_OVERLOAD,
    COLOR_FOCUSED,
    COLOR_TEXT_WHITE,
    LEFT_EYE_LANDMARKS,
    MOUTH_LANDMARKS,
    RIGHT_EYE_LANDMARKS,
)
from cognitrack.data_models import (
    CognitiveState,
    CognitiveStateResult,
    NormalizedFrameFeatures,
    RawFrameFeatures,
    WindowFeatures,
)


class CogniTrackVisualizer:
    """Renders a sleek, high-contrast analytics dashboard over the video stream."""

    def __init__(
        self,
        show_mesh: bool = False,
        privacy_mode: bool = False,
    ) -> None:
        self.show_mesh = show_mesh
        self.privacy_mode = privacy_mode

        # Color mapping by state
        self.state_colors: Dict[CognitiveState, Tuple[int, int, int]] = {
            CognitiveState.FOCUSED: COLOR_FOCUSED,
            CognitiveState.COGNITIVE_OVERLOAD: COLOR_COGNITIVE_OVERLOAD,
            CognitiveState.BOREDOM_DISTRACTION: COLOR_BOREDOM,
            CognitiveState.CALIBRATING: COLOR_CALIBRATING,
            CognitiveState.NO_FACE: (128, 128, 128),
        }

    def render(
        self,
        frame_bgr: np.ndarray,
        raw: RawFrameFeatures,
        norm: NormalizedFrameFeatures,
        window: WindowFeatures,
        state_result: CognitiveStateResult,
        calibration_progress: float,
        fps: float,
        landmarks_px: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Composes and returns the complete HUD frame."""
        h, w, _ = frame_bgr.shape

        # If privacy mode is activated, obscure video with a clean dark background
        if self.privacy_mode:
            display_frame = np.full((h, w, 3), 20, dtype=np.uint8)
            cv2.putText(
                display_frame,
                "[MODO PRIVACIDAD ACTIVO - VIDEO NO VISUALIZADO]",
                (w // 2 - 250, h // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (100, 100, 100),
                1,
                cv2.LINE_AA,
            )
        else:
            display_frame = frame_bgr.copy()

        # Render facial landmark contours if enabled
        if self.show_mesh and landmarks_px is not None and not self.privacy_mode:
            self._draw_landmarks(display_frame, landmarks_px)

        # Draw Side Telemetry Panel
        panel_w = 340
        overlay = display_frame.copy()
        cv2.rectangle(
            overlay,
            (w - panel_w, 0),
            (w, h),
            COLOR_BACKGROUND,
            -1,
        )
        # Alpha blending for smooth glassmorphism look
        cv2.addWeighted(overlay, 0.85, display_frame, 0.15, 0, display_frame)

        # Panel Border
        cv2.line(
            display_frame,
            (w - panel_w, 0),
            (w - panel_w, h),
            (60, 60, 65),
            1,
            cv2.LINE_AA,
        )

        # 1. Header & System Status
        self._draw_header(display_frame, w - panel_w + 15, 30, fps)

        # 2. Main State Indicator (Large Badge)
        self._draw_state_badge(display_frame, w - panel_w + 15, 75, panel_w - 30, state_result)

        # 3. Calibration Progress (if applicable)
        y_cursor = 150
        if calibration_progress < 1.0:
            y_cursor = self._draw_calibration_bar(
                display_frame, w - panel_w + 15, y_cursor, panel_w - 30, calibration_progress
            )

        # 4. Probabilities Breakdown
        y_cursor = self._draw_probabilities(
            display_frame, w - panel_w + 15, y_cursor, panel_w - 30, state_result
        )

        # 5. Instant Biometric Meters (EAR, MAR, AU4, Pose)
        y_cursor = self._draw_biometrics(
            display_frame, w - panel_w + 15, y_cursor, panel_w - 30, raw, norm
        )

        # 6. Temporal Aggregation Stats (Window 15s)
        y_cursor = self._draw_window_stats(
            display_frame, w - panel_w + 15, y_cursor, panel_w - 30, window
        )

        # 7. Bottom Explanatory Diagnosis Bar
        self._draw_diagnosis_banner(display_frame, w - panel_w, h, state_result)

        return display_frame

    def _draw_header(self, frame: np.ndarray, x: int, y: int, fps: float) -> None:
        """Draws project title and system FPS/Privacy indicator."""
        cv2.putText(
            frame,
            "CogniTrack",
            (x, y),
            cv2.FONT_HERSHEY_DUPLEX,
            0.75,
            COLOR_ACCENT,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"FPS: {fps:.1f} | EDGE SECURE",
            (x + 130, y - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (150, 150, 150),
            1,
            cv2.LINE_AA,
        )

    def _draw_state_badge(
        self, frame: np.ndarray, x: int, y: int, width: int, state_result: CognitiveStateResult
    ) -> None:
        """Renders the main prominent state pill."""
        color = self.state_colors.get(state_result.state, (100, 100, 100))
        # Draw background pill
        cv2.rectangle(frame, (x, y), (x + width, y + 45), color, -1, cv2.LINE_AA)
        cv2.rectangle(frame, (x, y), (x + width, y + 45), (255, 255, 255), 1, cv2.LINE_AA)

        # Label
        text = state_result.state.label_es.upper()
        # Scale font down if text is long
        font_scale = 0.42 if len(text) > 22 else 0.48
        cv2.putText(
            frame,
            text,
            (x + 10, y + 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (10, 10, 10),
            2,
            cv2.LINE_AA,
        )

    def _draw_calibration_bar(
        self, frame: np.ndarray, x: int, y: int, width: int, progress: float
    ) -> int:
        """Renders the calibration progress bar."""
        cv2.putText(
            frame,
            f"Calibrando Perfil: {progress*100:.0f}%",
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            COLOR_CALIBRATING,
            1,
            cv2.LINE_AA,
        )
        # Background bar
        cv2.rectangle(frame, (x, y + 8), (x + width, y + 20), (50, 50, 50), -1)
        # Progress fill
        fill_w = int(width * progress)
        cv2.rectangle(frame, (x, y + 8), (x + fill_w, y + 20), COLOR_CALIBRATING, -1)
        return y + 38

    def _draw_probabilities(
        self, frame: np.ndarray, x: int, y: int, width: int, state_result: CognitiveStateResult
    ) -> int:
        """Draws probability bars for each target state."""
        cv2.putText(
            frame,
            "DISTRIBUCION DE ESTADOS",
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (180, 180, 180),
            1,
            cv2.LINE_AA,
        )
        y += 18
        probs = state_result.state_probabilities

        items = [
            ("Enfocado", probs.get(CognitiveState.FOCUSED.value, 0.0), COLOR_FOCUSED),
            ("Sobrecarga", probs.get(CognitiveState.COGNITIVE_OVERLOAD.value, 0.0), COLOR_COGNITIVE_OVERLOAD),
            ("Desinterés", probs.get(CognitiveState.BOREDOM_DISTRACTION.value, 0.0), COLOR_BOREDOM),
        ]

        for label, prob, col in items:
            cv2.putText(
                frame,
                f"{label}:",
                (x, y + 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                COLOR_TEXT_WHITE,
                1,
                cv2.LINE_AA,
            )
            # Bar background
            bx = x + 90
            bw = width - 135
            cv2.rectangle(frame, (bx, y + 2), (bx + bw, y + 12), (50, 50, 50), -1)
            # Bar fill
            fill_len = int(bw * prob)
            cv2.rectangle(frame, (bx, y + 2), (bx + fill_len, y + 12), col, -1)
            # Text %
            cv2.putText(
                frame,
                f"{prob*100:.0f}%",
                (bx + bw + 8, y + 11),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                col,
                1,
                cv2.LINE_AA,
            )
            y += 18

        return y + 10

    def _draw_biometrics(
        self,
        frame: np.ndarray,
        x: int,
        y: int,
        width: int,
        raw: RawFrameFeatures,
        norm: NormalizedFrameFeatures,
    ) -> int:
        """Renders live instant biometric meters."""
        cv2.putText(
            frame,
            "METRICAS INSTANTANEAS",
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (180, 180, 180),
            1,
            cv2.LINE_AA,
        )
        y += 18

        # EAR Meter
        ear_col = (0, 0, 255) if norm.is_eye_closed else COLOR_TEXT_WHITE
        ear_flag = " [PARPADEO]" if norm.is_eye_closed else ""
        cv2.putText(
            frame,
            f"EAR: {raw.ear_avg:.2f}{ear_flag}",
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            ear_col,
            1,
            cv2.LINE_AA,
        )
        y += 16

        # MAR Meter
        mar_col = COLOR_BOREDOM if norm.is_mouth_open else COLOR_TEXT_WHITE
        mar_flag = " [ABIERTA/BOSTEZO]" if norm.is_mouth_open else ""
        cv2.putText(
            frame,
            f"MAR: {raw.mar:.2f}{mar_flag}",
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            mar_col,
            1,
            cv2.LINE_AA,
        )
        y += 16

        # AU4 Brow Tension
        au4_col = COLOR_COGNITIVE_OVERLOAD if norm.is_brow_furrowed else COLOR_TEXT_WHITE
        au4_flag = " [TENSION AU4]" if norm.is_brow_furrowed else ""
        cv2.putText(
            frame,
            f"AU4 (Ceño): z={norm.au4_z:+.1f}{au4_flag}",
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            au4_col,
            1,
            cv2.LINE_AA,
        )
        y += 16

        # Head Pose
        pose = raw.head_pose
        pose_col = COLOR_BOREDOM if norm.is_looking_away else COLOR_TEXT_WHITE
        cv2.putText(
            frame,
            f"Pose: P:{pose.pitch:+.0f}° Y:{pose.yaw:+.0f}° R:{pose.roll:+.0f}°",
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            pose_col,
            1,
            cv2.LINE_AA,
        )
        return y + 22

    def _draw_window_stats(
        self, frame: np.ndarray, x: int, y: int, width: int, window: WindowFeatures
    ) -> int:
        """Renders temporal window statistics."""
        cv2.putText(
            frame,
            f"DINAMICA TEMPORAL ({window.window_duration_sec:.0f}s)",
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (180, 180, 180),
            1,
            cv2.LINE_AA,
        )
        y += 18

        stats = [
            f"Parpadeos/min: {window.blink_rate_bpm:.1f} bpm",
            f"PERCLOS (% cerrado): {window.perclos*100:.1f}%",
            f"Bostezos: {window.yawn_count}",
            f"Tension Ceño AU4: {window.au4_tension_ratio*100:.0f}% tiempo",
            f"Mirada en pantalla: {(1.0-window.off_screen_gaze_ratio)*100:.0f}%",
        ]

        for text in stats:
            cv2.putText(
                frame,
                text,
                (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (220, 220, 220),
                1,
                cv2.LINE_AA,
            )
            y += 16

        return y

    def _draw_diagnosis_banner(
        self, frame: np.ndarray, left_limit: int, h: int, state_result: CognitiveStateResult
    ) -> None:
        """Draws the bottom explanation banner."""
        banner_h = 60
        y_top = h - banner_h
        # Draw dark banner
        cv2.rectangle(frame, (0, y_top), (left_limit, h), (18, 18, 20), -1)
        cv2.line(frame, (0, y_top), (left_limit, y_top), (60, 60, 65), 1, cv2.LINE_AA)

        # Title
        color = self.state_colors.get(state_result.state, (200, 200, 200))
        cv2.putText(
            frame,
            f"DIAGNOSTICO EXPLICABLE: {state_result.diagnosis}",
            (15, y_top + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            color,
            1,
            cv2.LINE_AA,
        )

        # First trigger text
        trigger_text = (
            " | ".join(state_result.triggers[:2])
            if state_result.triggers
            else "Comportamiento nominal."
        )
        cv2.putText(
            frame,
            f"Evidencia: {trigger_text}",
            (15, y_top + 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (180, 180, 180),
            1,
            cv2.LINE_AA,
        )

    def _draw_landmarks(self, frame: np.ndarray, landmarks_px: np.ndarray) -> None:
        """Draws concise facial landmarks mesh overlay."""
        # Draw eyes
        for eye_pts in [LEFT_EYE_LANDMARKS, RIGHT_EYE_LANDMARKS]:
            pts = landmarks_px[eye_pts].astype(np.int32)
            cv2.polylines(frame, [pts], isClosed=True, color=(0, 255, 255), thickness=1)

        # Draw mouth
        m_pts = landmarks_px[MOUTH_LANDMARKS["corners"] + MOUTH_LANDMARKS["upper"] + MOUTH_LANDMARKS["lower"]].astype(np.int32)
        cv2.polylines(frame, [m_pts], isClosed=False, color=(255, 100, 255), thickness=1)
