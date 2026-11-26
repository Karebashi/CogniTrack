"""OpenCV HUD overlay for CogniTrack."""

from typing import Dict, Optional, Tuple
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
    def __init__(
        self,
        show_mesh: bool = False,
        privacy_mode: bool = False,
    ) -> None:
        self.show_mesh = show_mesh
        self.privacy_mode = privacy_mode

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
        h, w, _ = frame_bgr.shape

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

        if self.show_mesh and landmarks_px is not None and not self.privacy_mode:
            self._draw_landmarks(display_frame, landmarks_px)

        panel_w = 340
        overlay = display_frame.copy()
        cv2.rectangle(
            overlay,
            (w - panel_w, 0),
            (w, h),
            COLOR_BACKGROUND,
            -1,
        )
        cv2.addWeighted(overlay, 0.85, display_frame, 0.15, 0, display_frame)

        cv2.line(
            display_frame,
            (w - panel_w, 0),
            (w - panel_w, h),
            (60, 60, 65),
            1,
            cv2.LINE_AA,
        )

        self._draw_header(display_frame, w - panel_w + 15, 30, fps)
        self._draw_state_badge(display_frame, w - panel_w + 15, 75, panel_w - 30, state_result)

        y_cursor = 150
        if calibration_progress < 1.0:
            y_cursor = self._draw_calibration_bar(
                display_frame, w - panel_w + 15, y_cursor, panel_w - 30, calibration_progress
            )

        y_cursor = self._draw_probabilities(
            display_frame, w - panel_w + 15, y_cursor, panel_w - 30, state_result
        )
        y_cursor = self._draw_biometrics(
            display_frame, w - panel_w + 15, y_cursor, panel_w - 30, raw, norm
        )
        y_cursor = self._draw_window_stats(
            display_frame, w - panel_w + 15, y_cursor, panel_w - 30, window
        )
        self._draw_diagnosis_banner(display_frame, w - panel_w, h, state_result)

        return display_frame

    def _draw_header(self, frame: np.ndarray, x: int, y: int, fps: float) -> None:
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
        color = self.state_colors.get(state_result.state, (100, 100, 100))
        cv2.rectangle(frame, (x, y), (x + width, y + 45), color, -1, cv2.LINE_AA)
        cv2.rectangle(frame, (x, y), (x + width, y + 45), (255, 255, 255), 1, cv2.LINE_AA)

        text = state_result.state.label_es.upper()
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
        cv2.rectangle(frame, (x, y + 8), (x + width, y + 20), (50, 50, 50), -1)
        fill_w = int(width * progress)
        cv2.rectangle(frame, (x, y + 8), (x + fill_w, y + 20), COLOR_CALIBRATING, -1)
        return y + 38

    def _draw_probabilities(
        self, frame: np.ndarray, x: int, y: int, width: int, state_result: CognitiveStateResult
    ) -> int:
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
            bx = x + 90
            bw = width - 135
            cv2.rectangle(frame, (bx, y + 2), (bx + bw, y + 12), (50, 50, 50), -1)
            fill_len = int(bw * prob)
            cv2.rectangle(frame, (bx, y + 2), (bx + fill_len, y + 12), col, -1)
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
        banner_h = 60
        y_top = h - banner_h
        cv2.rectangle(frame, (0, y_top), (left_limit, h), (18, 18, 20), -1)
        cv2.line(frame, (0, y_top), (left_limit, y_top), (60, 60, 65), 1, cv2.LINE_AA)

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
        for eye_pts in [LEFT_EYE_LANDMARKS, RIGHT_EYE_LANDMARKS]:
            pts = landmarks_px[eye_pts].astype(np.int32)
            cv2.polylines(frame, [pts], isClosed=True, color=(0, 255, 255), thickness=1)

        m_pts = landmarks_px[MOUTH_LANDMARKS["corners"] + MOUTH_LANDMARKS["upper"] + MOUTH_LANDMARKS["lower"]].astype(np.int32)
        cv2.polylines(frame, [m_pts], isClosed=False, color=(255, 100, 255), thickness=1)
