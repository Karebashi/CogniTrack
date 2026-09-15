"""High-Performance CustomTkinter Graphical User Interface for CogniTrack.
Uses a multithreaded Producer-Consumer architecture to run the Computer Vision pipeline
at maximum native hardware FPS (30-60 FPS) without blocking the UI thread.
Integrates non-blocking acoustic cues (SoundAlertManager), continuous overload auto-pause,
prolonged disengagement/fatigue alerts, longitudinal assistant reporting, and teacher cohort analytics.
"""

import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import customtkinter as ctk
import cv2
import numpy as np
from PIL import Image, ImageTk

from cognitrack.config import (
    DEFAULT_CALIBRATION_DURATION_SEC,
    DEFAULT_WINDOW_DURATION_SEC,
    FACE_OVAL_INDICES,
    LEFT_EYE_CONTOUR_INDICES,
    LEFT_EYEBROW_INDICES,
    LIPS_OUTER_INDICES,
    NOSE_BRIDGE_INDICES,
    RIGHT_EYE_CONTOUR_INDICES,
    RIGHT_EYEBROW_INDICES,
)
from cognitrack.core.calibrator import BaselineCalibrator
from cognitrack.core.classifier import CognitiveClassifier
from cognitrack.core.disengagement_interceptor import DisengagementInterceptor
from cognitrack.core.face_mesh_engine import FaceMeshEngine
from cognitrack.core.feature_extractor import FeatureExtractor
from cognitrack.core.overload_interceptor import OverloadInterceptor
from cognitrack.core.session_manager import SessionManager, SessionSummary
from cognitrack.core.sound_alert_manager import SoundAlertManager
from cognitrack.core.temporal_aggregator import TemporalAggregator
from cognitrack.data_models import (
    CognitiveState,
    CognitiveStateResult,
    HeadPose,
    NormalizedFrameFeatures,
    RawFrameFeatures,
    WindowFeatures,
)
from cognitrack.ui.cogni_pause_dialog import CogniPauseDialog
from cognitrack.ui.cogni_reactivation_dialog import CogniReactivationDialog
from cognitrack.ui.pedagogical_dashboard import PedagogicalAnalyticsWindow
from cognitrack.ui.session_summary_dialog import SessionSummaryWindow


@dataclass
class VisionPayload:
    """Thread-safe container holding processed frame image and telemetry."""
    pil_image: Optional[Image.Image]
    raw: RawFrameFeatures
    norm: NormalizedFrameFeatures
    window: WindowFeatures
    state_result: CognitiveStateResult
    calib_progress: float
    fps: float
    is_simulation: bool


class VisionWorker(threading.Thread):
    """Background worker thread continuously capturing and analyzing video frames."""

    def __init__(
        self,
        source_name: str,
        show_mesh: bool,
        privacy_mode: bool,
        session_manager: Optional[SessionManager] = None,
        target_calib_sec: float = DEFAULT_CALIBRATION_DURATION_SEC,
        target_win_sec: float = DEFAULT_WINDOW_DURATION_SEC,
    ) -> None:
        super().__init__(daemon=True)
        self.source_name = source_name
        self.show_mesh = show_mesh
        self.privacy_mode = privacy_mode
        self.session_manager = session_manager
        self.running = True

        # Pipeline Engines with adaptive smoothing
        self.mesh_engine = FaceMeshEngine(refine_landmarks=True, enable_smoothing=True)
        self.extractor = FeatureExtractor()
        self.calibrator = BaselineCalibrator(target_duration_sec=target_calib_sec)
        self.aggregator = TemporalAggregator(window_duration_sec=target_win_sec)
        self.classifier = CognitiveClassifier()

        self.cap: Optional[cv2.VideoCapture] = None
        self.use_simulation: bool = False
        self._sim_step: int = 0

        # Latest result storage
        self.latest_payload: Optional[VisionPayload] = None
        self._lock = threading.Lock()

        # FPS Tracker
        self._fps_start = time.time()
        self._fps_count = 0
        self.fps = 0.0

        # Target display dimensions for fast OpenCV resizing
        self.display_w = 640
        self.display_h = 480

        self._init_camera()

    def _init_camera(self) -> None:
        """Initializes the camera device or sets up simulation mode."""
        if self.source_name == "Modo Simulación Demo":
            self.use_simulation = True
            self.calibrator.start()
            return

        self.use_simulation = False
        if "DSHOW" in self.source_name:
            self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        elif "Cámara 1" in self.source_name:
            self.cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
            if not self.cap.isOpened():
                self.cap = cv2.VideoCapture(1)
        else:
            self.cap = cv2.VideoCapture(0)

        if not self.cap.isOpened():
            self.use_simulation = True
            self.calibrator.start()
            return

        # Configure fast MJPG camera stream for lowest latency and high FPS
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)

        self.calibrator.start()

    def recalibrate(self) -> None:
        """Restarts baseline calibration safely."""
        with self._lock:
            self.calibrator.start()
            self.aggregator.reset()
            self.classifier.reset()
            self.mesh_engine.reset_smoothing()
            if self.session_manager is not None:
                self.session_manager.is_active = False

    def set_display_size(self, w: int, h: int) -> None:
        """Updates desired display resolution for SIMD hardware resizing."""
        if w > 100 and h > 100:
            self.display_w = w
            self.display_h = h

    def run(self) -> None:
        """Continuous high-frequency processing loop."""
        failed_count = 0

        while self.running:
            now = time.time()
            self._fps_count += 1
            dt = now - self._fps_start
            if dt >= 0.5:
                self.fps = float(self._fps_count / dt)
                self._fps_count = 0
                self._fps_start = now

            if self.use_simulation:
                frame, lms, raw = self._generate_simulation(now)
            else:
                if self.cap is None or not self.cap.isOpened():
                    time.sleep(0.01)
                    continue

                ret, frame = self.cap.read()
                if not ret or frame is None:
                    failed_count += 1
                    if failed_count > 15:
                        self.use_simulation = True
                        self.calibrator.start()
                    time.sleep(0.005)
                    continue

                h, w, _ = frame.shape
                # High-fidelity FaceMesh extraction with temporal stabilization
                lms, _ = self.mesh_engine.process_frame(frame)

                raw = self.extractor.extract_features(
                    landmarks_px=lms,
                    image_shape=(h, w),
                    timestamp=now,
                )

            # 1. Pipeline Steps
            self.calibrator.update(raw)
            norm = self.calibrator.normalize(raw)
            if self.calibrator.is_calibrated:
                self.calibrator.adapt_drift(raw)
            self.aggregator.add_frame(raw, norm)
            win = self.aggregator.get_window_features()

            state_res = self.classifier.classify(
                raw=raw,
                norm=norm,
                window=win,
                is_calibrated=self.calibrator.is_calibrated,
                is_calibrating=self.calibrator.is_calibrating,
            )

            # Record telemetry point in active session only when post-calibration detection is active
            if self.session_manager is not None:
                if self.calibrator.is_calibrated and not self.calibrator.is_calibrating:
                    if not self.session_manager.is_active:
                        self.session_manager.start_session()
                    self.session_manager.record_frame(
                        raw=raw,
                        norm=norm,
                        window=win,
                        state_result=state_res,
                    )

            # 2. Fast OpenCV Video Rendering
            display_bgr = self._render_frame(frame, lms, norm)

            # Resize with optimized OpenCV SIMD before converting to PIL
            if display_bgr.shape[1] != self.display_w or display_bgr.shape[0] != self.display_h:
                display_bgr = cv2.resize(
                    display_bgr, (self.display_w, self.display_h), interpolation=cv2.INTER_LINEAR
                )

            display_rgb = cv2.cvtColor(display_bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(display_rgb)

            # 3. Publish Latest Payload
            payload = VisionPayload(
                pil_image=pil_img,
                raw=raw,
                norm=norm,
                window=win,
                state_result=state_res,
                calib_progress=self.calibrator.progress,
                fps=self.fps,
                is_simulation=self.use_simulation,
            )

            with self._lock:
                self.latest_payload = payload

            # Small yield to prevent CPU thread starvation
            time.sleep(0.001)

        self._cleanup()

    def _render_frame(
        self,
        frame_bgr: np.ndarray,
        landmarks_px: Optional[np.ndarray],
        norm: Optional[NormalizedFrameFeatures] = None,
    ) -> np.ndarray:
        """Renders rich cyber-biometric wireframe HUD (Eyebrows, Eyes, Mouth, AU4 Tension vector)."""
        h, w, _ = frame_bgr.shape

        if self.privacy_mode:
            disp = np.full((h, w, 3), 20, dtype=np.uint8)
            cv2.putText(
                disp,
                "MODO PRIVACIDAD ACTIVO",
                (w // 2 - 160, h // 2 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (120, 120, 130),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                disp,
                "El flujo de video no se muestra en pantalla.",
                (w // 2 - 180, h // 2 + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (90, 90, 100),
                1,
                cv2.LINE_AA,
            )
            return disp

        disp = frame_bgr.copy()
        if self.show_mesh and landmarks_px is not None and len(landmarks_px) >= 468:
            pts_int = landmarks_px.astype(np.int32)

            # 1. Face Oval Wireframe Contour
            oval_pts = pts_int[FACE_OVAL_INDICES]
            cv2.polylines(disp, [oval_pts], isClosed=False, color=(60, 60, 70), thickness=1, lineType=cv2.LINE_AA)

            # 2. Nose Bridge Symmetry Axis
            nose_pts = pts_int[NOSE_BRIDGE_INDICES]
            cv2.polylines(disp, [nose_pts], isClosed=False, color=(80, 100, 120), thickness=1, lineType=cv2.LINE_AA)

            # 3. Eye Contours (Color shifts to Yellow/Gold on blink)
            eye_color = (0, 240, 255) if (norm and norm.is_eye_closed) else (0, 200, 140)
            l_eye = pts_int[LEFT_EYE_CONTOUR_INDICES]
            r_eye = pts_int[RIGHT_EYE_CONTOUR_INDICES]
            cv2.polylines(disp, [l_eye], isClosed=True, color=eye_color, thickness=1, lineType=cv2.LINE_AA)
            cv2.polylines(disp, [r_eye], isClosed=True, color=eye_color, thickness=1, lineType=cv2.LINE_AA)

            # 4. Lips Contour (Color shifts to Crimson on yawn)
            lip_color = (0, 0, 255) if (norm and norm.is_mouth_open) else (180, 100, 220)
            lips = pts_int[LIPS_OUTER_INDICES]
            cv2.polylines(disp, [lips], isClosed=True, color=lip_color, thickness=1, lineType=cv2.LINE_AA)

            # 5. Eyebrows & AU4 Mental Strain / Brow Furrowing
            is_furrowed = norm.is_brow_furrowed if norm else False
            brow_color = (0, 140, 255) if is_furrowed else (56, 189, 248)
            brow_thick = 2 if is_furrowed else 1

            l_brow = pts_int[LEFT_EYEBROW_INDICES]
            r_brow = pts_int[RIGHT_EYEBROW_INDICES]
            cv2.polylines(disp, [l_brow], isClosed=False, color=brow_color, thickness=brow_thick, lineType=cv2.LINE_AA)
            cv2.polylines(disp, [r_brow], isClosed=False, color=brow_color, thickness=brow_thick, lineType=cv2.LINE_AA)

            # 6. Inter-eyebrow AU4 Tension Vector
            p_left_medial = tuple(pts_int[107])
            p_right_medial = tuple(pts_int[336])
            tension_color = (0, 80, 255) if is_furrowed else (0, 230, 180)
            cv2.line(disp, p_left_medial, p_right_medial, tension_color, 2, cv2.LINE_AA)
            cv2.circle(disp, p_left_medial, 4, tension_color, -1, cv2.LINE_AA)
            cv2.circle(disp, p_right_medial, 4, tension_color, -1, cv2.LINE_AA)

            # Live AU4 HUD Badge above eyebrows
            mid_x = (p_left_medial[0] + p_right_medial[0]) // 2
            mid_y = min(p_left_medial[1], p_right_medial[1]) - 12
            status_text = "AU4: FRUNCIDO (SOBRECARGA)" if is_furrowed else "AU4: RELAJADO"
            cv2.putText(
                disp,
                status_text,
                (max(10, mid_x - 75), max(18, mid_y)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.36,
                tension_color,
                1,
                cv2.LINE_AA,
            )

            # Facial keypoint constellation dots
            for idx in [1, 33, 263, 61, 291, 152, 107, 336, 66, 296, 70, 300]:
                cv2.circle(disp, tuple(pts_int[idx]), 2, (255, 255, 255), -1, cv2.LINE_AA)

        return disp

    def _generate_simulation(
        self, timestamp: float
    ) -> Tuple[np.ndarray, Optional[np.ndarray], RawFrameFeatures]:
        """Simulation demo generator with realistic animations."""
        self._sim_step += 1
        h, w = 480, 640
        frame = np.full((h, w, 3), 30, dtype=np.uint8)

        cx, cy = w // 2, h // 2
        cv2.ellipse(frame, (cx, cy), (120, 160), 0, 0, 360, (70, 70, 75), -1)
        cv2.putText(
            frame,
            "[MODO SIMULACION DEMO COGNITRACK]",
            (30, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (56, 189, 248),
            2,
            cv2.LINE_AA,
        )

        cycle = (self._sim_step // 200) % 3
        if cycle == 0:
            # Focused
            ear = 0.28 if (self._sim_step % 35) > 3 else 0.05
            mar, au4 = 0.14, 0.30
            pose = HeadPose(pitch=0.0, yaw=0.0, roll=0.0)
            cv2.putText(frame, "Simulando: CONCENTRADO", (30, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (46, 204, 113), 2)
        elif cycle == 1:
            # Overload
            ear = 0.28 if (self._sim_step % 12) > 2 else 0.04
            mar, au4 = 0.16, 0.19
            pose = HeadPose(pitch=float(np.sin(self._sim_step * 0.1) * 4), yaw=0.0, roll=6.0)
            cv2.putText(frame, "Simulando: SOBRECARGA COGNITIVA", (30, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
        else:
            # Boredom / Fatigue
            is_yawn = (self._sim_step % 200) < 50
            ear = 0.16 if not is_yawn else 0.22
            mar = 0.70 if is_yawn else 0.14
            au4 = 0.30
            pose = HeadPose(pitch=-15.0, yaw=24.0, roll=0.0)
            cv2.putText(frame, "Simulando: DESINTERES / FATIGA", (30, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (235, 77, 75), 2)

        raw = RawFrameFeatures(
            timestamp=timestamp,
            ear_left=ear,
            ear_right=ear,
            ear_avg=ear,
            mar=mar,
            au4_ratio=au4,
            head_pose=pose,
            face_detected=True,
        )
        return frame, None, raw

    def get_latest_payload(self) -> Optional[VisionPayload]:
        """Safely fetches latest processed payload."""
        with self._lock:
            return self.latest_payload

    def stop(self) -> None:
        """Signals the background thread to exit cleanly."""
        self.running = False

    def _cleanup(self) -> None:
        """Releases video and neural engine resources."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        if self.mesh_engine is not None:
            self.mesh_engine.close()


class CogniTrackApp(ctk.CTk):
    """Main Application Window for CogniTrack Desktop GUI."""

    def __init__(self) -> None:
        super().__init__()

        # Appearance & Theme Configuration
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.title("CogniTrack - Sistema de Monitoreo de Sobrecarga Cognitiva y Desinterés")
        self.geometry("1280x820")
        self.minsize(1100, 720)

        # Sound Alert Manager
        self.sound_manager = SoundAlertManager(enabled=True)

        # Session & Analytics Manager (begins recording once calibration is ready)
        self.session_manager = SessionManager(output_dir="reportes_cognitrack")
        self.latest_summary: Optional[SessionSummary] = None

        # Continuous Overload Interceptor with Leaky Bucket (120s threshold)
        self.overload_interceptor = OverloadInterceptor(
            threshold_seconds=120.0,
            fill_rate=1.0,
            leak_rate=0.25,
            on_overload_triggered=self._on_continuous_overload_triggered,
        )

        # Prolonged Disengagement Interceptor with Leaky Bucket (90s threshold)
        self.disengagement_interceptor = DisengagementInterceptor(
            threshold_seconds=90.0,
            fill_rate=1.0,
            leak_rate=0.25,
            on_disengagement_triggered=self._on_prolonged_disengagement_triggered,
        )

        self.pause_dialog_open: bool = False
        self.disengagement_dialog_open: bool = False

        # Worker Thread
        self.worker: Optional[VisionWorker] = None

        # State Variables
        self.is_running: bool = False
        self.show_mesh_var = ctk.BooleanVar(value=True)
        self.privacy_mode_var = ctk.BooleanVar(value=False)
        self.sound_enabled_var = ctk.BooleanVar(value=True)

        # Build Clean Original 2-Column UI Layout
        self._create_widgets()

        # Handle Window Close Event
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        # Start Video Worker (begins capturing data immediately)
        self._start_worker()

        # Start UI Tick Loop (60 Hz GUI updates)
        self._ui_tick()

    def _create_widgets(self) -> None:
        """Constructs the clean original 2-column GUI layout and widgets."""
        self.grid_columnconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=0, minsize=420)
        self.grid_rowconfigure(1, weight=1)

        # 1. Header
        header_frame = ctk.CTkFrame(self, corner_radius=0, fg_color="#18181b", height=60)
        header_frame.grid(row=0, column=0, columnspan=2, sticky="nsew", padx=0, pady=0)
        header_frame.grid_columnconfigure(1, weight=1)

        app_title = ctk.CTkLabel(
            header_frame,
            text="🧠 CogniTrack",
            font=ctk.CTkFont(family="Helvetica", size=22, weight="bold"),
            text_color="#38bdf8",
        )
        app_title.grid(row=0, column=0, padx=20, pady=12, sticky="w")

        subtitle = ctk.CTkLabel(
            header_frame,
            text="Monitoreo No Invasivo de Sobrecarga Cognitiva y Desinterés en E-Learning",
            font=ctk.CTkFont(family="Helvetica", size=13),
            text_color="#a1a1aa",
        )
        subtitle.grid(row=0, column=1, padx=10, pady=12, sticky="w")

        self.fps_label = ctk.CTkLabel(
            header_frame,
            text="FPS: -- | INICIANDO...",
            font=ctk.CTkFont(family="Helvetica", size=12, weight="bold"),
            text_color="#4ade80",
        )
        self.fps_label.grid(row=0, column=2, padx=20, pady=12, sticky="e")

        # 2. Left Frame (Video & Controls)
        self.left_frame = ctk.CTkFrame(self, corner_radius=12, fg_color="#1e1e24")
        self.left_frame.grid(row=1, column=0, sticky="nsew", padx=15, pady=15)
        self.left_frame.grid_rowconfigure(0, weight=1)
        self.left_frame.grid_columnconfigure(0, weight=1)

        self.video_label = ctk.CTkLabel(
            self.left_frame,
            text="Iniciando cámara web y captura de datos...",
            corner_radius=8,
            fg_color="#09090b",
        )
        self.video_label.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)

        # Controls Toolbar (Row 1 of controls: Start/Stop, Recalibrate, Source, Mesh, Privacy, Sound)
        controls_frame = ctk.CTkFrame(self.left_frame, corner_radius=8, fg_color="#27272a")
        controls_frame.grid(row=1, column=0, sticky="ew", padx=10, pady=(0, 6))
        controls_frame.grid_columnconfigure((0, 1, 2, 3, 4, 5), weight=1)

        self.btn_start_stop = ctk.CTkButton(
            controls_frame,
            text="⏹ Detener",
            command=self._toggle_start_stop,
            fg_color="#ef4444",
            hover_color="#dc2626",
            width=100,
        )
        self.btn_start_stop.grid(row=0, column=0, padx=4, pady=8)

        self.btn_recalibrate = ctk.CTkButton(
            controls_frame,
            text="🔄 Recalibrar",
            command=self._trigger_recalibration,
            fg_color="#f59e0b",
            hover_color="#d97706",
            width=100,
        )
        self.btn_recalibrate.grid(row=0, column=1, padx=4, pady=8)

        self.src_combo = ctk.CTkComboBox(
            controls_frame,
            values=["Cámara 0 (DSHOW)", "Cámara 0 (Default)", "Cámara 1", "Modo Simulación Demo"],
            command=self._on_source_changed,
            width=150,
        )
        self.src_combo.set("Cámara 0 (DSHOW)")
        self.src_combo.grid(row=0, column=2, padx=4, pady=8)

        chk_mesh = ctk.CTkCheckBox(
            controls_frame,
            text="Malla",
            variable=self.show_mesh_var,
            command=self._on_toggles_changed,
            font=ctk.CTkFont(size=12),
            width=70,
        )
        chk_mesh.grid(row=0, column=3, padx=4, pady=8)

        chk_priv = ctk.CTkCheckBox(
            controls_frame,
            text="Privacidad",
            variable=self.privacy_mode_var,
            command=self._on_toggles_changed,
            font=ctk.CTkFont(size=12),
            width=90,
        )
        chk_priv.grid(row=0, column=4, padx=4, pady=8)

        chk_sound = ctk.CTkCheckBox(
            controls_frame,
            text="🔊 Sonido",
            variable=self.sound_enabled_var,
            command=self._on_sound_toggled,
            font=ctk.CTkFont(size=12),
            width=80,
        )
        chk_sound.grid(row=0, column=5, padx=4, pady=8)

        # Secondary Session Toolbar (Row 2 of controls: Session status, Final Report, Teacher Analytics, CSV)
        session_toolbar = ctk.CTkFrame(self.left_frame, corner_radius=8, fg_color="#18181b")
        session_toolbar.grid(row=2, column=0, sticky="ew", padx=10, pady=(0, 10))
        session_toolbar.grid_columnconfigure(0, weight=1)

        self.lbl_session_status = ctk.CTkLabel(
            session_toolbar,
            text="⏱ Sesión: 00:00 | 📊 Registros: 0",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#38bdf8",
        )
        self.lbl_session_status.grid(row=0, column=0, padx=12, pady=6, sticky="w")

        btn_show_summary = ctk.CTkButton(
            session_toolbar,
            text="📊 Estado Final / Asistente",
            command=self._show_final_report_dialog,
            fg_color="#0284c7",
            hover_color="#0369a1",
            width=160,
            height=28,
            font=ctk.CTkFont(size=11, weight="bold"),
        )
        btn_show_summary.grid(row=0, column=1, padx=4, pady=6)

        btn_pedagogical = ctk.CTkButton(
            session_toolbar,
            text="👨‍🏫 Analítica Docente",
            command=self._open_pedagogical_modal,
            fg_color="#7c3aed",
            hover_color="#6d28d9",
            width=140,
            height=28,
            font=ctk.CTkFont(size=11, weight="bold"),
        )
        btn_pedagogical.grid(row=0, column=2, padx=4, pady=6)

        btn_open_folder = ctk.CTkButton(
            session_toolbar,
            text="📁 Reportes CSV",
            command=self._open_reports_folder,
            fg_color="#3f3f46",
            hover_color="#52525b",
            width=110,
            height=28,
            font=ctk.CTkFont(size=11),
        )
        btn_open_folder.grid(row=0, column=3, padx=(0, 8), pady=6)

        # 3. Right Frame (Telemetry Dashboard)
        right_frame = ctk.CTkScrollableFrame(self, width=420, corner_radius=12, fg_color="#1e1e24")
        right_frame.grid(row=1, column=1, sticky="nsew", padx=(0, 15), pady=15)
        right_frame.grid_columnconfigure(0, weight=1)

        # Main State Badge
        self.state_card = ctk.CTkFrame(right_frame, corner_radius=10, fg_color="#3b82f6")
        self.state_card.grid(row=0, column=0, sticky="ew", padx=10, pady=8)
        self.state_card.grid_columnconfigure(0, weight=1)

        self.lbl_state_title = ctk.CTkLabel(
            self.state_card,
            text="ESTADO COGNITIVO ACTUAL",
            font=ctk.CTkFont(family="Helvetica", size=11, weight="bold"),
            text_color="#ffffff",
        )
        self.lbl_state_title.grid(row=0, column=0, padx=10, pady=(8, 0))

        self.lbl_state_value = ctk.CTkLabel(
            self.state_card,
            text="CALIBRANDO LÍNEA BASE...",
            font=ctk.CTkFont(family="Helvetica", size=18, weight="bold"),
            text_color="#ffffff",
        )
        self.lbl_state_value.grid(row=1, column=0, padx=10, pady=(2, 8))

        # Calibration Progress
        self.calib_frame = ctk.CTkFrame(right_frame, corner_radius=8, fg_color="#27272a")
        self.calib_frame.grid(row=1, column=0, sticky="ew", padx=10, pady=6)
        self.calib_frame.grid_columnconfigure(0, weight=1)

        self.lbl_calib = ctk.CTkLabel(
            self.calib_frame,
            text="Calibración Individual: 0%",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#fbbf24",
        )
        self.lbl_calib.grid(row=0, column=0, sticky="w", padx=10, pady=(6, 2))

        self.progress_calib = ctk.CTkProgressBar(self.calib_frame, progress_color="#fbbf24")
        self.progress_calib.grid(row=1, column=0, sticky="ew", padx=10, pady=(0, 8))
        self.progress_calib.set(0.0)

        # Probabilities
        probs_frame = ctk.CTkFrame(right_frame, corner_radius=8, fg_color="#27272a")
        probs_frame.grid(row=2, column=0, sticky="ew", padx=10, pady=6)
        probs_frame.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            probs_frame,
            text="DISTRIBUCIÓN DE PROBABILIDAD",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#94a3b8",
        ).grid(row=0, column=0, columnspan=3, sticky="w", padx=10, pady=(6, 4))

        ctk.CTkLabel(probs_frame, text="Enfocado:", font=ctk.CTkFont(size=12)).grid(row=1, column=0, sticky="w", padx=10, pady=2)
        self.bar_focused = ctk.CTkProgressBar(probs_frame, progress_color="#22c55e")
        self.bar_focused.grid(row=1, column=1, sticky="ew", padx=5, pady=2)
        self.bar_focused.set(0.0)
        self.lbl_prob_focused = ctk.CTkLabel(probs_frame, text="0%", width=40, font=ctk.CTkFont(size=11))
        self.lbl_prob_focused.grid(row=1, column=2, padx=6, pady=2)

        ctk.CTkLabel(probs_frame, text="Sobrecarga:", font=ctk.CTkFont(size=12)).grid(row=2, column=0, sticky="w", padx=10, pady=2)
        self.bar_overload = ctk.CTkProgressBar(probs_frame, progress_color="#f97316")
        self.bar_overload.grid(row=2, column=1, sticky="ew", padx=5, pady=2)
        self.bar_overload.set(0.0)
        self.lbl_prob_overload = ctk.CTkLabel(probs_frame, text="0%", width=40, font=ctk.CTkFont(size=11))
        self.lbl_prob_overload.grid(row=2, column=2, padx=6, pady=2)

        ctk.CTkLabel(probs_frame, text="Desinterés:", font=ctk.CTkFont(size=12)).grid(row=3, column=0, sticky="w", padx=10, pady=2)
        self.bar_boredom = ctk.CTkProgressBar(probs_frame, progress_color="#ef4444")
        self.bar_boredom.grid(row=3, column=1, sticky="ew", padx=5, pady=(2, 8))
        self.bar_boredom.set(0.0)
        self.lbl_prob_boredom = ctk.CTkLabel(probs_frame, text="0%", width=40, font=ctk.CTkFont(size=11))
        self.lbl_prob_boredom.grid(row=3, column=2, padx=6, pady=(2, 8))

        # Instant Biometrics
        bio_frame = ctk.CTkFrame(right_frame, corner_radius=8, fg_color="#27272a")
        bio_frame.grid(row=3, column=0, sticky="ew", padx=10, pady=6)
        bio_frame.grid_columnconfigure((0, 1), weight=1)

        ctk.CTkLabel(
            bio_frame,
            text="BIOMETRÍA INSTANTÁNEA (FRAME)",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#94a3b8",
        ).grid(row=0, column=0, columnspan=2, sticky="w", padx=10, pady=(6, 4))

        self.lbl_ear = ctk.CTkLabel(bio_frame, text="EAR: --", font=ctk.CTkFont(size=12))
        self.lbl_ear.grid(row=1, column=0, sticky="w", padx=10, pady=2)

        self.lbl_mar = ctk.CTkLabel(bio_frame, text="MAR: --", font=ctk.CTkFont(size=12))
        self.lbl_mar.grid(row=1, column=1, sticky="w", padx=10, pady=2)

        self.lbl_au4 = ctk.CTkLabel(bio_frame, text="AU4 (Ceño): --", font=ctk.CTkFont(size=12))
        self.lbl_au4.grid(row=2, column=0, sticky="w", padx=10, pady=2)

        self.lbl_pose = ctk.CTkLabel(bio_frame, text="Pose: P:0° Y:0° R:0°", font=ctk.CTkFont(size=12))
        self.lbl_pose.grid(row=2, column=1, sticky="w", padx=10, pady=2)

        # Temporal Window
        temp_frame = ctk.CTkFrame(right_frame, corner_radius=8, fg_color="#27272a")
        temp_frame.grid(row=4, column=0, sticky="ew", padx=10, pady=6)
        temp_frame.grid_columnconfigure((0, 1), weight=1)

        ctk.CTkLabel(
            temp_frame,
            text=f"MÉTRICAS TEMPORALES (VENTANA {DEFAULT_WINDOW_DURATION_SEC:.0f}s)",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#94a3b8",
        ).grid(row=0, column=0, columnspan=2, sticky="w", padx=10, pady=(6, 4))

        self.lbl_bpm = ctk.CTkLabel(temp_frame, text="Parpadeos: -- bpm", font=ctk.CTkFont(size=12))
        self.lbl_bpm.grid(row=1, column=0, sticky="w", padx=10, pady=2)

        self.lbl_perclos = ctk.CTkLabel(temp_frame, text="PERCLOS: --%", font=ctk.CTkFont(size=12))
        self.lbl_perclos.grid(row=1, column=1, sticky="w", padx=10, pady=2)

        self.lbl_yawns = ctk.CTkLabel(temp_frame, text="Bostezos: 0", font=ctk.CTkFont(size=12))
        self.lbl_yawns.grid(row=2, column=0, sticky="w", padx=10, pady=2)

        self.lbl_attention = ctk.CTkLabel(temp_frame, text="Atención: 100%", font=ctk.CTkFont(size=12))
        self.lbl_attention.grid(row=2, column=1, sticky="w", padx=10, pady=2)

        # XAI Diagnosis
        diag_frame = ctk.CTkFrame(right_frame, corner_radius=8, fg_color="#27272a")
        diag_frame.grid(row=5, column=0, sticky="ew", padx=10, pady=(6, 10))
        diag_frame.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            diag_frame,
            text="EXPLICABILIDAD Y DETONANTES (XAI)",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#38bdf8",
        ).grid(row=0, column=0, sticky="w", padx=10, pady=(6, 2))

        self.lbl_diagnosis = ctk.CTkLabel(
            diag_frame,
            text="Inicializando diagnóstico...",
            font=ctk.CTkFont(size=12, weight="bold"),
            wraplength=380,
            justify="left",
        )
        self.lbl_diagnosis.grid(row=1, column=0, sticky="w", padx=10, pady=2)

        self.lbl_triggers = ctk.CTkLabel(
            diag_frame,
            text="Detonantes: Ninguno.",
            font=ctk.CTkFont(size=11),
            text_color="#a1a1aa",
            wraplength=380,
            justify="left",
        )
        self.lbl_triggers.grid(row=2, column=0, sticky="w", padx=10, pady=(2, 8))

    def _start_worker(self) -> None:
        """Spawns background vision worker thread."""
        self.is_running = True

        self.worker = VisionWorker(
            source_name=self.src_combo.get(),
            show_mesh=self.show_mesh_var.get(),
            privacy_mode=self.privacy_mode_var.get(),
            session_manager=self.session_manager,
        )
        self.worker.start()
        self.btn_start_stop.configure(text="⏹ Detener", fg_color="#ef4444")

    def _stop_worker(self, show_summary_dialog: bool = True) -> None:
        """Terminates background vision worker, exports session CSV, and displays summary."""
        self.is_running = False
        if self.worker is not None:
            self.worker.stop()
            self.worker = None

        self.btn_start_stop.configure(text="▶ Iniciar", fg_color="#22c55e")
        self.fps_label.configure(text="FPS: 0.0 | DETENIDO", text_color="#a1a1aa")

        # Compute final session summary and export readable CSV
        summary = self.session_manager.stop_session(auto_export=True)
        self.latest_summary = summary

        csv_name = Path(summary.csv_export_path).name if summary.csv_export_path else "reporte_cognitrack.csv"
        self.video_label.configure(
            image=None,
            text=(
                "⏹ CÁMARA DETENIDA\n\n"
                f"✓ Reporte CSV guardado exitosamente:\n{csv_name}\n\n"
                f"Duración: {summary.duration_formatted} | Atención Promedio: {summary.avg_attention_score:.0f}%\n"
                f"Concentrado: {summary.focused_pct:.0f}% | Sobrecarga: {summary.overload_pct:.0f}% | Fatiga: {summary.boredom_pct:.0f}%\n\n"
                "Presiona [▶ Iniciar] para iniciar una nueva sesión."
            ),
        )

        if show_summary_dialog:
            SessionSummaryWindow(
                parent=self,
                summary=summary,
                records=list(self.session_manager.records),
            )

    def _toggle_start_stop(self) -> None:
        if self.is_running:
            self._stop_worker()
        else:
            self._start_worker()

    def _on_continuous_overload_triggered(self, duration_sec: float, triggers: list) -> None:
        """Auto-pause handler with acoustic alert triggered when continuous overload reaches threshold."""
        if self.pause_dialog_open:
            return

        self.pause_dialog_open = True
        # Play non-blocking acoustic alert
        self.sound_manager.play_overload_alert()

        # Temporarily stop worker for break
        if self.is_running and self.worker is not None:
            self.worker.stop()
            self.worker = None
            self.is_running = False
            self.btn_start_stop.configure(text="▶ Iniciar", fg_color="#22c55e")

        def _on_resume():
            self.pause_dialog_open = False
            self.overload_interceptor.snooze(300.0)
            self._start_worker()

        def _on_take_break(seconds: int):
            self.overload_interceptor.snooze(float(seconds + 60))

        CogniPauseDialog(
            parent=self,
            duration_sec=duration_sec,
            triggers=triggers,
            on_resume_callback=_on_resume,
            on_take_break_callback=_on_take_break,
        )

    def _on_prolonged_disengagement_triggered(self, duration_sec: float, triggers: list) -> None:
        """Proactive alert handler with acoustic chime when prolonged disinterest/fatigue is detected."""
        if self.disengagement_dialog_open or self.pause_dialog_open:
            return

        self.disengagement_dialog_open = True
        # Play non-blocking gentle wake-up chime
        self.sound_manager.play_boredom_alert()

        def _on_resume():
            self.disengagement_dialog_open = False
            self.disengagement_interceptor.snooze(300.0)

        def _on_take_break(seconds: int):
            self.disengagement_interceptor.snooze(float(seconds + 60))

        CogniReactivationDialog(
            parent=self,
            duration_sec=duration_sec,
            triggers=triggers,
            on_resume_callback=_on_resume,
            on_take_break_callback=_on_take_break,
        )

    def _open_pedagogical_modal(self) -> None:
        """Opens the Teacher Pedagogical Cohort Analytics Window."""
        PedagogicalAnalyticsWindow(
            parent=self,
            class_title="Clase Magistral: Fundamentos de Modelado Matemático",
            num_students=15,
        )

    def _show_final_report_dialog(self) -> None:
        """Shows the final state review dialog for the active or most recent session."""
        if self.is_running:
            summary = self.session_manager._compute_summary_locked()
            SessionSummaryWindow(
                parent=self,
                summary=summary,
                records=list(self.session_manager.records),
            )
        elif self.latest_summary is not None:
            SessionSummaryWindow(
                parent=self,
                summary=self.latest_summary,
                records=list(self.session_manager.records),
            )
        else:
            summary = self.session_manager._compute_summary_locked()
            SessionSummaryWindow(
                parent=self,
                summary=summary,
                records=list(self.session_manager.records),
            )

    def _open_reports_folder(self) -> None:
        """Opens the reports directory in the operating system's file manager."""
        import subprocess
        folder = Path("reportes_cognitrack")
        folder.mkdir(parents=True, exist_ok=True)
        try:
            if sys.platform == "win32":
                os.startfile(str(folder))
            elif sys.platform == "darwin":
                subprocess.run(["open", str(folder)], check=False)
            else:
                subprocess.run(["xdg-open", str(folder)], check=False)
        except Exception as e:
            print(f"[ERROR] No se pudo abrir la carpeta de reportes: {e}", file=sys.stderr)

    def _trigger_recalibration(self) -> None:
        if self.worker is not None:
            self.worker.recalibrate()
        self.lbl_calib.configure(text="Calibración Individual: 0%", text_color="#fbbf24")
        self.progress_calib.set(0.0)

    def _on_source_changed(self, choice: str) -> None:
        self._stop_worker(show_summary_dialog=False)
        self._start_worker()

    def _on_toggles_changed(self) -> None:
        if self.worker is not None:
            self.worker.show_mesh = self.show_mesh_var.get()
            self.worker.privacy_mode = self.privacy_mode_var.get()

    def _on_sound_toggled(self) -> None:
        self.sound_manager.set_enabled(self.sound_enabled_var.get())

    def _ui_tick(self) -> None:
        """Fast 60 Hz non-blocking UI update tick."""
        # 1. Update Session Info Bar
        is_calib = (self.worker is not None and self.worker.calibrator.is_calibrating)
        if is_calib:
            prog = self.worker.calibrator.progress if self.worker else 0.0
            self.lbl_session_status.configure(
                text=f"⏱ Calibrando Línea Base ({prog*100:.0f}%) | La sesión iniciará automáticamente...",
                text_color="#fbbf24",
            )
        else:
            elapsed = self.session_manager.get_elapsed_seconds()
            mins = int(elapsed // 60)
            secs = int(elapsed % 60)
            n_rec = self.session_manager.get_record_count()
            status_prefix = "⏱ Sesión Activa" if self.is_running else "⏱ Sesión Pausada"
            self.lbl_session_status.configure(
                text=f"{status_prefix}: {mins:02d}:{secs:02d} | 📊 Registros: {n_rec}",
                text_color="#38bdf8",
            )

        if self.is_running and self.worker is not None:
            # Constrain video size to left container bounds
            lw = self.left_frame.winfo_width()
            lh = self.left_frame.winfo_height()
            vw = max(320, min(lw - 25, 960)) if lw > 100 else 640
            vh = max(240, min(lh - 75, 720)) if lh > 100 else 480
            self.worker.set_display_size(vw, vh)

            payload = self.worker.get_latest_payload()
            if payload is not None:
                # 1. Update Video Canvas
                if payload.pil_image is not None:
                    tk_img = ctk.CTkImage(
                        light_image=payload.pil_image,
                        dark_image=payload.pil_image,
                        size=(vw, vh),
                    )
                    self.video_label.configure(image=tk_img, text="")

                # 2. Update FPS Label
                mode_tag = "SIMULACIÓN DEMO" if payload.is_simulation else "LOCAL EDGE"
                self.fps_label.configure(
                    text=f"FPS: {payload.fps:.1f} | {mode_tag}",
                    text_color="#4ade80",
                )

                # 3. Update Telemetry Panels
                self._update_telemetry(payload)

                # 4. Update Overload Interceptor (Leaky Bucket)
                triggered_ovr = self.overload_interceptor.update(
                    state_result=payload.state_result,
                    norm=payload.norm,
                    window=payload.window,
                    timestamp=time.time(),
                )
                if triggered_ovr and not self.pause_dialog_open:
                    self._on_continuous_overload_triggered(
                        duration_sec=self.overload_interceptor.continuous_duration_sec,
                        triggers=self.overload_interceptor.recent_triggers,
                    )

                # 5. Update Disengagement Interceptor (Leaky Bucket)
                triggered_dis = self.disengagement_interceptor.update(
                    state_result=payload.state_result,
                    norm=payload.norm,
                    window=payload.window,
                    timestamp=time.time(),
                )
                if triggered_dis and not self.disengagement_dialog_open:
                    self._on_prolonged_disengagement_triggered(
                        duration_sec=self.disengagement_interceptor.continuous_duration_sec,
                        triggers=self.disengagement_interceptor.recent_triggers,
                    )

        # Schedule next tick at ~60 Hz (16ms)
        self.after(16, self._ui_tick)

    def _update_telemetry(self, p: VisionPayload) -> None:
        """Updates dashboard metric meters."""
        state_colors = {
            CognitiveState.FOCUSED: "#22c55e",
            CognitiveState.COGNITIVE_OVERLOAD: "#f97316",
            CognitiveState.BOREDOM_DISTRACTION: "#ef4444",
            CognitiveState.CALIBRATING: "#eab308",
            CognitiveState.NO_FACE: "#6b7280",
        }
        self.state_card.configure(fg_color=state_colors.get(p.state_result.state, "#3b82f6"))
        self.lbl_state_value.configure(text=p.state_result.state.label_es.upper())

        # Calibration
        self.progress_calib.set(p.calib_progress)
        if p.calib_progress >= 1.0:
            quality = self.worker.calibrator.baseline.quality_score if self.worker else 100.0
            self.lbl_calib.configure(
                text=f"Línea Base Calibrada (Calidad: {quality:.0f}% Óptima)",
                text_color="#4ade80",
            )
        else:
            self.lbl_calib.configure(text=f"Calibrando Perfil: {p.calib_progress*100:.0f}%", text_color="#fbbf24")

        # Probabilities
        probs = p.state_result.state_probabilities
        p_foc = probs.get(CognitiveState.FOCUSED.value, 0.0)
        p_ovr = probs.get(CognitiveState.COGNITIVE_OVERLOAD.value, 0.0)
        p_bor = probs.get(CognitiveState.BOREDOM_DISTRACTION.value, 0.0)

        self.bar_focused.set(p_foc)
        self.lbl_prob_focused.configure(text=f"{p_foc*100:.0f}%")
        self.bar_overload.set(p_ovr)
        self.lbl_prob_overload.configure(text=f"{p_ovr*100:.0f}%")
        self.bar_boredom.set(p_bor)
        self.lbl_prob_boredom.configure(text=f"{p_bor*100:.0f}%")

        # Biometrics
        ear_flag = " [Cerrado]" if p.norm.is_eye_closed else " [Abierto]"
        self.lbl_ear.configure(text=f"EAR: {p.raw.ear_avg:.2f}{ear_flag}")

        mar_flag = " [Bostezo]" if p.norm.is_mouth_open else " [Normal]"
        self.lbl_mar.configure(text=f"MAR: {p.raw.mar:.2f}{mar_flag}")

        au4_flag = " [Tensión]" if p.norm.is_brow_furrowed else " [Relajado]"
        self.lbl_au4.configure(text=f"AU4: z={p.norm.au4_z:+.1f}{au4_flag}")

        pose = p.raw.head_pose
        if p.norm.is_note_taking:
            gaze_tag = " [✍️ Cuaderno]"
        elif p.norm.is_looking_away:
            gaze_tag = " [Desviado]"
        else:
            gaze_tag = " [Al frente]"
        self.lbl_pose.configure(text=f"Pose: P:{pose.pitch:+.0f}° Y:{pose.yaw:+.0f}°{gaze_tag}")

        # Temporal
        self.lbl_bpm.configure(text=f"Parpadeos: {p.window.blink_rate_bpm:.1f} bpm")
        self.lbl_perclos.configure(text=f"PERCLOS: {p.window.perclos*100:.1f}%")
        self.lbl_yawns.configure(text=f"Bostezos: {p.window.yawn_count}")
        attention_pct = max(0.0, (1.0 - p.window.off_screen_gaze_ratio) * 100.0)
        att_color = "#4ade80" if attention_pct >= 70 else ("#f59e0b" if attention_pct >= 50 else "#ef4444")
        self.lbl_attention.configure(text=f"Atención: {attention_pct:.0f}%", text_color=att_color)

        # Diagnosis
        self.lbl_diagnosis.configure(text=p.state_result.diagnosis)
        trigger_str = " | ".join(p.state_result.triggers[:2]) if p.state_result.triggers else "Nominal."
        self.lbl_triggers.configure(text=f"Detonantes: {trigger_str}")

    def _on_close(self) -> None:
        self.is_running = False
        if self.worker is not None:
            self.worker.stop()
        if self.session_manager.is_active:
            self.session_manager.stop_session(auto_export=True)
        self.destroy()


def run_gui() -> None:
    app = CogniTrackApp()
    app.mainloop()


if __name__ == "__main__":
    run_gui()
