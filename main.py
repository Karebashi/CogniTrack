"""CLI and OpenCV HUD entrypoint for CogniTrack."""

import argparse
import csv
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

if sys.prefix == sys.base_prefix:
    _venv_py = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".venv", "Scripts", "python.exe")
    if os.path.exists(_venv_py) and os.path.abspath(sys.executable) != os.path.abspath(_venv_py):
        sys.exit(subprocess.call([_venv_py] + sys.argv))

import cv2

from cognitrack.config import (
    DEFAULT_CALIBRATION_DURATION_SEC,
    DEFAULT_WINDOW_DURATION_SEC,
)
from cognitrack.core.calibrator import BaselineCalibrator
from cognitrack.core.classifier import CognitiveClassifier
from cognitrack.core.face_mesh_engine import FaceMeshEngine
from cognitrack.core.feature_extractor import FeatureExtractor
from cognitrack.core.session_manager import SessionManager
from cognitrack.core.temporal_aggregator import TemporalAggregator
from cognitrack.ui.visualizer import CogniTrackVisualizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CogniTrack - Real-Time Cognitive State & Engagement Tracker"
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Video source: camera device index (e.g. 0) or path to a video file (.mp4, .avi).",
    )
    parser.add_argument(
        "--calibration-time",
        type=float,
        default=DEFAULT_CALIBRATION_DURATION_SEC,
        help=f"Initial baseline calibration duration in seconds (default: {DEFAULT_CALIBRATION_DURATION_SEC}).",
    )
    parser.add_argument(
        "--window-size",
        type=float,
        default=DEFAULT_WINDOW_DURATION_SEC,
        help=f"Sliding temporal aggregation window duration in seconds (default: {DEFAULT_WINDOW_DURATION_SEC}).",
    )
    parser.add_argument(
        "--show-mesh",
        action="store_true",
        help="Enable rendering of facial landmark mesh overlay on face.",
    )
    parser.add_argument(
        "--privacy-mode",
        action="store_true",
        help="Enable strict privacy mode: camera image is blacked out, displaying only telemetry.",
    )
    parser.add_argument(
        "--csv-log",
        type=str,
        default=None,
        help="Path to export experimental telemetry log (.csv).",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run in headless mode without graphical UI window.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    if isinstance(source, int):
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(source)
    else:
        cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"[ERROR] Could not open video source: {args.source}", file=sys.stderr)
        return 1

    if isinstance(source, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print("=" * 70)
    print(" CogniTrack: Sistema de Monitoreo de Sobrecarga Cognitiva y Desinterés")
    print("=" * 70)
    print(f"[*] Fuente de Video: {args.source}")
    print(f"[*] Duración de Calibración: {args.calibration_time}s")
    print(f"[*] Ventana Temporal: {args.window_size}s")
    print(f"[*] Modo Privacidad Inicial: {'ACTIVO' if args.privacy_mode else 'INACTIVO'}")
    print("[*] Controles:")
    print("    - [q] / [ESC] : Salir")
    print("    - [c]         : Forzar recalibración de línea base")
    print("    - [l]         : Alternar malla de landmarks (Mesh ON/OFF)")
    print("    - [p]         : Alternar Modo de Privacidad (Ocultar cámara)")
    print("=" * 70)

    mesh_engine = FaceMeshEngine(refine_landmarks=True)
    extractor = FeatureExtractor()
    calibrator = BaselineCalibrator(target_duration_sec=args.calibration_time)
    aggregator = TemporalAggregator(window_duration_sec=args.window_size)
    classifier = CognitiveClassifier()
    visualizer = CogniTrackVisualizer(
        show_mesh=args.show_mesh,
        privacy_mode=args.privacy_mode,
    )
    session_manager = SessionManager(output_dir="reportes_cognitrack")

    calibrator.start()
    session_manager.start_session()

    csv_file = None
    csv_writer = None
    if args.csv_log:
        csv_path = Path(args.csv_log)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        csv_file = open(csv_path, mode="w", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow([
            "timestamp", "state", "confidence", "ear_avg", "mar", "au4_ratio",
            "au4_z", "pitch", "yaw", "roll", "blink_rate_bpm", "perclos",
            "yawn_count", "au4_tension_ratio", "off_screen_gaze_ratio"
        ])

    fps = 0.0
    prev_time = time.time()
    frame_count = 0

    window_name = "CogniTrack - Monitor Cognitivo en Tiempo Real"
    if not args.headless:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[INFO] Fin del stream de video o cámara desconectada.")
                break

            current_time = time.time()
            frame_count += 1

            dt = current_time - prev_time
            if dt >= 1.0:
                fps = frame_count / dt
                frame_count = 0
                prev_time = current_time

            landmarks_2d_px, _ = mesh_engine.process_frame(frame)
            h, w, _ = frame.shape

            raw_features = extractor.extract_features(
                landmarks_2d_px=landmarks_2d_px,
                image_shape=(h, w),
                timestamp=current_time,
            )

            calibrator.update(raw_features)
            norm_features = calibrator.normalize(raw_features)

            aggregator.add_frame(raw_features, norm_features)
            window_features = aggregator.get_window_features()

            state_result = classifier.classify(
                raw=raw_features,
                norm=norm_features,
                window=window_features,
                is_calibrated=calibrator.is_calibrated,
                is_calibrating=calibrator.is_calibrating,
            )

            session_manager.record_frame(
                raw=raw_features,
                norm=norm_features,
                window=window_features,
                state_result=state_result,
            )

            if csv_writer:
                csv_writer.writerow([
                    f"{current_time:.3f}",
                    state_result.state.value,
                    f"{state_result.confidence:.3f}",
                    f"{raw_features.ear_avg:.3f}",
                    f"{raw_features.mar:.3f}",
                    f"{raw_features.au4_ratio:.3f}",
                    f"{norm_features.au4_z:.3f}",
                    f"{raw_features.head_pose.pitch:.1f}",
                    f"{raw_features.head_pose.yaw:.1f}",
                    f"{raw_features.head_pose.roll:.1f}",
                    f"{window_features.blink_rate_bpm:.1f}",
                    f"{window_features.perclos:.3f}",
                    window_features.yawn_count,
                    f"{window_features.au4_tension_ratio:.3f}",
                    f"{window_features.off_screen_gaze_ratio:.3f}",
                ])

            if not args.headless:
                display_frame = visualizer.render(
                    frame_bgr=frame,
                    raw=raw_features,
                    norm=norm_features,
                    window=window_features,
                    state_result=state_result,
                    calibration_progress=calibrator.progress,
                    fps=fps,
                    landmarks_px=landmarks_2d_px,
                )
                cv2.imshow(window_name, display_frame)

                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
                elif key == ord("c"):
                    print("[INFO] Reiniciando calibración de línea base...")
                    calibrator.start()
                    aggregator.reset()
                elif key == ord("l"):
                    visualizer.show_mesh = not visualizer.show_mesh
                elif key == ord("p"):
                    visualizer.privacy_mode = not visualizer.privacy_mode

    except KeyboardInterrupt:
        print("\n[INFO] Detención solicitada por el usuario.")
    finally:
        summary = session_manager.stop_session(auto_export=True)

        cap.release()
        mesh_engine.close()
        if not args.headless:
            cv2.destroyAllWindows()
        if csv_file:
            csv_file.close()

        print("\n" + "=" * 70)
        print(" ESTADO FINAL DE TRACKEO COGNITIVO - COGNITRACK")
        print("=" * 70)
        print(f"[*] Duración Total Monitoreada: {summary.duration_formatted} ({summary.total_duration_sec:.0f}s)")
        print(f"[*] Muestras Registradas:       {summary.total_records}")
        print(f"[*] Índice de Atención Medio:   {summary.avg_attention_score:.1f}%")
        print(f"[*] Estado Predominante:         {summary.dominant_state}")
        print(f"[*] Concentrado / Enfocado:     {summary.focused_pct:.1f}% ({summary.focused_sec:.0f}s)")
        print(f"[*] Sobrecarga Cognitiva:       {summary.overload_pct:.1f}% ({summary.overload_sec:.0f}s)")
        print(f"[*] Desinterés / Fatiga:        {summary.boredom_pct:.1f}% ({summary.boredom_sec:.0f}s)")
        print(f"[*] Dinámica Ocular:            {summary.avg_blink_rate:.1f} bpm | Bostezos: {summary.total_yawns}")
        from cognitrack.core.longitudinal_analytics import LongitudinalAnalyticsEngine
        long_engine = LongitudinalAnalyticsEngine()
        long_report = long_engine.analyze_session(
            records=session_manager.records,
            total_duration_sec=summary.total_duration_sec,
            session_summary=summary,
        )
        print(f"[*] Diagnóstico del Asistente:  «{long_report.narrative_summary}»")
        print(f"[*] Diagnóstico Global:         {summary.overall_evaluation}")
        print("[*] Recomendaciones Prácticas:")
        for rec in summary.recommendations:
            print(f"    - {rec}")
        if summary.csv_export_path:
            print(f"[*] Reporte CSV Generado:       {summary.csv_export_path}")
        print("=" * 70)

    print("[INFO] CogniTrack finalizado exitosamente.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
