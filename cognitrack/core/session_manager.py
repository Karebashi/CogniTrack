"""Session recording, analytical aggregation, and human-readable CSV export engine for CogniTrack.
Records telemetry from application startup, computes longitudinal cognitive metrics,
and exports accessible, fully understandable summary and time-series reports.
"""

import csv
import os
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

from cognitrack.data_models import (
    CognitiveState,
    CognitiveStateResult,
    NormalizedFrameFeatures,
    RawFrameFeatures,
    WindowFeatures,
)


@dataclass
class SessionRecord:
    """Individual snapshot record captured at regular intervals during a session."""

    timestamp: float
    elapsed_sec: float
    time_str: str
    state_code: str
    state_label_es: str
    attention_pct: float
    attention_rating: str
    blink_rate_bpm: float
    blink_rating: str
    yawn_count: int
    facial_tension_label: str
    gaze_direction_label: str
    diagnosis: str


@dataclass
class SessionSummary:
    """Consolidated summary metrics and qualitative assessment for a completed or paused session."""

    start_time_str: str
    end_time_str: str
    total_duration_sec: float
    duration_formatted: str
    total_records: int

    # Time distribution percentages
    focused_sec: float
    focused_pct: float
    overload_sec: float
    overload_pct: float
    boredom_sec: float
    boredom_pct: float
    calibrating_sec: float
    calibrating_pct: float
    no_face_sec: float
    no_face_pct: float

    # Aggregate biometric scores
    avg_attention_score: float
    avg_blink_rate: float
    total_blinks_estimated: int
    total_yawns: int
    avg_perclos_pct: float
    brow_tension_pct: float
    off_screen_pct: float

    dominant_state: str
    overall_evaluation: str
    recommendations: List[str]
    csv_export_path: str = ""


class SessionManager:
    """Thread-safe manager for tracking session lifecycle, recording metrics,
    and generating human-friendly CSV reports.
    """

    def __init__(
        self,
        output_dir: str = "reportes_cognitrack",
        sample_interval_sec: float = 0.5,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.sample_interval_sec = sample_interval_sec

        self._lock = threading.Lock()
        self.is_active: bool = False
        self.start_timestamp: float = time.time()
        self.last_sample_time: float = 0.0
        self.records: List[SessionRecord] = []
        self.latest_summary: Optional[SessionSummary] = None

        # Cumulative counters
        self._total_frames: int = 0
        self._last_yawn_seen: int = 0
        self._total_blinks_est: int = 0
        self._last_blink_time: float = 0.0

    def start_session(self) -> None:
        """Starts or restarts data collection for a new session."""
        with self._lock:
            self.is_active = True
            self.start_timestamp = time.time()
            self.last_sample_time = 0.0
            self.records.clear()
            self.latest_summary = None
            self._total_frames = 0
            self._last_yawn_seen = 0
            self._total_blinks_est = 0
            self._last_blink_time = 0.0

    def record_frame(
        self,
        raw: RawFrameFeatures,
        norm: NormalizedFrameFeatures,
        window: WindowFeatures,
        state_result: CognitiveStateResult,
    ) -> None:
        """Thread-safe telemetry recording hook invoked on each processed frame."""
        now = raw.timestamp if raw.timestamp > 0 else time.time()

        with self._lock:
            if not self.is_active:
                return

            self._total_frames += 1
            if norm.is_eye_closed and (now - self._last_blink_time > 0.25):
                self._total_blinks_est += 1
                self._last_blink_time = now

            if window.yawn_count > self._last_yawn_seen:
                self._last_yawn_seen = window.yawn_count

            # Downsample recording to sample_interval_sec (e.g. 2 times per second)
            # to produce clean, legible timeline logs without generating bloated files.
            if (now - self.last_sample_time) < self.sample_interval_sec:
                return

            self.last_sample_time = now
            elapsed = max(0.0, now - self.start_timestamp)
            time_str = datetime.fromtimestamp(now).strftime("%H:%M:%S")

            # 1. Attention percentage calculation
            off_screen = window.off_screen_gaze_ratio
            att_val = max(0.0, min(100.0, (1.0 - off_screen) * 100.0))
            if state_result.state == CognitiveState.BOREDOM_DISTRACTION:
                att_val = min(att_val, 45.0)
            elif state_result.state == CognitiveState.COGNITIVE_OVERLOAD:
                att_val = min(att_val, 70.0)
            elif state_result.state == CognitiveState.FOCUSED:
                att_val = max(att_val, 80.0)
            elif state_result.state in (CognitiveState.CALIBRATING, CognitiveState.NO_FACE):
                att_val = 50.0

            if att_val >= 80.0:
                att_rating = "Excelente / Alto"
            elif att_val >= 60.0:
                att_rating = "Adecuado / Regular"
            elif att_val >= 40.0:
                att_rating = "Bajo / Disperso"
            else:
                att_rating = "Muy Bajo / Desconectado"

            # 2. Blink evaluation
            bpm = window.blink_rate_bpm
            if bpm < 6.0:
                blink_label = "Fijación visual / Mirada fija"
            elif bpm <= 30.0:
                blink_label = "Ritmo normal"
            else:
                blink_label = "Parpadeo acelerado (Sobrecarga)"

            # 3. Facial tension & gaze
            tension_str = (
                "Tensión Detectada (Estrés/Sobrecarga)"
                if norm.is_brow_furrowed
                else "Relajado / Normal"
            )
            gaze_str = (
                "Mirando a otro lado / Desviado"
                if norm.is_looking_away
                else "Enfocado en Pantalla"
            )

            record = SessionRecord(
                timestamp=now,
                elapsed_sec=elapsed,
                time_str=time_str,
                state_code=state_result.state.value,
                state_label_es=state_result.state.label_es,
                attention_pct=round(att_val, 1),
                attention_rating=att_rating,
                blink_rate_bpm=round(bpm, 1),
                blink_rating=blink_label,
                yawn_count=window.yawn_count,
                facial_tension_label=tension_str,
                gaze_direction_label=gaze_str,
                diagnosis=state_result.diagnosis or "Monitoreo nominal.",
            )
            self.records.append(record)

    def get_elapsed_seconds(self) -> float:
        """Returns total elapsed seconds since session start."""
        with self._lock:
            if not self.is_active:
                return 0.0
            return max(0.0, time.time() - self.start_timestamp)

    def get_record_count(self) -> int:
        """Returns number of recorded datapoints."""
        with self._lock:
            return len(self.records)

    def stop_session(self, auto_export: bool = True) -> SessionSummary:
        """Stops/pauses the active session, calculates full summary statistics,
        and optionally exports the readable CSV file.
        """
        with self._lock:
            self.is_active = False
            summary = self._compute_summary_locked()
            self.latest_summary = summary

        if auto_export:
            csv_path = self.export_to_csv()
            summary.csv_export_path = str(csv_path)

        return summary

    def _compute_summary_locked(self) -> SessionSummary:
        """Calculates aggregated metrics across all recorded samples."""
        now = time.time()
        start_time = self.start_timestamp
        total_sec = max(1.0, now - start_time)

        start_str = datetime.fromtimestamp(start_time).strftime("%Y-%m-%d %H:%M:%S")
        end_str = datetime.fromtimestamp(now).strftime("%Y-%m-%d %H:%M:%S")

        mins = int(total_sec // 60)
        secs = int(total_sec % 60)
        duration_fmt = f"{mins:02d} min {secs:02d} s"

        n = len(self.records)
        if n == 0:
            return SessionSummary(
                start_time_str=start_str,
                end_time_str=end_str,
                total_duration_sec=total_sec,
                duration_formatted=duration_fmt,
                total_records=0,
                focused_sec=0.0,
                focused_pct=0.0,
                overload_sec=0.0,
                overload_pct=0.0,
                boredom_sec=0.0,
                boredom_pct=0.0,
                calibrating_sec=0.0,
                calibrating_pct=0.0,
                no_face_sec=0.0,
                no_face_pct=0.0,
                avg_attention_score=0.0,
                avg_blink_rate=0.0,
                total_blinks_estimated=0,
                total_yawns=0,
                avg_perclos_pct=0.0,
                brow_tension_pct=0.0,
                off_screen_pct=0.0,
                dominant_state="Sin datos suficientes",
                overall_evaluation="La sesión fue demasiado corta o no se registraron datos suficientes.",
                recommendations=["Inicia el monitoreo y mantén el rostro visible frente a la cámara."],
            )

        # Calculate time distributions
        state_counts = {
            CognitiveState.FOCUSED.value: 0,
            CognitiveState.COGNITIVE_OVERLOAD.value: 0,
            CognitiveState.BOREDOM_DISTRACTION.value: 0,
            CognitiveState.CALIBRATING.value: 0,
            CognitiveState.NO_FACE.value: 0,
        }

        att_sum = 0.0
        bpm_sum = 0.0
        tension_count = 0
        off_screen_count = 0
        max_yawns = 0

        for r in self.records:
            state_counts[r.state_code] = state_counts.get(r.state_code, 0) + 1
            att_sum += r.attention_pct
            bpm_sum += r.blink_rate_bpm
            if "Tensión" in r.facial_tension_label:
                tension_count += 1
            if "Desviado" in r.gaze_direction_label:
                off_screen_count += 1
            if r.yawn_count > max_yawns:
                max_yawns = r.yawn_count

        foc_pct = round((state_counts[CognitiveState.FOCUSED.value] / n) * 100.0, 1)
        ovr_pct = round((state_counts[CognitiveState.COGNITIVE_OVERLOAD.value] / n) * 100.0, 1)
        bor_pct = round((state_counts[CognitiveState.BOREDOM_DISTRACTION.value] / n) * 100.0, 1)
        cal_pct = round((state_counts[CognitiveState.CALIBRATING.value] / n) * 100.0, 1)
        nof_pct = round((state_counts[CognitiveState.NO_FACE.value] / n) * 100.0, 1)

        foc_sec = round((foc_pct / 100.0) * total_sec, 1)
        ovr_sec = round((ovr_pct / 100.0) * total_sec, 1)
        bor_sec = round((bor_pct / 100.0) * total_sec, 1)
        cal_sec = round((cal_pct / 100.0) * total_sec, 1)
        nof_sec = round((nof_pct / 100.0) * total_sec, 1)

        avg_att = round(att_sum / n, 1)
        avg_bpm = round(bpm_sum / n, 1)
        tension_pct = round((tension_count / n) * 100.0, 1)
        off_pct = round((off_count := off_screen_count / n) * 100.0, 1)

        # Dominant state
        valid_states = {
            "Concentrado / Enfocado": state_counts[CognitiveState.FOCUSED.value],
            "Sobrecarga Cognitiva": state_counts[CognitiveState.COGNITIVE_OVERLOAD.value],
            "Desinterés / Fatiga": state_counts[CognitiveState.BOREDOM_DISTRACTION.value],
        }
        dominant_state = max(valid_states, key=valid_states.get)

        # Overall diagnosis and human-friendly recommendations
        overall_eval, recs = self._generate_recommendations(
            foc_pct=foc_pct,
            ovr_pct=ovr_pct,
            bor_pct=bor_pct,
            avg_att=avg_att,
            yawns=max_yawns,
            tension_pct=tension_pct,
            off_pct=off_pct,
            total_sec=total_sec,
        )

        return SessionSummary(
            start_time_str=start_str,
            end_time_str=end_str,
            total_duration_sec=round(total_sec, 1),
            duration_formatted=duration_fmt,
            total_records=n,
            focused_sec=foc_sec,
            focused_pct=foc_pct,
            overload_sec=ovr_sec,
            overload_pct=ovr_pct,
            boredom_sec=bor_sec,
            boredom_pct=bor_pct,
            calibrating_sec=cal_sec,
            calibrating_pct=cal_pct,
            no_face_sec=nof_sec,
            no_face_pct=nof_pct,
            avg_attention_score=avg_att,
            avg_blink_rate=avg_bpm,
            total_blinks_estimated=max(self._total_blinks_est, int((avg_bpm / 60.0) * total_sec)),
            total_yawns=max_yawns,
            avg_perclos_pct=round(min(100.0, (bor_pct * 0.4)), 1),
            brow_tension_pct=tension_pct,
            off_screen_pct=off_pct,
            dominant_state=dominant_state,
            overall_evaluation=overall_eval,
            recommendations=recs,
        )

    def _generate_recommendations(
        self,
        foc_pct: float,
        ovr_pct: float,
        bor_pct: float,
        avg_att: float,
        yawns: int,
        tension_pct: float,
        off_pct: float,
        total_sec: float,
    ) -> Tuple[str, List[str]]:
        """Generates clear, pedagogical, and actionable Spanish diagnostics."""
        recs: List[str] = []

        if foc_pct >= 65.0 and avg_att >= 75.0:
            evaluation = (
                f"¡Excelente sesión de estudio! Mantuviste un alto nivel de concentración "
                f"durante el {foc_pct:.0f}% del tiempo con un índice de atención promedio del {avg_att:.0f}%."
            )
            recs.append("Mantén tu ritmo actual utilizando bloques de trabajo continuo (ej. técnica Pomodoro de 25-30 min).")
            if ovr_pct > 15.0:
                recs.append("Tuviste momentos breves de sobrecarga cognitiva; asegúrate de tomar descansos cortos entre temas complejos.")
            else:
                recs.append("Tu nivel de fatiga y distracción fue mínimo. Excelente rendimiento.")

        elif ovr_pct >= 35.0 or tension_pct >= 40.0:
            evaluation = (
                f"Se detectó un nivel elevado de sobrecarga cognitiva y tensión mental ({ovr_pct:.0f}% del tiempo). "
                f"Es probable que el contenido actual sea de alta dificultad o requiera mayor esfuerzo de asimilación."
            )
            recs.append("Realiza una pausa activa de 5 minutos para relajar la vista y la postura corporal.")
            recs.append("Divide el material de estudio en conceptos o partes más pequeñas y digeribles.")
            recs.append("Aplica la regla 20-20-20 (cada 20 min, mira un objeto a 20 pies durante 20 segundos) para reducir la tensión ocular.")

        elif bor_pct >= 30.0 or yawns >= 2 or off_pct >= 35.0:
            evaluation = (
                f"Se identificaron signos de desinterés, distracción visual o fatiga ({bor_pct:.0f}% del tiempo). "
                f"Hubo {yawns} bostezo(s) detectado(s) y la mirada estuvo fuera de pantalla un {off_pct:.0f}% del tiempo."
            )
            recs.append("Toma un descanso para hidratarte, estirarte y oxigenar tu cuerpo.")
            recs.append("Cambia a un formato de aprendizaje más interactivo o práctico (ejercicios, videos breves o resúmenes).")
            recs.append("Verifica la iluminación ambiental y la ergonomía de tu estación de trabajo.")

        else:
            evaluation = (
                f"Sesión con dinamismo mixto. Nivel de atención global del {avg_att:.0f}%, "
                f"con {foc_pct:.0f}% de tiempo concentrado y {ovr_pct:.0f}% de esfuerzo cognitivo."
            )
            recs.append("Continúa monitoreando tus sesiones para identificar tus mejores horarios de concentración.")
            recs.append("Asegúrate de regular los intervalos de descanso antes de que aparezcan signos de fatiga.")

        return evaluation, recs

    def export_to_csv(self, custom_path: Optional[str] = None) -> Path:
        """Exports a human-friendly, highly accessible CSV report with
        both an Executive Summary block and Spanish descriptive time-series table.
        Uses UTF-8 with BOM (utf-8-sig) so Microsoft Excel opens accents perfectly.
        """
        self.output_dir.mkdir(parents=True, exist_ok=True)

        if custom_path:
            target_path = Path(custom_path)
            target_path.parent.mkdir(parents=True, exist_ok=True)
        else:
            timestamp_str = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            target_path = self.output_dir / f"reporte_cognitrack_{timestamp_str}.csv"

        with self._lock:
            summary = self.latest_summary or self._compute_summary_locked()
            records_copy = list(self.records)

        with open(target_path, mode="w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)

            # 1. Executive Summary Header Block
            writer.writerow(["# =============================================================================="])
            writer.writerow(["# COGNITRACK - REPORTE DE SESIÓN Y ESTADO COGNITIVO"])
            writer.writerow(["# =============================================================================="])
            writer.writerow([f"# Fecha de Inicio: {summary.start_time_str}"])
            writer.writerow([f"# Fecha de Cierre: {summary.end_time_str}"])
            writer.writerow([f"# Duración Total:  {summary.duration_formatted} ({summary.total_duration_sec:.0f} segundos)"])
            writer.writerow([f"# Total Registros: {summary.total_records} muestras temporales"])
            writer.writerow(["# ------------------------------------------------------------------------------"])
            writer.writerow(["# RESUMEN DE ESTADO Y ATENCIÓN"])
            writer.writerow([f"# Índice de Atención Promedio: {summary.avg_attention_score:.1f}%"])
            writer.writerow([f"# Estado Predominante:         {summary.dominant_state}"])
            writer.writerow([f"# Tiempo Concentrado/Enfocado: {summary.focused_pct:.1f}% ({summary.focused_sec:.0f} s)"])
            writer.writerow([f"# Tiempo en Sobrecarga/Estrés: {summary.overload_pct:.1f}% ({summary.overload_sec:.0f} s)"])
            writer.writerow([f"# Tiempo en Desinterés/Fatiga: {summary.boredom_pct:.1f}% ({summary.boredom_sec:.0f} s)"])
            writer.writerow([f"# Tiempo Calibrando / Inicial: {summary.calibrating_pct:.1f}% ({summary.calibrating_sec:.0f} s)"])
            writer.writerow(["# ------------------------------------------------------------------------------"])
            writer.writerow(["# BIOMETRÍA Y DINÁMICA OCULAR"])
            writer.writerow([f"# Parpadeos Totales Estimados: {summary.total_blinks_estimated}"])
            writer.writerow([f"# Frecuencia Media Parpadeo:   {summary.avg_blink_rate:.1f} por minuto"])
            writer.writerow([f"# Bostezos Detectados:         {summary.total_yawns}"])
            writer.writerow([f"# Tensión en Entrecejo (AU4):  {summary.brow_tension_pct:.1f}% del tiempo"])
            writer.writerow([f"# Mirada Fuera de Pantalla:    {summary.off_screen_pct:.1f}% del tiempo"])
            writer.writerow(["# ------------------------------------------------------------------------------"])
            writer.writerow([f"# DIAGNÓSTICO: {summary.overall_evaluation}"])
            for idx, rec in enumerate(summary.recommendations, 1):
                writer.writerow([f"# RECOMENDACIÓN {idx}: {rec}"])
            writer.writerow(["# =============================================================================="])
            writer.writerow([])  # Blank separator line

            # 2. Friendly Table Header
            writer.writerow([
                "Segundo_Sesion",
                "Hora_Registro",
                "Estado_Cognitivo",
                "Nivel_Atencion_Pct",
                "Calificacion_Atencion",
                "Parpadeos_Por_Minuto",
                "Estado_Parpadeo",
                "Bostezos_Acumulados",
                "Tension_Facial_Estres",
                "Orientacion_Mirada",
                "Diagnostico_Momento",
            ])

            # 3. Friendly Data Rows
            for r in records_copy:
                writer.writerow([
                    f"{r.elapsed_sec:.1f}",
                    r.time_str,
                    r.state_label_es,
                    f"{r.attention_pct:.1f}%",
                    r.attention_rating,
                    f"{r.blink_rate_bpm:.1f}",
                    r.blink_rating,
                    r.yawn_count,
                    r.facial_tension_label,
                    r.gaze_direction_label,
                    r.diagnosis,
                ])

        return target_path
